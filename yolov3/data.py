"""Загрузка и минимальные аугментации набора COCO Detection."""

import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import torch
from PIL import Image, ImageEnhance, ImageOps
from torch import Tensor
from torch.utils.data import Dataset


class COCODetectionDataset(Dataset):
    """Набор COCO в формате, который принимает ``YOLOv3Loss``.

    Args:
        image_dir: Папка с изображениями выбранного раздела COCO.
        annotation_file: JSON-аннотации в стандартном формате COCO.
        image_size: Сторона квадрата после вписывания изображения с сохранением пропорций.
        augment: Включить обрезку, отражение и цветовые аугментации.

    Каждая цель содержит нормализованные ``cx, cy, w, h`` и многометочный
    вектор классов. Индексы классов назначаются по возрастанию COCO category_id.
    Аннотации с ``iscrowd=1`` пропускаются.
    """

    def __init__(
        self,
        image_dir: str | Path,
        annotation_file: str | Path,
        image_size: int,
        letterbox_color: Sequence[int],
        augment: bool,
        flip_probability: float,
        jitter: float,
        hue: float,
        saturation: float,
        exposure: float,
    ):
        if image_size <= 0 or image_size % 32 != 0:
            raise ValueError("image_size должен быть положительным и делиться на 32")
        if len(letterbox_color) != 3 or any(not 0 <= int(channel) <= 255 for channel in letterbox_color):
            raise ValueError("letterbox_color должен содержать три значения от 0 до 255")
        if not 0 <= flip_probability <= 1:
            raise ValueError("flip_probability должен быть в диапазоне от 0 до 1")
        if not 0 <= jitter < 0.5:
            raise ValueError("jitter должен быть в диапазоне [0, 0.5)")
        if hue < 0 or saturation < 1 or exposure < 1:
            raise ValueError("hue должен быть неотрицательным, saturation и exposure — не меньше 1")

        self.image_dir = Path(image_dir)
        self.image_size = image_size
        self.letterbox_color = tuple(int(channel) for channel in letterbox_color)
        self.augment = augment
        self.flip_probability = flip_probability
        self.jitter = jitter
        self.hue = hue
        self.saturation = saturation
        self.exposure = exposure

        with Path(annotation_file).open("r", encoding="utf-8") as file:
            coco = json.load(file)

        # category_id в COCO разрежены (например, между id есть пропуски),
        # поэтому переводим их в непрерывные индексы выходных каналов модели.
        categories = sorted(coco["categories"], key=lambda category: category["id"])
        self.num_classes = len(categories)
        self.category_id_to_class = {
            category["id"]: index for index, category in enumerate(categories)
        }
        self.class_names = [category["name"] for category in categories]

        # Группировка один раз при загрузке не даёт искать разметку по всему JSON
        # при каждом чтении изображения.
        annotations_by_image: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for annotation in coco["annotations"]:
            if not annotation.get("iscrowd", 0):
                annotations_by_image[annotation["image_id"]].append(annotation)

        self.images = coco["images"]
        self.annotations_by_image = annotations_by_image

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        record = self.images[index]
        path = self.image_dir / record["file_name"]
        with Image.open(path) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")

        boxes = []
        for annotation in self.annotations_by_image.get(record["id"], []):
            x, y, width, height = annotation["bbox"]
            if width <= 0 or height <= 0:
                continue
            class_index = self.category_id_to_class.get(annotation["category_id"])
            if class_index is not None:
                boxes.append([x, y, width, height, class_index])

        # Сначала обрезаем исходное изображение и подрезаем рамки на тех же границах.
        if self.augment and boxes:
            image, boxes = self._random_crop(image, boxes)

        # Вписывание сохраняет пропорции, поэтому свободные области заполняются цветом.
        image, boxes = self._letterbox(image, boxes)
        if self.augment:
            if random.random() < self.flip_probability:
                image = ImageOps.mirror(image)
                for box in boxes:
                    box[0] = 1 - box[0]
            image = self._jitter_color(image)

        target = torch.zeros((len(boxes), 4 + self.num_classes), dtype=torch.float32)
        for target_index, (cx, cy, width, height, class_index) in enumerate(boxes):
            # Первые четыре числа — нормализованная рамка, оставшиеся — multi-hot классы.
            target[target_index, :4] = torch.tensor((cx, cy, width, height))
            target[target_index, 4 + int(class_index)] = 1

        # Pillow отдаёт HWC uint8; модель ожидает CHW float в диапазоне [0, 1].
        pixels = torch.frombuffer(bytearray(image.tobytes()), dtype=torch.uint8)
        image_tensor = pixels.reshape(self.image_size, self.image_size, 3)
        image_tensor = image_tensor.permute(2, 0, 1).to(dtype=torch.float32).div_(255)
        return image_tensor, target

    def _random_crop(
        self,
        image: Image.Image,
        boxes: list[list[float]],
    ) -> tuple[Image.Image, list[list[float]]]:
        width, height = image.size
        # Случайные границы выбираются внутри изображения; частично обрезанные
        # рамки пересчитываются, а полностью вышедшие за crop отбрасываются.
        max_dx = min(int(width * self.jitter), max((width - 1) // 2, 0))
        max_dy = min(int(height * self.jitter), max((height - 1) // 2, 0))
        left = random.randint(0, max_dx) if max_dx else 0
        right = width - (random.randint(0, max_dx) if max_dx else 0)
        top = random.randint(0, max_dy) if max_dy else 0
        bottom = height - (random.randint(0, max_dy) if max_dy else 0)
        cropped = image.crop((left, top, right, bottom))
        cropped_boxes = []
        for x, y, box_width, box_height, class_index in boxes:
            x1 = max(x, left)
            y1 = max(y, top)
            x2 = min(x + box_width, right)
            y2 = min(y + box_height, bottom)
            if x2 <= x1 or y2 <= y1:
                continue
            cropped_boxes.append(
                [x1 - left, y1 - top, x2 - x1, y2 - y1, class_index]
            )
        return cropped, cropped_boxes

    def _letterbox(
        self,
        image: Image.Image,
        boxes: list[list[float]],
    ) -> tuple[Image.Image, list[list[float]]]:
        width, height = image.size
        # Один коэффициент масштаба для обеих сторон сохраняет геометрию объектов.
        scale = min(self.image_size / width, self.image_size / height)
        resized_width = max(1, round(width * scale))
        resized_height = max(1, round(height * scale))
        resized = image.resize((resized_width, resized_height), Image.Resampling.BILINEAR)
        pad_x = (self.image_size - resized_width) // 2
        pad_y = (self.image_size - resized_height) // 2
        canvas = Image.new(
            "RGB", (self.image_size, self.image_size), self.letterbox_color
        )
        canvas.paste(resized, (pad_x, pad_y))

        normalized_boxes = []
        for x, y, box_width, box_height, class_index in boxes:
            # Координаты рамок проходят те же масштабирование и сдвиг, что и пиксели.
            center_x = (pad_x + (x + box_width / 2) * scale) / self.image_size
            center_y = (pad_y + (y + box_height / 2) * scale) / self.image_size
            normalized_width = box_width * scale / self.image_size
            normalized_height = box_height * scale / self.image_size
            normalized_boxes.append(
                [center_x, center_y, normalized_width, normalized_height, class_index]
            )
        return canvas, normalized_boxes

    def _jitter_color(self, image: Image.Image) -> Image.Image:
        saturation = random.uniform(1 / self.saturation, self.saturation)
        exposure = random.uniform(1 / self.exposure, self.exposure)
        image = ImageEnhance.Color(image).enhance(saturation)
        image = ImageEnhance.Brightness(image).enhance(exposure)

        if self.hue:
            hue, saturation_channel, value = image.convert("HSV").split()
            offset_limit = round(self.hue * 255)
            offset = random.randint(-offset_limit, offset_limit)
            hue = hue.point(lambda pixel: (pixel + offset) % 256)
            image = Image.merge("HSV", (hue, saturation_channel, value)).convert("RGB")
        return image


def coco_collate_fn(batch: list[tuple[Tensor, Tensor]]) -> tuple[Tensor, Tensor]:
    """Собрать изображения и дополнить цели до числа рамок в самом длинном примере."""
    images, sample_targets = zip(*batch)
    num_classes = sample_targets[0].shape[-1] - 4
    if any(target.shape[-1] != num_classes + 4 for target in sample_targets):
        raise ValueError("все примеры должны иметь одинаковое число классов")

    max_objects = max(target.shape[0] for target in sample_targets)
    # В каждом изображении разное число рамок; нулевые строки станут padding для loss.
    padded_targets = torch.zeros((len(batch), max_objects, 4 + num_classes), dtype=torch.float32)
    for index, target in enumerate(sample_targets):
        padded_targets[index, : target.shape[0]] = target
    return torch.stack(images), padded_targets
