"""Инференс YOLOv3 на одном изображении по YAML-конфигурации."""

import argparse
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageFont, ImageOps

from yolov3 import YOLOv3, non_max_suppression
from yolov3.config import load_config


def load_image(
    image_path: str | Path,
    image_size: int,
    letterbox_color: list[int],
) -> tuple[Image.Image, torch.Tensor, float, int, int]:
    """Открыть RGB-изображение, вписать его в квадрат и создать тензор."""
    with Image.open(image_path) as source:
        original = ImageOps.exif_transpose(source).convert("RGB")
    original_size = original.size

    # Повторяем вписывание из обучения и сохраняем параметры преобразования,
    # чтобы затем вернуть предсказанные рамки к размеру исходника.
    scale = min(image_size / original_size[0], image_size / original_size[1])
    resized_width = max(1, round(original_size[0] * scale))
    resized_height = max(1, round(original_size[1] * scale))
    resized = original.resize(
        (resized_width, resized_height), Image.Resampling.BILINEAR
    )
    pad_x = (image_size - resized_width) // 2
    pad_y = (image_size - resized_height) // 2
    canvas = Image.new(
        "RGB",
        (image_size, image_size),
        tuple(int(channel) for channel in letterbox_color),
    )
    canvas.paste(resized, (pad_x, pad_y))

    pixels = torch.frombuffer(bytearray(canvas.tobytes()), dtype=torch.uint8)
    image_tensor = pixels.reshape(image_size, image_size, 3)
    image_tensor = image_tensor.permute(2, 0, 1).to(dtype=torch.float32).div_(255)
    return original, image_tensor.unsqueeze(0), scale, pad_x, pad_y


def class_color(class_id: int) -> tuple[int, int, int]:
    return (
        (37 * class_id + 71) % 256,
        (97 * class_id + 149) % 256,
        (53 * class_id + 211) % 256,
    )


def restore_box(
    normalized_box: list[float],
    image_size: int,
    scale: float,
    pad_x: int,
    pad_y: int,
    original_size: tuple[int, int],
) -> tuple[int, int, int, int] | None:
    """Перевести нормализованную рамку из letterbox в пиксели оригинала."""
    original_width, original_height = original_size
    # Сначала переводим координаты в пиксели квадрата, снимаем поля и отменяем масштаб.
    x1 = (normalized_box[0] * image_size - pad_x) / scale
    y1 = (normalized_box[1] * image_size - pad_y) / scale
    x2 = (normalized_box[2] * image_size - pad_x) / scale
    y2 = (normalized_box[3] * image_size - pad_y) / scale
    x1 = int(max(0, min(original_width, round(x1))))
    y1 = int(max(0, min(original_height, round(y1))))
    x2 = int(max(0, min(original_width, round(x2))))
    y2 = int(max(0, min(original_height, round(y2))))
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def run_inference(
    config_path: str | Path,
    image_path: str | Path,
    output_path: str | Path,
) -> None:
    config = load_config(config_path)
    model_config = config["model"]
    inference_config = config["inference"]
    data_config = config["data"]
    checkpoint_path = Path(config["output"]["checkpoint"])

    requested_device = inference_config["device"]
    device = torch.device(
        requested_device
        if requested_device != "auto"
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    image_size = int(inference_config["image_size"])
    if image_size <= 0 or image_size % 32:
        raise ValueError("inference.image_size должен быть положительным и делиться на 32")

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    num_classes = int(model_config["num_classes"])
    if int(checkpoint["num_classes"]) != num_classes:
        raise ValueError("число классов в checkpoint не совпадает с YAML-конфигурацией")

    model = YOLOv3(
        num_classes,
        model_config["anchors"],
        float(model_config["batch_norm_epsilon"]),
        float(model_config["batch_norm_momentum"]),
        float(model_config["leaky_relu_slope"]),
        float(model_config["max_log_wh"]),
    ).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    original, image_tensor, scale, pad_x, pad_y = load_image(
        image_path,
        image_size,
        data_config["letterbox_color"],
    )
    image_tensor = image_tensor.to(device)
    # В режиме inference_mode не строится граф градиентов, поэтому инференс
    # использует меньше памяти и не тратит время на обратный проход.
    with torch.inference_mode():
        raw_predictions = model(image_tensor)
        predictions = model.decode(raw_predictions, (image_size, image_size))
        # NMS возвращает рамки в координатах вписанного квадрата; ниже они
        # переводятся обратно в исходное разрешение и без серых полей.
        detections = non_max_suppression(
            predictions,
            float(inference_config["confidence_threshold"]),
            float(inference_config["iou_threshold"]),
            int(inference_config["max_detections"]),
        )[0]

    class_names = checkpoint["class_names"]
    draw = ImageDraw.Draw(original)
    font = ImageFont.load_default()
    line_width = int(inference_config["line_width"])
    for detection in detections.detach().cpu().tolist():
        box = restore_box(
            detection[:4],
            image_size,
            scale,
            pad_x,
            pad_y,
            original.size,
        )
        if box is None:
            continue
        confidence = float(detection[4])
        class_id = int(detection[5])
        class_name = class_names[class_id]
        color = class_color(class_id)
        draw.rectangle(box, outline=color, width=line_width)
        label = f"{class_name} {confidence:.2f}"
        text_bounds = draw.textbbox((box[0], box[1]), label, font=font)
        draw.rectangle(text_bounds, fill=color)
        draw.text((box[0], box[1]), label, fill="white", font=font)
        print(
            f"{class_name}: уверенность={confidence:.3f}, "
            f"рамка={box}"
        )

    destination = Path(output_path)
    # Создаём папку результата, если её ещё нет.
    destination.parent.mkdir(parents=True, exist_ok=True)
    original.save(destination)
    print(f"результат сохранён: {destination}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Инференс YOLOv3 по YAML-конфигурации")
    parser.add_argument("--config", required=True, help="путь к YAML-конфигурации")
    parser.add_argument("--image", required=True, help="путь к входному изображению")
    parser.add_argument("--output", required=True, help="путь для изображения с рамками")
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    run_inference(arguments.config, arguments.image, arguments.output)
