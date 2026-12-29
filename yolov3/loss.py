"""Назначение якорей и функция потерь YOLOv3."""

from typing import Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def _wh_iou(box_wh: Tensor, anchors: Tensor) -> Tensor:
    """IoU только по ширине и высоте, без учёта положения рамки."""
    intersection = torch.minimum(box_wh[..., None, :], anchors).clamp(min=0).prod(dim=-1)
    union = box_wh.prod(dim=-1)[..., None] + anchors.prod(dim=-1) - intersection
    return intersection / union.clamp(min=1e-9)


def _pairwise_iou(boxes1: Tensor, boxes2: Tensor) -> Tensor:
    """Попарный IoU рамок в нормализованном формате центр x, y, ширина, высота."""
    top_left1 = boxes1[:, None, :2] - boxes1[:, None, 2:] / 2
    bottom_right1 = boxes1[:, None, :2] + boxes1[:, None, 2:] / 2
    top_left2 = boxes2[None, :, :2] - boxes2[None, :, 2:] / 2
    bottom_right2 = boxes2[None, :, :2] + boxes2[None, :, 2:] / 2
    intersection_wh = (
        torch.minimum(bottom_right1, bottom_right2) - torch.maximum(top_left1, top_left2)
    ).clamp(min=0)
    intersection = intersection_wh.prod(dim=-1)
    area1 = boxes1[:, 2:].clamp(min=0).prod(dim=-1)[:, None]
    area2 = boxes2[:, 2:].clamp(min=0).prod(dim=-1)[None, :]
    return intersection / (area1 + area2 - intersection).clamp(min=1e-9)


class YOLOv3Loss(nn.Module):
    """Назначение целей и функции потерь YOLOv3.

    Цели имеют форму ``(batch, objects, 4 + num_classes)``. Каждая строка
    содержит нормализованные ``(cx, cy, w, h)`` и многометочную разметку
    ``(class_0, ..., class_n)``. Строки с нулевой шириной или высотой —
    заполнители. Объекту назначается наиболее подходящий якорь из всех трёх
    масштабов. Предсказания с IoU выше ``ignore_threshold`` исключаются из
    отрицательной ошибки objectness.

    Координаты рамки обучаются суммой квадратов ошибок с весом ``2 - w*h``;
    objectness и независимые метки классов — бинарной кросс-энтропией.
    """

    def __init__(
        self,
        num_classes: int,
        anchors: Sequence[Sequence[Sequence[float]]],
        ignore_threshold: float,
        max_log_wh: float,
    ):
        super().__init__()
        if num_classes <= 0:
            raise ValueError("num_classes должно быть положительным")
        if not 0 <= ignore_threshold <= 1:
            raise ValueError("ignore_threshold должен быть в диапазоне от 0 до 1")
        if max_log_wh <= 0:
            raise ValueError("max_log_wh должен быть положительным")
        anchor_tensor = torch.as_tensor(anchors, dtype=torch.float32)
        if anchor_tensor.shape != (3, 3, 2) or torch.any(anchor_tensor <= 0):
            raise ValueError("anchors должны иметь форму (3, 3, 2) и положительные значения")

        self.num_classes = num_classes
        self.ignore_threshold = ignore_threshold
        self.max_log_wh = max_log_wh
        self.register_buffer("anchors", anchor_tensor)

    def forward(self, predictions: Sequence[Tensor], targets: Tensor) -> Tensor:
        if len(predictions) != 3:
            raise ValueError("predictions должны содержать выходы с шагами 8, 16 и 32")
        expected_target_size = 4 + self.num_classes
        if targets.ndim != 3 or targets.shape[-1] != expected_target_size:
            raise ValueError(
                "targets должен иметь форму "
                f"(batch, objects, 4 + num_classes), где num_classes={self.num_classes}"
            )
        batch = predictions[0].shape[0]
        if targets.shape[0] != batch or any(output.shape[0] != batch for output in predictions):
            raise ValueError("размеры batch у predictions и targets должны совпадать")

        # Стандартные якоря заданы в пикселях для квадратных обучающих изображений.
        image_h = predictions[0].shape[-2] * 8
        image_w = predictions[0].shape[-1] * 8
        if image_h != image_w:
            raise ValueError("YOLOv3Loss ожидает квадратные входные изображения")
        targets = targets.to(device=predictions[0].device, dtype=predictions[0].dtype)
        all_anchors = self.anchors.to(device=targets.device, dtype=targets.dtype).reshape(9, 2)

        xy_loss = predictions[0].new_zeros(())
        wh_loss = predictions[0].new_zeros(())
        cls_loss = predictions[0].new_zeros(())
        obj_loss = predictions[0].new_zeros(())
        total_positive = 0
        attrs = self.num_classes + 5

        for scale, prediction in enumerate(predictions):
            _, _, grid_h, grid_w = prediction.shape
            # Каналы сворачиваются в поля: [x, y, w, h, objectness, classes...].
            raw = prediction.reshape(batch, 3, attrs, grid_h, grid_w).permute(0, 1, 3, 4, 2)
            # Положительные элементы отвечают за найденный объект. Остальные
            # участвуют в отрицательной objectness-ошибке, кроме ignore-зоны.
            positive = torch.zeros((batch, 3, grid_h, grid_w), dtype=torch.bool, device=raw.device)
            valid_objectness = torch.ones_like(positive)
            target_xy = raw.new_zeros((batch, 3, grid_h, grid_w, 2))
            target_wh = raw.new_zeros((batch, 3, grid_h, grid_w, 2))
            target_cls = raw.new_zeros((batch, 3, grid_h, grid_w, self.num_classes))
            coordinate_weight = raw.new_zeros((batch, 3, grid_h, grid_w, 1))

            for batch_index in range(batch):
                sample_targets = targets[batch_index]
                sample_targets = sample_targets[
                    (sample_targets[:, 2] > 0) & (sample_targets[:, 3] > 0)
                ]
                if sample_targets.numel() == 0:
                    continue

                classes = sample_targets[:, 4:]
                if torch.any((classes < 0) | (classes > 1)):
                    raise ValueError("многометочные значения классов должны быть в диапазоне [0, 1]")
                gt_boxes = sample_targets[:, :4]
                # YOLOv3 выбирает один якорь, чьи размеры лучше всего подходят цели.
                gt_wh_pixels = gt_boxes[:, 2:4] * image_w
                best_anchor = _wh_iou(gt_wh_pixels, all_anchors).argmax(dim=1)

                for gt_index, gt in enumerate(sample_targets):
                    anchor_index = int(best_anchor[gt_index])
                    if anchor_index // 3 != scale:
                        continue
                    anchor_on_scale = anchor_index % 3
                    gx = gt[0] * grid_w
                    gy = gt[1] * grid_h
                    cell_x = min(max(int(gx), 0), grid_w - 1)
                    cell_y = min(max(int(gy), 0), grid_h - 1)
                    positive[batch_index, anchor_on_scale, cell_y, cell_x] = True
                    # x/y — смещение центра внутри выбранной ячейки, w/h —
                    # логарифм отношения размера цели к размеру якоря.
                    target_xy[batch_index, anchor_on_scale, cell_y, cell_x] = torch.stack(
                        (gx - cell_x, gy - cell_y)
                    )
                    target_wh[batch_index, anchor_on_scale, cell_y, cell_x] = torch.log(
                        (gt[2:4] * image_w / all_anchors[anchor_index]).clamp(min=1e-9)
                    )
                    target_cls[batch_index, anchor_on_scale, cell_y, cell_x] = classes[gt_index]
                    # Маленькие объекты получают больший вес координатной ошибки.
                    coordinate_weight[batch_index, anchor_on_scale, cell_y, cell_x, 0] = (
                        2 - gt[2] * gt[3]
                    )

                # Якоря, которые не назначены цели, но уже хорошо её перекрывают,
                # не считаются отрицательными примерами objectness.
                decoded_boxes = self._decode_boxes(raw[batch_index], scale, image_h, image_w)
                ious = _pairwise_iou(decoded_boxes.reshape(-1, 4), gt_boxes)
                ignore = ious.max(dim=1).values > self.ignore_threshold
                valid_objectness[batch_index] &= ~ignore.view(3, grid_h, grid_w)

            valid_objectness |= positive
            count = int(positive.sum())
            total_positive += count
            if count:
                # Координаты центра ограничены sigmoid; размеры остаются линейными.
                weights = coordinate_weight[positive]
                xy_error = raw[..., 0:2][positive].sigmoid() - target_xy[positive]
                wh_error = raw[..., 2:4][positive] - target_wh[positive]
                xy_loss = xy_loss + (xy_error.square() * weights).sum()
                wh_loss = wh_loss + (wh_error.square() * weights).sum()
                cls_loss = cls_loss + F.binary_cross_entropy_with_logits(
                    raw[..., 5:][positive], target_cls[positive], reduction="sum"
                )

            # Положительные и допустимые отрицательные якоря учат objectness.
            obj_targets = positive.to(dtype=raw.dtype)
            obj_values = F.binary_cross_entropy_with_logits(
                raw[..., 4], obj_targets, reduction="none"
            )
            obj_loss = obj_loss + obj_values[valid_objectness].mean()

        # Координаты и классы нормируем по числу назначенных объектов; objectness
        # уже усреднён отдельно на каждом масштабе.
        normalizer = max(total_positive, 1)
        return (xy_loss + wh_loss + cls_loss) / normalizer + obj_loss / len(predictions)

    def _decode_boxes(self, raw: Tensor, scale: int, image_h: int, image_w: int) -> Tensor:
        _, _, grid_h, grid_w, _ = raw.shape
        device, dtype = raw.device, raw.dtype
        y, x = torch.meshgrid(
            torch.arange(grid_h, device=device, dtype=dtype),
            torch.arange(grid_w, device=device, dtype=dtype),
            indexing="ij",
        )
        grid = torch.stack((x, y), dim=-1).view(1, grid_h, grid_w, 2)
        stride = raw.new_tensor((image_w / grid_w, image_h / grid_h))
        anchors = self.anchors[scale].to(device=device, dtype=dtype).view(3, 1, 1, 2)
        center = (raw[..., 0:2].sigmoid() + grid) * stride
        size = raw[..., 2:4].clamp(-self.max_log_wh, self.max_log_wh).exp() * anchors
        normalizer = raw.new_tensor((image_w, image_h))
        return torch.cat((center / normalizer, size / normalizer), dim=-1)
