"""Функции постобработки предсказаний на чистом PyTorch."""

import torch
from torch import Tensor


def _xywh_to_xyxy(boxes: Tensor) -> Tensor:
    half_size = boxes[:, 2:4] / 2
    return torch.cat((boxes[:, :2] - half_size, boxes[:, :2] + half_size), dim=1)


def nms(boxes: Tensor, scores: Tensor, iou_threshold: float) -> Tensor:
    """Жадное подавление немаксимумов, реализованное только на torch."""
    order = scores.argsort(descending=True)
    kept = []
    while order.numel() > 0:
        current = order[0]
        kept.append(current)
        if order.numel() == 1:
            break

        rest = order[1:]
        top_left = torch.maximum(boxes[current, :2], boxes[rest, :2])
        bottom_right = torch.minimum(boxes[current, 2:], boxes[rest, 2:])
        intersection = (bottom_right - top_left).clamp(min=0).prod(dim=1)
        area_current = (boxes[current, 2:] - boxes[current, :2]).clamp(min=0).prod()
        area_rest = (boxes[rest, 2:] - boxes[rest, :2]).clamp(min=0).prod(dim=1)
        iou = intersection / (area_current + area_rest - intersection).clamp(min=1e-9)
        order = rest[iou <= iou_threshold]

    if not kept:
        return torch.empty((0,), dtype=torch.long, device=boxes.device)
    return torch.stack(kept)


def non_max_suppression(
    predictions: Tensor,
    confidence_threshold: float,
    iou_threshold: float,
    max_detections: int,
) -> list[Tensor]:
    """Преобразовать декодированные выходы в рамки для каждого изображения.

    Формат входной строки: ``(cx, cy, w, h, objectness, class_probs...)``.
    Формат выходной строки: ``(x1, y1, x2, y2, confidence, class_id)``.
    Подавление немаксимумов выполняется отдельно для каждого класса,
    координаты нормализованы. Одна рамка может дать несколько классовых результатов.
    """
    results = []
    for image_prediction in predictions:
        if image_prediction.shape[0] == 0:
            results.append(image_prediction.new_zeros((0, 6)))
            continue

        # Не схлопываем классы через argmax: одна рамка может пройти порог
        # сразу для нескольких независимых логистических классификаторов.
        class_scores = image_prediction[:, 5:] * image_prediction[:, 4:5]
        prediction_indices, classes = torch.where(class_scores >= confidence_threshold)
        boxes = _xywh_to_xyxy(image_prediction[prediction_indices, :4]).clamp(0, 1)
        scores = class_scores[prediction_indices, classes]
        if scores.numel() == 0:
            results.append(image_prediction.new_zeros((0, 6)))
            continue

        kept = []
        for class_id in classes.unique():
            class_indices = torch.where(classes == class_id)[0]
            class_keep = nms(boxes[class_indices], scores[class_indices], iou_threshold)
            kept.append(class_indices[class_keep])
        kept_indices = torch.cat(kept)
        kept_indices = kept_indices[
            scores[kept_indices].argsort(descending=True)[:max_detections]
        ]
        results.append(
            torch.cat(
                (
                    boxes[kept_indices],
                    scores[kept_indices, None],
                    classes[kept_indices, None].to(dtype=boxes.dtype),
                ),
                dim=1,
            )
        )
    return results
