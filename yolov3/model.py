"""Сеть YOLOv3 и декодирование её выходов."""

from typing import Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .backbone import Darknet53
from .layers import ConvBNLeaky, DetectionHead


class YOLOv3(nn.Module):
    """YOLOv3 с пирамидой слияния признаков сверху вниз и тремя масштабами.

    Карта с шагом 32 последовательно увеличивается и объединяется с картами
    шагов 16 и 8. На выходе возвращаются сырые логиты для шагов 8, 16 и 32.
    На вход подаётся RGB-тензор формы ``(batch, 3, height, width)``. Для
    стандартных размеров карт признаков высота и ширина должны делиться на 32.
    """

    def __init__(
        self,
        num_classes: int,
        anchors: Sequence[Sequence[Sequence[float]]],
        batch_norm_epsilon: float,
        batch_norm_momentum: float,
        leaky_relu_slope: float,
        max_log_wh: float,
    ):
        super().__init__()
        if num_classes <= 0:
            raise ValueError("num_classes должно быть положительным")
        if max_log_wh <= 0:
            raise ValueError("max_log_wh должен быть положительным")
        anchor_tensor = torch.as_tensor(anchors, dtype=torch.float32)
        if anchor_tensor.shape != (3, 3, 2) or torch.any(anchor_tensor <= 0):
            raise ValueError("anchors должны иметь форму (3, 3, 2) и положительные значения")

        self.num_classes = num_classes
        self.max_log_wh = max_log_wh
        self.register_buffer("anchors", anchor_tensor)
        layer_parameters = (batch_norm_epsilon, batch_norm_momentum, leaky_relu_slope)
        self.backbone = Darknet53(*layer_parameters)
        self.head32 = DetectionHead(1024, 512, num_classes, *layer_parameters)
        self.reduce32 = ConvBNLeaky(512, 256, 1, 1, *layer_parameters)
        self.head16 = DetectionHead(256 + 512, 256, num_classes, *layer_parameters)
        self.reduce16 = ConvBNLeaky(256, 128, 1, 1, *layer_parameters)
        self.head8 = DetectionHead(128 + 256, 128, num_classes, *layer_parameters)

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        feat8, feat16, feat32 = self.backbone(x)

        # Начинаем с самой грубой карты, затем передаём признаки вверх по пирамиде.
        pred32, route32 = self.head32(feat32)
        # Уменьшаем число каналов, увеличиваем разрешение и объединяем со skip-картой.
        up32 = F.interpolate(self.reduce32(route32), size=feat16.shape[-2:], mode="nearest")
        pred16, route16 = self.head16(torch.cat((up32, feat16), dim=1))
        up16 = F.interpolate(self.reduce16(route16), size=feat8.shape[-2:], mode="nearest")
        pred8, _ = self.head8(torch.cat((up16, feat8), dim=1))

        # Сначала мелкие объекты; порядок совпадает с anchors из конфигурации.
        return pred8, pred16, pred32

    def decode(
        self,
        predictions: Sequence[Tensor],
        image_size: tuple[int, int],
    ) -> Tensor:
        """Декодировать логиты в нормализованные ``(cx, cy, w, h, obj, class_probs...)``.

        Args:
            predictions: Три тензора, возвращённые методом ``forward``.
            image_size: Исходный размер входа ``(height, width)`` в пикселях.

        Возвращает:
            Тензор формы ``(batch, total_predictions, 5 + num_classes)``.
        """
        if len(predictions) != 3:
            raise ValueError("predictions должны содержать выходы с шагами 8, 16 и 32")
        image_h, image_w = image_size
        if image_h <= 0 or image_w <= 0:
            raise ValueError("значения image_size должны быть положительными")

        decoded = []
        attrs = self.num_classes + 5
        for scale, prediction in enumerate(predictions):
            batch, _, grid_h, grid_w = prediction.shape
            # Перегруппировываем выход Conv2d в [batch, anchor, row, column, field].
            raw = prediction.reshape(batch, 3, attrs, grid_h, grid_w).permute(0, 1, 3, 4, 2)
            device, dtype = prediction.device, prediction.dtype
            y, x = torch.meshgrid(
                torch.arange(grid_h, device=device, dtype=dtype),
                torch.arange(grid_w, device=device, dtype=dtype),
                indexing="ij",
            )
            grid = torch.stack((x, y), dim=-1).view(1, 1, grid_h, grid_w, 2)
            stride = prediction.new_tensor((image_w / grid_w, image_h / grid_h))
            anchors = self.anchors[scale].to(device=device, dtype=dtype).view(1, 3, 1, 1, 2)
            # Центр — sigmoid-смещение в ячейке; размер — exp(log-размера) * якорь.
            center = (raw[..., 0:2].sigmoid() + grid) * stride
            size = raw[..., 2:4].clamp(-self.max_log_wh, self.max_log_wh).exp() * anchors
            normalizer = prediction.new_tensor((image_w, image_h))
            boxes = torch.cat((center / normalizer, size / normalizer), dim=-1)
            scores = raw[..., 4:].sigmoid()
            decoded.append(torch.cat((boxes, scores), dim=-1).reshape(batch, -1, attrs))
        return torch.cat(decoded, dim=1)
