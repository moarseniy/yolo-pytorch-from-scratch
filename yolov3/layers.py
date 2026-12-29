"""Переиспользуемые свёрточные и детекционные блоки YOLOv3."""

from torch import Tensor, nn


class ConvBNLeaky(nn.Module):
    """Свёрточный блок Darknet: свёртка, пакетная нормализация и Leaky ReLU."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
    ):
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=kernel_size // 2,
            bias=False,
        )
        self.bn = nn.BatchNorm2d(out_channels, eps=1e-5, momentum=0.1)
        self.activation = nn.LeakyReLU(0.1, inplace=True)

    def forward(self, x: Tensor) -> Tensor:
        return self.activation(self.bn(self.conv(x)))


class ResidualBlock(nn.Module):
    """Двухсвёрточный остаточный блок Darknet-53."""

    def __init__(self, channels: int):
        super().__init__()
        hidden_channels = channels // 2
        self.conv1 = ConvBNLeaky(channels, hidden_channels, 1)
        self.conv2 = ConvBNLeaky(hidden_channels, channels, 3)

    def forward(self, x: Tensor) -> Tensor:
        return x + self.conv2(self.conv1(x))


class DarknetStage(nn.Module):
    """Свёртка с шагом 2 для уменьшения карты и остаточные блоки."""

    def __init__(self, in_channels: int, out_channels: int, num_blocks: int):
        super().__init__()
        self.downsample = ConvBNLeaky(in_channels, out_channels, 3, stride=2)
        self.residuals = nn.Sequential(
            *(ResidualBlock(out_channels) for _ in range(num_blocks))
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.residuals(self.downsample(x))


class DetectionHead(nn.Module):
    """Пятисвёрточный блок признаков и предсказательный слой YOLOv3."""

    def __init__(self, in_channels: int, route_channels: int, num_classes: int):
        super().__init__()
        self.features = nn.Sequential(
            ConvBNLeaky(in_channels, route_channels, 1),
            ConvBNLeaky(route_channels, route_channels * 2, 3),
            ConvBNLeaky(route_channels * 2, route_channels, 1),
            ConvBNLeaky(route_channels, route_channels * 2, 3),
            ConvBNLeaky(route_channels * 2, route_channels, 1),
        )
        self.predict = nn.Sequential(
            ConvBNLeaky(route_channels, route_channels * 2, 3),
            nn.Conv2d(route_channels * 2, 3 * (num_classes + 5), 1),
        )

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        route = self.features(x)
        return self.predict(route), route
