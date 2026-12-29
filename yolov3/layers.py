"""Переиспользуемые свёрточные и детекционные блоки YOLOv3."""

from torch import Tensor, nn


class ConvBNLeaky(nn.Module):
    """Свёрточный блок Darknet: свёртка, пакетная нормализация и Leaky ReLU."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int,
        batch_norm_epsilon: float,
        batch_norm_momentum: float,
        leaky_relu_slope: float,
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
        self.bn = nn.BatchNorm2d(
            out_channels,
            eps=batch_norm_epsilon,
            momentum=batch_norm_momentum,
        )
        self.activation = nn.LeakyReLU(leaky_relu_slope, inplace=True)

    def forward(self, x: Tensor) -> Tensor:
        return self.activation(self.bn(self.conv(x)))


class ResidualBlock(nn.Module):
    """Двухсвёрточный остаточный блок Darknet-53."""

    def __init__(
        self,
        channels: int,
        batch_norm_epsilon: float,
        batch_norm_momentum: float,
        leaky_relu_slope: float,
    ):
        super().__init__()
        hidden_channels = channels // 2
        self.conv1 = ConvBNLeaky(
            channels,
            hidden_channels,
            1,
            1,
            batch_norm_epsilon,
            batch_norm_momentum,
            leaky_relu_slope,
        )
        self.conv2 = ConvBNLeaky(
            hidden_channels,
            channels,
            3,
            1,
            batch_norm_epsilon,
            batch_norm_momentum,
            leaky_relu_slope,
        )

    def forward(self, x: Tensor) -> Tensor:
        # Остаточная связь сохраняет исходные признаки и добавляет преобразование.
        return x + self.conv2(self.conv1(x))


class DarknetStage(nn.Module):
    """Свёртка с шагом 2 для уменьшения карты и остаточные блоки."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        num_blocks: int,
        batch_norm_epsilon: float,
        batch_norm_momentum: float,
        leaky_relu_slope: float,
    ):
        super().__init__()
        self.downsample = ConvBNLeaky(
            in_channels,
            out_channels,
            3,
            2,
            batch_norm_epsilon,
            batch_norm_momentum,
            leaky_relu_slope,
        )
        self.residuals = nn.Sequential(
            *(
                ResidualBlock(
                    out_channels,
                    batch_norm_epsilon,
                    batch_norm_momentum,
                    leaky_relu_slope,
                )
                for _ in range(num_blocks)
            )
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.residuals(self.downsample(x))


class DetectionHead(nn.Module):
    """Пятисвёрточный блок признаков и предсказательный слой YOLOv3."""

    def __init__(
        self,
        in_channels: int,
        route_channels: int,
        num_classes: int,
        batch_norm_epsilon: float,
        batch_norm_momentum: float,
        leaky_relu_slope: float,
    ):
        super().__init__()

        def conv(in_channels: int, out_channels: int, kernel_size: int) -> ConvBNLeaky:
            return ConvBNLeaky(
                in_channels,
                out_channels,
                kernel_size,
                1,
                batch_norm_epsilon,
                batch_norm_momentum,
                leaky_relu_slope,
            )

        # route — выход после пяти свёрток; он идёт в следующую ступень пирамиды.
        self.features = nn.Sequential(
            conv(in_channels, route_channels, 1),
            conv(route_channels, route_channels * 2, 3),
            conv(route_channels * 2, route_channels, 1),
            conv(route_channels, route_channels * 2, 3),
            conv(route_channels * 2, route_channels, 1),
        )
        self.predict = nn.Sequential(
            conv(route_channels, route_channels * 2, 3),
            # На каждый из трёх якорей выдаём 4 координаты, objectness и классы.
            nn.Conv2d(route_channels * 2, 3 * (num_classes + 5), 1, stride=1, padding=0, bias=True),
        )

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        route = self.features(x)
        return self.predict(route), route
