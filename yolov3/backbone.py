"""Извлекатель признаков Darknet-53."""

from torch import Tensor, nn

from .layers import ConvBNLeaky, DarknetStage


class Darknet53(nn.Module):
    """Darknet-53, возвращающий карты признаков с шагами 8, 16 и 32."""

    def __init__(
        self,
        batch_norm_epsilon: float,
        batch_norm_momentum: float,
        leaky_relu_slope: float,
    ):
        super().__init__()
        self.stem = ConvBNLeaky(
            3, 32, 3, 1, batch_norm_epsilon, batch_norm_momentum, leaky_relu_slope
        )
        # Число остаточных блоков по стадиям Darknet-53: 1, 2, 8, 8, 4.
        self.stage1 = DarknetStage(
            32, 64, 1, batch_norm_epsilon, batch_norm_momentum, leaky_relu_slope
        )
        self.stage2 = DarknetStage(
            64, 128, 2, batch_norm_epsilon, batch_norm_momentum, leaky_relu_slope
        )
        self.stage3 = DarknetStage(
            128, 256, 8, batch_norm_epsilon, batch_norm_momentum, leaky_relu_slope
        )
        self.stage4 = DarknetStage(
            256, 512, 8, batch_norm_epsilon, batch_norm_momentum, leaky_relu_slope
        )
        self.stage5 = DarknetStage(
            512, 1024, 4, batch_norm_epsilon, batch_norm_momentum, leaky_relu_slope
        )

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        # Эти три карты идут в головы детектора и становятся skip-связями пирамиды.
        feat8 = self.stage3(x)
        feat16 = self.stage4(feat8)
        feat32 = self.stage5(feat16)
        return feat8, feat16, feat32
