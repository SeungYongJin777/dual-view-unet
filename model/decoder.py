import torch
import torch.nn as nn
import torch.nn.functional as F

from .encoder import DoubleConv


class UpBlock(nn.Module):
    """
    ConvTranspose2d 업샘플 + skip concat + DoubleConv.
    milesial/Pytorch-UNet의 Up 클래스 패턴 참고.

    채널 흐름:
        in_channels  → ConvTranspose2d → in_channels // 2
        concat skip (in_channels // 2 + skip_channels) → DoubleConv → out_channels
    """

    def __init__(self, in_channels, out_channels):
        super().__init__()
        # 업샘플하면서 채널 반으로
        self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
        # concat 후 채널 정리: (in_channels // 2 + in_channels // 2) = in_channels
        self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x, skip):
        x = self.up(x)

        # stride 반올림으로 생기는 H/W 1픽셀 차이 보정 (milesial 원본 패턴)
        diff_y = skip.size(2) - x.size(2)
        diff_x = skip.size(3) - x.size(3)
        x = F.pad(x, [diff_x // 2, diff_x - diff_x // 2,
                       diff_y // 2, diff_y - diff_y // 2])

        x = torch.cat([skip, x], dim=1)
        return self.conv(x)


class OutConv(nn.Module):
    """1×1 Conv로 채널을 클래스 수에 맞춤 — milesial/Pytorch-UNet의 OutConv 그대로"""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        return self.conv(x)


class DecoderHead(nn.Module):
    """
    U-Net 디코더 헤드 하나.
    pytorch/vision DeepLabV3의 멀티 헤드 분리 패턴 참고.

    채널 흐름 (encoder_channels 기본값 기준):
        bottleneck (512) → up1 + concat s3(256) → 256  H/16
                         → up2 + concat s2(128) → 128  H/8
                         → up3 + concat s1(64)  →  64  H/4
                         → outconv              → num_classes  H/4
        (원본 해상도 복원은 DualViewUNet.forward에서 bilinear upsample)

    num_classes를 바꾸면 top-view / road-view 어디에든 재사용 가능.
    """

    # 인코더 채널 수: (bottleneck, s3, s2, s1)
    ENCODER_CHANNELS = (512, 256, 128, 64)

    def __init__(self, num_classes: int):
        super().__init__()
        c = self.ENCODER_CHANNELS

        self.up1 = UpBlock(c[0], c[1])   # 512 → 256
        self.up2 = UpBlock(c[1], c[2])   # 256 → 128
        self.up3 = UpBlock(c[2], c[3])   # 128 →  64
        self.outconv = OutConv(c[3], num_classes)

    def forward(self, bottleneck, skips: dict):
        """
        Args:
            bottleneck: (B, 512, H/32, W/32)
            skips:      dict with keys 's1', 's2', 's3'
        Returns:
            logits: (B, num_classes, H/4, W/4)
        """
        x = self.up1(bottleneck, skips['s3'])  # → 256, H/16
        x = self.up2(x,          skips['s2'])  # → 128, H/8
        x = self.up3(x,          skips['s1'])  # →  64, H/4
        return self.outconv(x)                 # → num_classes, H/4
