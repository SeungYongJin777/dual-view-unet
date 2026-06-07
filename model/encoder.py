import torch
import torch.nn as nn
import torchvision.models as models


class DoubleConv(nn.Module):
    """(Conv 3x3 → BN → ReLU) × 2  — milesial/Pytorch-UNet 패턴"""

    def __init__(self, in_channels, out_channels, mid_channels=None):
        super().__init__()
        if mid_channels is None:
            mid_channels = out_channels
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.double_conv(x)


class SharedEncoder(nn.Module):
    """
    ResNet-34 pretrained 인코더.
    segmentation_models.pytorch의 stage 분리 패턴 참고.

    반환 feature:
        s1        : (B,  64, H/4,  W/4)
        s2        : (B, 128, H/8,  W/8)
        s3        : (B, 256, H/16, W/16)
        bottleneck: (B, 512, H/32, W/32)
    """

    def __init__(self, pretrained=True):
        super().__init__()
        weights = 'IMAGENET1K_V1' if pretrained else None
        resnet = models.resnet34(weights=weights)

        # Stem: conv1 + bn1 + relu  →  64ch, H/2
        self.stem = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu)

        # Layer1: maxpool + layer1  →  64ch, H/4   (s1)
        self.layer1 = nn.Sequential(resnet.maxpool, resnet.layer1)

        # Layer2: stride-2 conv  →  128ch, H/8    (s2)
        self.layer2 = resnet.layer2

        # Layer3: stride-2 conv  →  256ch, H/16   (s3)
        self.layer3 = resnet.layer3

        # Layer4 (bottleneck)  →  512ch, H/32
        self.layer4 = resnet.layer4

    def forward(self, x):
        s0 = self.stem(x)             # 64ch,  H/2  (skip으로 사용 안 함)
        s1 = self.layer1(s0)          # 64ch,  H/4
        s2 = self.layer2(s1)          # 128ch, H/8
        s3 = self.layer3(s2)          # 256ch, H/16
        bottleneck = self.layer4(s3)  # 512ch, H/32

        return {
            's1': s1,
            's2': s2,
            's3': s3,
            'bottleneck': bottleneck,
        }
