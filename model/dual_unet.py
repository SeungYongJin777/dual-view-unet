import torch
import torch.nn as nn
import torch.nn.functional as F

from .encoder import SharedEncoder
from .decoder import DecoderHead


class DualViewUNet(nn.Module):
    """
    Shared ResNet-34 Encoder + Dual Decoder Head.

    pytorch/vision DeepLabV3의 멀티헤드 패턴 참고:
        self.encoder      — 공유 인코더 (ResNet-34 pretrained)
        self.top_decoder  — UAVid  탑뷰  segmentation head  (top_classes=8)
        self.road_decoder — Mapillary 로드뷰 segmentation head (road_classes=65)

    road_classes 기본값은 Mapillary Vistas v2.0 전체 클래스 수(65).
    축소 버전(5 classes 등)을 쓰고 싶으면 생성 시 road_classes=5 로 전달.
    """

    def __init__(
        self,
        top_classes: int = 8,
        road_classes: int = 65,
        pretrained: bool = True,
    ):
        super().__init__()

        self.encoder = SharedEncoder(pretrained=pretrained)
        self.top_decoder  = DecoderHead(num_classes=top_classes)
        self.road_decoder = DecoderHead(num_classes=road_classes)

    def forward(self, x: torch.Tensor, view_type: str = 'top') -> torch.Tensor:
        """
        Args:
            x:         (B, 3, H, W)  ImageNet 정규화된 입력
            view_type: 'top' | 'road'
        Returns:
            logits: (B, num_classes, H, W)  원본 해상도로 복원됨
        """
        features = self.encoder(x)

        if view_type == 'top':
            logits = self.top_decoder(features['bottleneck'], features)
        elif view_type == 'road':
            logits = self.road_decoder(features['bottleneck'], features)
        else:
            raise ValueError(f"view_type은 'top' 또는 'road'여야 합니다. 받은 값: {view_type!r}")

        # H/4 → 원본 해상도로 복원
        logits = F.interpolate(logits, size=x.shape[2:], mode='bilinear', align_corners=False)
        return logits

    def encoder_params(self):
        return self.encoder.parameters()

    def decoder_params(self):
        return list(self.top_decoder.parameters()) + list(self.road_decoder.parameters())
