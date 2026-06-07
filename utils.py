import torch
import torch.nn as nn
import numpy as np


class SegmentationLoss(nn.Module):
    """CrossEntropyLoss 기반 segmentation loss. class_weights로 불균형 보정 가능."""

    def __init__(self, num_classes: int, class_weights=None):
        super().__init__()
        self.criterion = nn.CrossEntropyLoss(weight=class_weights)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        logits:  (B, C, H, W)
        targets: (B, H, W)  정수 라벨 0 ~ C-1
        """
        return self.criterion(logits, targets)


def compute_miou(pred: np.ndarray, target: np.ndarray, num_classes: int) -> float:
    """
    mean IoU 계산. 배치 단위가 아닌 단일 이미지 기준.
    pred, target: (H, W) numpy array
    """
    ious = []
    for c in range(num_classes):
        pred_c   = pred == c
        target_c = target == c
        intersection = (pred_c & target_c).sum()
        union        = (pred_c | target_c).sum()
        if union == 0:
            continue
        ious.append(intersection / union)
    return float(np.mean(ious)) if ious else 0.0
