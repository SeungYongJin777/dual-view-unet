import torch
import torch.nn as nn
import numpy as np


class SegmentationLoss(nn.Module):
    """CrossEntropyLoss 기반 segmentation loss. class_weights로 불균형 보정 가능."""

    def __init__(self, num_classes: int, class_weights=None, ignore_index: int = -100):
        super().__init__()
        self.criterion = nn.CrossEntropyLoss(weight=class_weights, ignore_index=ignore_index)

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


def fast_hist(pred: np.ndarray, target: np.ndarray,
              num_classes: int, ignore_index: int = -100) -> np.ndarray:
    """혼동 행렬(confusion matrix) 누적. ignore_index 픽셀은 제외."""
    mask = target != ignore_index
    hist = np.bincount(
        num_classes * target[mask].astype(np.int64) + pred[mask].astype(np.int64),
        minlength=num_classes ** 2,
    ).reshape(num_classes, num_classes)
    return hist


def compute_metrics_from_hist(hist: np.ndarray, vegetation_classes: list) -> dict:
    """
    혼동 행렬로부터 mIoU / Vegetation IoU / Pixel Accuracy 계산.

    Returns:
        dict with keys: miou, veg_iou, pixel_acc  (모두 0~1 float)
    """
    intersection = np.diag(hist)
    union = hist.sum(axis=1) + hist.sum(axis=0) - intersection
    iou_per_class = np.where(union > 0, intersection / union, np.nan)

    miou = float(np.nanmean(iou_per_class))

    veg_ious = [iou_per_class[c] for c in vegetation_classes
                if not np.isnan(iou_per_class[c])]
    veg_iou = float(np.mean(veg_ious)) if veg_ious else 0.0

    total = hist.sum()
    pixel_acc = float(intersection.sum() / total) if total > 0 else 0.0

    return {'miou': miou, 'veg_iou': veg_iou, 'pixel_acc': pixel_acc}
