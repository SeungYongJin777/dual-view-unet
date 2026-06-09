"""
전체 파이프라인 smoke test.
실제 데이터 없이 더미 데이터로 model → loss → backward → inference 흐름 전체 검증.
"""

import torch
import torch.nn.functional as F
import numpy as np
from torch.utils.data import DataLoader, TensorDataset

from model import DualViewUNet
from utils import SegmentationLoss, compute_miou

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
B, H, W = 2, 256, 256

print(f"Device: {DEVICE}")
print()


# ── 1. 모델 생성 ──────────────────────────────────────────────────────────────
print("[1] 모델 생성 (pretrained=False) ...")
model = DualViewUNet(top_classes=8, road_classes=65, pretrained=False).to(DEVICE)
total  = sum(p.numel() for p in model.parameters())
enc    = sum(p.numel() for p in model.encoder.parameters())
top_d  = sum(p.numel() for p in model.top_decoder.parameters())
road_d = sum(p.numel() for p in model.road_decoder.parameters())
print(f"    Total: {total:,}  |  Encoder: {enc:,}  |  TopDec: {top_d:,}  |  RoadDec: {road_d:,}")


# ── 2. Forward pass ───────────────────────────────────────────────────────────
print("[2] Forward pass ...")
dummy_img = torch.randn(B, 3, H, W).to(DEVICE)

top_out  = model(dummy_img, view_type='top')
road_out = model(dummy_img, view_type='road')

assert top_out.shape  == (B, 8,  H, W), f"top shape 오류: {top_out.shape}"
assert road_out.shape == (B, 65, H, W), f"road shape 오류: {road_out.shape}"
print(f"    top  output: {tuple(top_out.shape)}  ✓")
print(f"    road output: {tuple(road_out.shape)}  ✓")


# ── 3. Loss 계산 ──────────────────────────────────────────────────────────────
print("[3] Loss 계산 ...")
top_criterion  = SegmentationLoss(num_classes=8).to(DEVICE)
road_criterion = SegmentationLoss(num_classes=65).to(DEVICE)

top_mask  = torch.randint(0, 8,  (B, H, W)).to(DEVICE)
road_mask = torch.randint(0, 65, (B, H, W)).to(DEVICE)

top_loss  = top_criterion(top_out,   top_mask)
road_loss = road_criterion(road_out, road_mask)

print(f"    top  loss: {top_loss.item():.4f}  ✓")
print(f"    road loss: {road_loss.item():.4f}  ✓")


# ── 4. Backward pass ──────────────────────────────────────────────────────────
print("[4] Backward pass ...")
optimizer = torch.optim.AdamW([
    {'params': model.encoder.parameters(),      'lr': 1e-5},
    {'params': model.top_decoder.parameters(),  'lr': 1e-3},
    {'params': model.road_decoder.parameters(), 'lr': 1e-3},
], weight_decay=1e-4)

optimizer.zero_grad()
(top_loss + road_loss).backward()
optimizer.step()
print("    backward + optimizer.step()  ✓")


# ── 5. DataLoader 시뮬레이션 ──────────────────────────────────────────────────
print("[5] DataLoader 시뮬레이션 (더미 배치 3개) ...")
dummy_ds = TensorDataset(
    torch.randn(6, 3, H, W),
    torch.randint(0, 8, (6, H, W)),
)
loader = DataLoader(dummy_ds, batch_size=B, shuffle=True)

model.train()
for i, (imgs, masks) in enumerate(loader):
    imgs, masks = imgs.to(DEVICE), masks.to(DEVICE)
    logits = model(imgs, view_type='top')
    loss   = top_criterion(logits, masks)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
print(f"    {len(loader)}개 배치 학습 루프 통과  ✓")


# ── 6. Inference 시뮬레이션 ───────────────────────────────────────────────────
print("[6] Inference 시뮬레이션 ...")
model.eval()
with torch.no_grad():
    logits = model(dummy_img, view_type='top')
    pred   = torch.argmax(logits, dim=1).squeeze(0).cpu().numpy()  # (H, W)

gvi_classes = [3, 4]
veg_pixels  = sum((pred == c).sum() for c in gvi_classes)
gvi         = veg_pixels / pred.size
print(f"    pred shape: {pred.shape}  ✓")
print(f"    GVI (더미): {gvi:.4f}  ✓")


# ── 7. mIoU 계산 ──────────────────────────────────────────────────────────────
print("[7] mIoU 계산 ...")
dummy_target = np.random.randint(0, 8, (H, W))
miou = compute_miou(pred, dummy_target, num_classes=8)
print(f"    mIoU (더미): {miou:.4f}  ✓")


# ── 8. 체크포인트 저장/로드 ───────────────────────────────────────────────────
print("[8] 체크포인트 저장/로드 ...")
torch.save(model.state_dict(), '/tmp/test_ckpt.pth')
model2 = DualViewUNet(top_classes=8, road_classes=65, pretrained=False).to(DEVICE)
model2.load_state_dict(torch.load('/tmp/test_ckpt.pth', map_location=DEVICE, weights_only=True))
print("    save → load  ✓")


print()
print("=" * 50)
print("전체 파이프라인 smoke test 통과")
print("=" * 50)
