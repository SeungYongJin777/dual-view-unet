"""
실제 데이터 2장씩으로 전체 학습 파이프라인 샘플 테스트.
forward → loss → backward → val loss 까지 실제 이미지로 검증.
"""

import sys
sys.path.insert(0, '.')

import torch
from torch.utils.data import DataLoader, Subset
from itertools import zip_longest

from model import DualViewUNet
from data import UAVidDataset, CityscapesDataset
from utils import SegmentationLoss

UAVID_DIR      = './data/uavid'
CITYSCAPES_DIR = './data/cityscpaes'
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
ROAD_CLASSES = 19

print(f'Device: {DEVICE}')
print()


# ── 1. 실제 데이터 2장씩 로드 ─────────────────────────────────────────────
print('[1] 실제 데이터셋 로드 (train/val 각 2장) ...')

uavid_train = Subset(UAVidDataset(UAVID_DIR, split='train'), indices=[0, 1])
uavid_val   = Subset(UAVidDataset(UAVID_DIR, split='val'),   indices=[0, 1])
city_train  = Subset(CityscapesDataset(CITYSCAPES_DIR, split='train'), indices=[0, 1])
city_val    = Subset(CityscapesDataset(CITYSCAPES_DIR, split='val'),   indices=[0, 1])

train_loaders = {
    'top':  DataLoader(uavid_train, batch_size=2),
    'road': DataLoader(city_train,  batch_size=2),
}
val_loaders = {
    'top':  DataLoader(uavid_val, batch_size=2),
    'road': DataLoader(city_val,  batch_size=2),
}

img, mask = uavid_train[0]
print(f'  UAVid   image={tuple(img.shape)}, mask={tuple(mask.shape)}, classes={mask.unique().tolist()}')
img, mask = city_train[0]
print(f'  Cityscapes image={tuple(img.shape)}, mask={tuple(mask.shape)}, classes={mask.unique().tolist()}')


# ── 2. 모델 생성 ─────────────────────────────────────────────────────────
print('\n[2] 모델 생성 (pretrained=True) ...')
model = DualViewUNet(top_classes=8, road_classes=ROAD_CLASSES, pretrained=True).to(DEVICE)
print(f'  파라미터 수: {sum(p.numel() for p in model.parameters()):,}')


# ── 3. Loss 설정 ──────────────────────────────────────────────────────────
criteria = {
    'top':  SegmentationLoss(num_classes=8).to(DEVICE),
    'road': SegmentationLoss(num_classes=ROAD_CLASSES, ignore_index=255).to(DEVICE),
}


# ── 4. Stage 1: 인코더 freeze, 디코더만 학습 (3 step) ────────────────────
print('\n[3] Stage 1 — 인코더 freeze, 디코더 학습 (3 step) ...')
for p in model.encoder.parameters():
    p.requires_grad = False

optimizer = torch.optim.Adam([
    {'params': model.top_decoder.parameters(),  'lr': 1e-3},
    {'params': model.road_decoder.parameters(), 'lr': 1e-3},
])

model.train()
for step, (top_batch, road_batch) in enumerate(
    zip_longest(train_loaders['top'], train_loaders['road'])
):
    for view_type, batch in [('top', top_batch), ('road', road_batch)]:
        if batch is None:
            continue
        images, masks = batch
        images, masks = images.to(DEVICE), masks.to(DEVICE)
        logits = model(images, view_type=view_type)
        loss   = criteria[view_type](logits, masks)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        print(f'  step {step+1} [{view_type}] loss={loss.item():.4f}  '
              f'logits={tuple(logits.shape)}  encoder_grad=False')


# ── 5. Stage 2: 전체 unfreeze, fine-tuning (3 step) ──────────────────────
print('\n[4] Stage 2 — 전체 unfreeze, fine-tuning (3 step) ...')
for p in model.encoder.parameters():
    p.requires_grad = True

optimizer = torch.optim.AdamW([
    {'params': model.encoder.parameters(),      'lr': 1e-5},
    {'params': model.top_decoder.parameters(),  'lr': 1e-4},
    {'params': model.road_decoder.parameters(), 'lr': 1e-4},
], weight_decay=1e-4)

model.train()
for step, (top_batch, road_batch) in enumerate(
    zip_longest(train_loaders['top'], train_loaders['road'])
):
    for view_type, batch in [('top', top_batch), ('road', road_batch)]:
        if batch is None:
            continue
        images, masks = batch
        images, masks = images.to(DEVICE), masks.to(DEVICE)
        logits = model(images, view_type=view_type)
        loss   = criteria[view_type](logits, masks)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        print(f'  step {step+1} [{view_type}] loss={loss.item():.4f}  encoder_grad=True')


# ── 6. Validation loss ────────────────────────────────────────────────────
print('\n[5] Validation loss ...')
model.eval()
with torch.no_grad():
    for view_type, loader in val_loaders.items():
        for images, masks in loader:
            images, masks = images.to(DEVICE), masks.to(DEVICE)
            logits = model(images, view_type=view_type)
            loss   = criteria[view_type](logits, masks)
            pred   = logits.argmax(dim=1)
            print(f'  [{view_type}] val_loss={loss.item():.4f}  pred_shape={tuple(pred.shape)}  '
                  f'pred_classes={pred.unique().tolist()}')


# ── 7. 체크포인트 저장/로드 ───────────────────────────────────────────────
print('\n[6] 체크포인트 저장/로드 ...')
torch.save(model.state_dict(), '/tmp/sample_ckpt.pth')
model2 = DualViewUNet(top_classes=8, road_classes=ROAD_CLASSES, pretrained=False).to(DEVICE)
model2.load_state_dict(torch.load('/tmp/sample_ckpt.pth', map_location=DEVICE, weights_only=True))
print('  save → load 완료')


print()
print('=' * 55)
print('실제 데이터 샘플 테스트 전체 통과')
print('=' * 55)
