"""
Dual-View U-Net 학습 스크립트.

사용 예시:
    # 65-class (Mapillary 전체)
    python train.py --uavid_dir /data/uavid --mapillary_dir /data/mapillary

    # 5-class (Mapillary 축소)
    python train.py --uavid_dir /data/uavid --mapillary_dir /data/mapillary --road_5class

학습 전략: 2-stage
    Stage 1 — 인코더 freeze, 디코더만 학습 (stage1_epochs)
    Stage 2 — 전체 unfreeze, 낮은 lr로 fine-tuning (stage2_epochs)
"""

import argparse
import torch
from torch.utils.data import DataLoader
from itertools import zip_longest
from tqdm import tqdm

from model import DualViewUNet
from data import UAVidDataset, MapillaryDataset
from utils import SegmentationLoss, compute_miou


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--uavid_dir',     required=True)
    p.add_argument('--mapillary_dir', required=True)
    p.add_argument('--road_5class',   action='store_true',
                   help='Mapillary를 5-class로 축소 (기본: 65-class)')
    p.add_argument('--img_size',      type=int, default=512)
    p.add_argument('--batch_size',    type=int, default=4)
    p.add_argument('--stage1_epochs', type=int, default=15,
                   help='인코더 freeze 단계 epoch 수')
    p.add_argument('--stage2_epochs', type=int, default=35,
                   help='전체 unfreeze 단계 epoch 수')
    p.add_argument('--save_path',     default='dual_unet_trained.pth')
    p.add_argument('--resume',        default=None,
                   help='재개할 체크포인트 경로')
    return p.parse_args()


def make_loaders(args):
    road_classes = 5 if args.road_5class else 65

    uavid_train = UAVidDataset(args.uavid_dir, split='train', img_size=args.img_size)
    uavid_val   = UAVidDataset(args.uavid_dir, split='val',   img_size=args.img_size)

    map_train = MapillaryDataset(
        args.mapillary_dir, split='training',   img_size=args.img_size,
        remap_5class=args.road_5class,
    )
    map_val = MapillaryDataset(
        args.mapillary_dir, split='validation', img_size=args.img_size,
        remap_5class=args.road_5class,
    )

    train_loaders = {
        'top':  DataLoader(uavid_train, batch_size=args.batch_size, shuffle=True,  num_workers=4, pin_memory=True),
        'road': DataLoader(map_train,   batch_size=args.batch_size, shuffle=True,  num_workers=4, pin_memory=True),
    }
    val_loaders = {
        'top':  DataLoader(uavid_val, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True),
        'road': DataLoader(map_val,   batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True),
    }
    return train_loaders, val_loaders, road_classes


def train_one_epoch(model, loaders, criteria, optimizer, device):
    model.train()
    total_loss = {'top': 0.0, 'road': 0.0}
    steps = {'top': 0, 'road': 0}

    # UAVid와 Mapillary를 같은 epoch 안에서 교대로 학습
    # 길이가 다를 경우 zip_longest로 짧은 쪽을 None 패딩
    for top_batch, road_batch in zip_longest(loaders['top'], loaders['road']):
        for view_type, batch in [('top', top_batch), ('road', road_batch)]:
            if batch is None:
                continue
            images, masks = batch
            images = images.to(device)
            masks  = masks.to(device)

            logits = model(images, view_type=view_type)
            loss   = criteria[view_type](logits, masks)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss[view_type] += loss.item()
            steps[view_type] += 1

    return {k: total_loss[k] / max(steps[k], 1) for k in total_loss}


@torch.no_grad()
def validate(model, loaders, criteria, device):
    model.eval()
    results = {}
    for view_type, loader in loaders.items():
        total_loss = 0.0
        for images, masks in loader:
            images = images.to(device)
            masks  = masks.to(device)
            logits = model(images, view_type=view_type)
            total_loss += criteria[view_type](logits, masks).item()
        results[view_type] = total_loss / len(loader)
    return results


def set_encoder_grad(model, requires_grad: bool):
    for p in model.encoder.parameters():
        p.requires_grad = requires_grad


def train():
    args   = parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')

    train_loaders, val_loaders, road_classes = make_loaders(args)

    model = DualViewUNet(
        top_classes=8,
        road_classes=road_classes,
        pretrained=True,
    ).to(device)

    if args.resume:
        model.load_state_dict(torch.load(args.resume, map_location=device))
        print(f'Resumed from {args.resume}')

    criteria = {
        'top':  SegmentationLoss(num_classes=8).to(device),
        'road': SegmentationLoss(num_classes=road_classes).to(device),
    }

    # ── Stage 1: 인코더 freeze, 디코더만 학습 ──────────────────────────
    print(f'\n=== Stage 1: decoder-only ({args.stage1_epochs} epochs) ===')
    set_encoder_grad(model, False)
    optimizer = torch.optim.Adam([
        {'params': model.top_decoder.parameters(),  'lr': 1e-3},
        {'params': model.road_decoder.parameters(), 'lr': 1e-3},
    ])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.stage1_epochs
    )

    for epoch in range(1, args.stage1_epochs + 1):
        train_loss = train_one_epoch(model, train_loaders, criteria, optimizer, device)
        val_loss   = validate(model, val_loaders, criteria, device)
        scheduler.step()
        print(
            f'[S1 {epoch:02d}/{args.stage1_epochs}] '
            f'train top={train_loss["top"]:.4f} road={train_loss["road"]:.4f} | '
            f'val top={val_loss["top"]:.4f} road={val_loss["road"]:.4f}'
        )

    # ── Stage 2: 전체 unfreeze, 낮은 lr fine-tuning ────────────────────
    print(f'\n=== Stage 2: full fine-tuning ({args.stage2_epochs} epochs) ===')
    set_encoder_grad(model, True)
    optimizer = torch.optim.AdamW([
        {'params': model.encoder.parameters(),      'lr': 1e-5},
        {'params': model.top_decoder.parameters(),  'lr': 1e-4},
        {'params': model.road_decoder.parameters(), 'lr': 1e-4},
    ], weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.stage2_epochs
    )

    for epoch in range(1, args.stage2_epochs + 1):
        train_loss = train_one_epoch(model, train_loaders, criteria, optimizer, device)
        val_loss   = validate(model, val_loaders, criteria, device)
        scheduler.step()
        print(
            f'[S2 {epoch:02d}/{args.stage2_epochs}] '
            f'train top={train_loss["top"]:.4f} road={train_loss["road"]:.4f} | '
            f'val top={val_loss["top"]:.4f} road={val_loss["road"]:.4f}'
        )

    torch.save(model.state_dict(), args.save_path)
    print(f'\nSaved → {args.save_path}')


if __name__ == '__main__':
    train()
