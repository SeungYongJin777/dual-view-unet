"""
Dual-View U-Net 학습 스크립트.

사용 예시:
    python train.py --uavid_dir ./data/uavid --cityscapes_dir ./data/cityscpaes

    # wandb 끄고 싶을 때
    python train.py --uavid_dir ./data/uavid --cityscapes_dir ./data/cityscpaes --no_wandb

학습 전략: 2-stage
    Stage 1 — 인코더 freeze, 디코더만 학습 (stage1_epochs)
    Stage 2 — 전체 unfreeze, 낮은 lr로 fine-tuning (stage2_epochs)
"""

import argparse
import os
import torch
from torch.utils.data import DataLoader
from itertools import zip_longest

import numpy as np

from model import DualViewUNet
from data import (UAVidDataset, CityscapesDataset,
                  UAVID_VEGETATION_CLASSES, UAVID_CLASS_WEIGHTS,
                  CITYSCAPES_VEGETATION_CLASSES)
from utils import SegmentationLoss, fast_hist, compute_metrics_from_hist

ROAD_CLASSES = 19  # Cityscapes training classes

# view_type별 설정
_NUM_CLASSES    = {'top': 8,    'road': ROAD_CLASSES}
_IGNORE_INDEX   = {'top': -100, 'road': 255}
_VEG_CLASSES    = {'top': UAVID_VEGETATION_CLASSES, 'road': CITYSCAPES_VEGETATION_CLASSES}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--uavid_dir',       required=True)
    p.add_argument('--cityscapes_dir',  required=True)
    p.add_argument('--img_size',        type=int, default=512)
    p.add_argument('--batch_size',      type=int, default=4)
    p.add_argument('--stage1_epochs',   type=int, default=25,
                   help='인코더 freeze 단계 epoch 수')
    p.add_argument('--stage2_epochs',   type=int, default=35,
                   help='전체 unfreeze 단계 epoch 수')
    p.add_argument('--save_dir',        default='checkpoints/run2',
                   help='체크포인트 저장 폴더')
    p.add_argument('--resume',          default=None,
                   help='재개할 체크포인트 경로')
    p.add_argument('--no_wandb',        action='store_true',
                   help='wandb 로깅 비활성화')
    p.add_argument('--wandb_project',   default='dual-view-unet')
    return p.parse_args()


def make_loaders(args):
    uavid_train = UAVidDataset(args.uavid_dir,      split='train', img_size=args.img_size)
    uavid_val   = UAVidDataset(args.uavid_dir,      split='val',   img_size=args.img_size)
    city_train  = CityscapesDataset(args.cityscapes_dir, split='train', img_size=args.img_size)
    city_val    = CityscapesDataset(args.cityscapes_dir, split='val',   img_size=args.img_size)

    print(f'UAVid   train={len(uavid_train):,}  val={len(uavid_val):,}')
    print(f'Cityscapes train={len(city_train):,}  val={len(city_val):,}')

    train_loaders = {
        'top':  DataLoader(uavid_train, batch_size=args.batch_size, shuffle=True,
                           num_workers=4, pin_memory=True),
        'road': DataLoader(city_train,  batch_size=args.batch_size, shuffle=True,
                           num_workers=4, pin_memory=True),
    }
    val_loaders = {
        'top':  DataLoader(uavid_val, batch_size=args.batch_size, shuffle=False,
                           num_workers=4, pin_memory=True),
        'road': DataLoader(city_val,  batch_size=args.batch_size, shuffle=False,
                           num_workers=4, pin_memory=True),
    }
    return train_loaders, val_loaders


def train_one_epoch(model, loaders, criteria, optimizer, device):
    model.train()
    total_loss = {'top': 0.0, 'road': 0.0}
    steps      = {'top': 0,   'road': 0}

    # UAVid(top)와 Cityscapes(road)를 같은 epoch 안에서 교대로 학습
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
    """Loss + mIoU + Vegetation IoU + Pixel Accuracy 계산."""
    model.eval()
    results = {}
    for view_type, loader in loaders.items():
        n_cls      = _NUM_CLASSES[view_type]
        ignore_idx = _IGNORE_INDEX[view_type]
        veg_cls    = _VEG_CLASSES[view_type]

        total_loss = 0.0
        hist = np.zeros((n_cls, n_cls), dtype=np.int64)

        for images, masks in loader:
            images = images.to(device)
            masks  = masks.to(device)
            logits = model(images, view_type=view_type)
            total_loss += criteria[view_type](logits, masks).item()

            pred = logits.argmax(dim=1).cpu().numpy()
            gt   = masks.cpu().numpy()
            hist += fast_hist(pred.ravel(), gt.ravel(), n_cls, ignore_idx)

        metrics = compute_metrics_from_hist(hist, veg_cls)
        results[view_type] = {'loss': total_loss / len(loader), **metrics}
    return results


def get_lrs(optimizer):
    """옵티마이저에서 파라미터 그룹별 lr 반환"""
    return [pg['lr'] for pg in optimizer.param_groups]


def save_checkpoint(model, epoch, val_loss, save_dir, tag=''):
    os.makedirs(save_dir, exist_ok=True)
    path = os.path.join(save_dir, f'ckpt_{tag}epoch{epoch:03d}.pth')
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'val_loss': val_loss,
    }, path)
    return path


def set_encoder_grad(model, requires_grad: bool):
    for p in model.encoder.parameters():
        p.requires_grad = requires_grad


def run_stage(
    stage_num, model, train_loaders, val_loaders,
    criteria, optimizer, scheduler,
    total_epochs, global_epoch_offset,
    args, device, wandb_run, best_val,
):
    """Stage 1 / Stage 2 공통 학습 루프"""
    tag = f's{stage_num}_'

    for epoch in range(1, total_epochs + 1):
        global_epoch = global_epoch_offset + epoch

        train_loss  = train_one_epoch(model, train_loaders, criteria, optimizer, device)
        val_results = validate(model, val_loaders, criteria, device)
        scheduler.step()

        val_loss  = {k: v['loss'] for k, v in val_results.items()}
        val_total = val_loss['top'] + val_loss['road']
        lrs = get_lrs(optimizer)

        print(
            f'[S{stage_num} {epoch:02d}/{total_epochs}] '
            f'train top={train_loss["top"]:.4f} road={train_loss["road"]:.4f} | '
            f'val top={val_loss["top"]:.4f} road={val_loss["road"]:.4f} | '
            f'mIoU top={val_results["top"]["miou"]:.4f} road={val_results["road"]["miou"]:.4f} | '
            f'VegIoU top={val_results["top"]["veg_iou"]:.4f} road={val_results["road"]["veg_iou"]:.4f}'
        )

        # ── wandb 로깅 ────────────────────────────────────────────────────
        if wandb_run:
            log = {
                'epoch':                  global_epoch,
                'stage':                  stage_num,
                'train/top_loss':         train_loss['top'],
                'train/road_loss':        train_loss['road'],
                'val/top_loss':           val_loss['top'],
                'val/road_loss':          val_loss['road'],
                'val/total_loss':         val_total,
                'val/top_miou':           val_results['top']['miou'],
                'val/road_miou':          val_results['road']['miou'],
                'val/top_veg_iou':        val_results['top']['veg_iou'],
                'val/road_veg_iou':       val_results['road']['veg_iou'],
                'val/top_pixel_acc':      val_results['top']['pixel_acc'],
                'val/road_pixel_acc':     val_results['road']['pixel_acc'],
            }
            # Stage 2는 파라미터 그룹이 3개 (encoder, top_dec, road_dec)
            if stage_num == 1:
                log['lr/decoder'] = lrs[0]
            else:
                log['lr/encoder']     = lrs[0]
                log['lr/top_decoder'] = lrs[1]
                log['lr/road_decoder']= lrs[2]
            wandb_run.log(log)

        # ── Best val loss 체크포인트 ──────────────────────────────────────
        if val_total < best_val['loss']:
            best_val['loss'] = val_total
            path = save_checkpoint(model, global_epoch, val_total,
                                   args.save_dir, tag='best_')
            best_val['path'] = path
            print(f'  → Best val loss {val_total:.4f}  saved: {path}')
            if wandb_run:
                wandb_run.summary['best_val_loss']   = val_total
                wandb_run.summary['best_epoch']       = global_epoch
                wandb_run.summary['best_top_miou']    = val_results['top']['miou']
                wandb_run.summary['best_road_miou']   = val_results['road']['miou']
                wandb_run.summary['best_top_veg_iou'] = val_results['top']['veg_iou']
                wandb_run.summary['best_road_veg_iou']= val_results['road']['veg_iou']

        # ── 매 5 epoch마다 정기 체크포인트 ───────────────────────────────
        if epoch % 5 == 0:
            path = save_checkpoint(model, global_epoch, val_total,
                                   args.save_dir, tag=tag)
            print(f'  → Checkpoint saved: {path}')

    return best_val


def train():
    args   = parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')

    # ── wandb 초기화 ──────────────────────────────────────────────────────
    wandb_run = None
    if not args.no_wandb:
        try:
            import wandb
            wandb_run = wandb.init(
                project=args.wandb_project,
                entity='jacobjin',
                config={
                    'img_size':      args.img_size,
                    'batch_size':    args.batch_size,
                    'stage1_epochs': args.stage1_epochs,
                    'stage2_epochs': args.stage2_epochs,
                    'road_classes':  ROAD_CLASSES,
                },
            )
            print(f'wandb run: {wandb_run.url}')
        except ImportError:
            print('wandb 미설치 — 로깅 없이 진행. (pip install wandb)')

    train_loaders, val_loaders = make_loaders(args)

    model = DualViewUNet(
        top_classes=8,
        road_classes=ROAD_CLASSES,
        pretrained=True,
    ).to(device)

    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=True)
        # save_checkpoint 형식(dict)과 state_dict 직접 저장 둘 다 지원
        state = ckpt.get('model_state_dict', ckpt)
        model.load_state_dict(state)
        print(f'Resumed from {args.resume}')

    # UAVid class weights: 희귀 클래스(vegetation, car, human) boosting
    top_weights = torch.tensor(UAVID_CLASS_WEIGHTS, dtype=torch.float32).to(device)

    # ignore_index=255: Cityscapes void 클래스 loss 제외
    criteria = {
        'top':  SegmentationLoss(num_classes=8, class_weights=top_weights).to(device),
        'road': SegmentationLoss(num_classes=ROAD_CLASSES, ignore_index=255).to(device),
    }

    best_val = {'loss': float('inf'), 'path': None}

    # ── Stage 1: 인코더 freeze, 디코더만 학습 ──────────────────────────────
    print(f'\n=== Stage 1: decoder-only ({args.stage1_epochs} epochs) ===')
    set_encoder_grad(model, False)
    optimizer = torch.optim.Adam([
        {'params': model.top_decoder.parameters(),  'lr': 1e-3},
        {'params': model.road_decoder.parameters(), 'lr': 1e-3},
    ])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.stage1_epochs
    )
    best_val = run_stage(
        stage_num=1,
        model=model, train_loaders=train_loaders, val_loaders=val_loaders,
        criteria=criteria, optimizer=optimizer, scheduler=scheduler,
        total_epochs=args.stage1_epochs, global_epoch_offset=0,
        args=args, device=device, wandb_run=wandb_run, best_val=best_val,
    )

    # ── Stage 2: 전체 unfreeze, 낮은 lr fine-tuning ────────────────────────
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
    best_val = run_stage(
        stage_num=2,
        model=model, train_loaders=train_loaders, val_loaders=val_loaders,
        criteria=criteria, optimizer=optimizer, scheduler=scheduler,
        total_epochs=args.stage2_epochs, global_epoch_offset=args.stage1_epochs,
        args=args, device=device, wandb_run=wandb_run, best_val=best_val,
    )

    # ── 최종 저장 ───────────────────────────────────────────────────────────
    final_path = os.path.join(args.save_dir, 'dual_unet_final.pth')
    os.makedirs(args.save_dir, exist_ok=True)
    torch.save(model.state_dict(), final_path)
    print(f'\nFinal model saved → {final_path}')
    print(f'Best   model saved → {best_val["path"]}  (val_loss={best_val["loss"]:.4f})')

    if wandb_run:
        wandb_run.finish()


if __name__ == '__main__':
    train()
