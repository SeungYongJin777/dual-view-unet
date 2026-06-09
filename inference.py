"""
Dual-View U-Net 인퍼런스 & 시각화 스크립트.

사용 예시:
    # 단일 이미지 인퍼런스 + 시각화
    python inference.py --weights dual_unet_trained.pth \\
                        --image campus_top.jpg --view top

    # 폴더 전체 GVI 배치 계산
    python inference.py --weights dual_unet_trained.pth \\
                        --image_dir ./campus_road/ --view road --batch_gvi
"""

import argparse
import os
import cv2
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

from model import DualViewUNet
from data.uavid_dataset       import UAVID_VEGETATION_CLASSES
from data.cityscapes_dataset  import CITYSCAPES_VEGETATION_CLASSES


# view_type별 vegetation 클래스 인덱스 (GVI 계산용)
VEGETATION_CLASSES = {
    'top':  UAVID_VEGETATION_CLASSES,       # [3, 4] tree + vegetation
    'road': CITYSCAPES_VEGETATION_CLASSES,  # [8, 9] vegetation + terrain
}


def preprocess(image_path: str, img_size: int = 512):
    """이미지 로드 → 정규화 → 텐서 반환 (원본 RGB도 함께 반환)"""
    img = cv2.imread(image_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img, (img_size, img_size))

    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std  = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    inp  = (img_resized / 255.0 - mean) / std
    tensor = torch.from_numpy(inp).permute(2, 0, 1).float().unsqueeze(0)

    return tensor, img_resized


@torch.no_grad()
def run_inference(model, tensor: torch.Tensor, view_type: str, device):
    model.eval()
    tensor = tensor.to(device)
    logits = model(tensor, view_type=view_type)
    pred   = torch.argmax(logits, dim=1).squeeze().cpu().numpy()
    return pred


def visualize(img_rgb: np.ndarray, pred: np.ndarray, view_type: str, save_path: str):
    """원본 / 세그멘테이션 / 오버레이 3-panel 저장"""
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    axes[0].imshow(img_rgb)
    axes[0].set_title('Original')
    axes[0].axis('off')

    axes[1].imshow(pred, cmap='tab20')
    axes[1].set_title(f'Segmentation ({view_type})')
    axes[1].axis('off')

    color_mask = plt.cm.tab20(pred / max(pred.max(), 1))[:, :, :3]
    overlay    = cv2.addWeighted(
        img_rgb, 0.6,
        (color_mask * 255).astype(np.uint8), 0.4,
        0,
    )
    axes[2].imshow(overlay)
    axes[2].set_title('Overlay')
    axes[2].axis('off')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f'Saved → {save_path}')


def calculate_vegetation_coverage(pred: np.ndarray, vegetation_classes: list) -> float:
    """Segmentation 결과에서 vegetation coverage (0~1) 계산"""
    veg_pixels = sum((pred == c).sum() for c in vegetation_classes)
    return float(veg_pixels) / pred.size


def calculate_gvi(pred: np.ndarray, vegetation_classes: list) -> float:
    """
    GVI (Green View Index): 식물 픽셀 수 / 전체 픽셀 수
    싱가포르국립대 논문 방식과 동일.
    """
    return calculate_vegetation_coverage(pred, vegetation_classes)


def batch_inference_coverage(
    model,
    image_paths: list,
    view_type: str,
    vegetation_classes: list,
    device,
    img_size: int = 512,
) -> tuple:
    """
    여러 이미지에 대해 vegetation coverage 일괄 계산.
    한동대 구역별 GVI 분석에 사용.

    Returns:
        coverages: 이미지별 coverage 리스트
        mean_cov:  구역 평균 coverage
    """
    coverages = []
    for path in image_paths:
        tensor, _ = preprocess(path, img_size)
        pred = run_inference(model, tensor, view_type, device)
        coverages.append(calculate_gvi(pred, vegetation_classes))
    return coverages, float(np.mean(coverages))


def inference_and_visualize(
    model,
    image_path: str,
    view_type: str = 'top',
    device='cpu',
    img_size: int = 512,
    save_path: str = None,
):
    tensor, img_rgb = preprocess(image_path, img_size)
    pred = run_inference(model, tensor, view_type, device)

    if save_path is None:
        base = os.path.splitext(os.path.basename(image_path))[0]
        save_path = f'result_{view_type}_{base}.png'

    visualize(img_rgb, pred, view_type, save_path)

    veg_classes = VEGETATION_CLASSES[view_type]
    gvi = calculate_gvi(pred, veg_classes)
    print(f'GVI ({view_type}): {gvi:.4f}  ({gvi*100:.1f}%)')
    return pred, gvi


def load_model(weights_path: str, road_classes: int = 19, device='cpu') -> DualViewUNet:
    model = DualViewUNet(top_classes=8, road_classes=road_classes, pretrained=False)
    model.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True))
    model.to(device)
    model.eval()
    return model


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--weights',    required=True)
    p.add_argument('--image',      default=None, help='단일 이미지 경로')
    p.add_argument('--image_dir',  default=None, help='배치 처리할 이미지 폴더')
    p.add_argument('--view',       choices=['top', 'road'], default='top')
    p.add_argument('--road_5class', action='store_true',
                   help='road_classes=5 모델 가중치를 사용할 때')
    p.add_argument('--img_size',   type=int, default=512)
    p.add_argument('--batch_gvi',  action='store_true',
                   help='image_dir 전체 이미지에 대해 GVI 배치 계산')
    p.add_argument('--save_dir',   default='.',
                   help='결과 이미지 저장 폴더 (기본: 현재 디렉토리)')
    return p.parse_args()


if __name__ == '__main__':
    args   = parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    road_classes = 19
    model = load_model(args.weights, road_classes=road_classes, device=device)

    veg_classes = VEGETATION_CLASSES[args.view]

    if args.batch_gvi and args.image_dir:
        paths = sorted(
            os.path.join(args.image_dir, f)
            for f in os.listdir(args.image_dir)
            if f.lower().endswith(('.jpg', '.png'))
        )
        coverages, mean_cov = batch_inference_coverage(
            model, paths, args.view, veg_classes, device, args.img_size
        )
        for path, cov in zip(paths, coverages):
            print(f'{os.path.basename(path)}: {cov*100:.1f}%')
        print(f'\n구역 평균 GVI: {mean_cov*100:.1f}%')

    elif args.image:
        os.makedirs(args.save_dir, exist_ok=True)
        base = os.path.splitext(os.path.basename(args.image))[0]
        save_path = os.path.join(args.save_dir, f'result_{args.view}_{base}.png')
        inference_and_visualize(
            model, args.image,
            view_type=args.view,
            device=device,
            img_size=args.img_size,
            save_path=save_path,
        )

    else:
        print('--image 또는 --image_dir 을 지정해주세요.')
