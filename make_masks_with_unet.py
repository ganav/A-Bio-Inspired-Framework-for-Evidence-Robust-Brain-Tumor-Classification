from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

EXTENSIONS = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'}
CLASSES = ('glioma', 'meningioma', 'pituitary', 'notumor')


def list_images(directory: Path):
    return sorted(p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONS)


def refine_binary_mask(binary: np.ndarray, open_kernel: int, close_kernel: int) -> np.ndarray:
    support = (binary > 0).astype(np.uint8) * 255
    if open_kernel > 1:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_kernel, open_kernel))
        support = cv2.morphologyEx(support, cv2.MORPH_OPEN, k)
    if close_kernel > 1:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_kernel, close_kernel))
        support = cv2.morphologyEx(support, cv2.MORPH_CLOSE, k)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(support, connectivity=8)
    if n <= 1:
        return np.zeros_like(support)
    label = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    main = (labels == label).astype(np.uint8) * 255
    contours, _ = cv2.findContours(main, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    filled = np.zeros_like(main)
    cv2.drawContours(filled, contours, -1, 255, cv2.FILLED)
    return filled


def cleaned_to_mask(image: np.ndarray, threshold: int, open_kernel: int, close_kernel: int):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    return refine_binary_mask(gray > threshold, open_kernel, close_kernel)


def load_unet(device: str):
    import torch
    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but torch.cuda.is_available() is False')
    model = torch.hub.load(
        'mateuszbuda/brain-segmentation-pytorch', 'unet',
        in_channels=3, out_channels=1, init_features=32,
        pretrained=True, trust_repo=True,
    )
    return model.to(device).eval()


def infer_unet_probability(model, image: np.ndarray, device: str, size: int,
                           output_activation: str):
    import torch
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    height, width = gray.shape[:2]
    interpolation = cv2.INTER_AREA if size < min(height, width) else cv2.INTER_LINEAR
    resized = cv2.resize(gray, (size, size), interpolation=interpolation)
    x = resized.astype(np.float32) / 255.0
    x = np.stack([x, x, x], axis=0)  # NOT equivalent to adjacent FLAIR slices
    tensor = torch.from_numpy(x).unsqueeze(0).to(device)
    with torch.inference_mode():
        output = model(tensor)
        if isinstance(output, (tuple, list)):
            output = output[0]
        if output.ndim != 4 or output.shape[0] != 1 or output.shape[1] != 1:
            raise RuntimeError(f'Expected [1,1,H,W] U-Net output; got {tuple(output.shape)}')
        if output_activation == 'logits':
            output = torch.sigmoid(output)
        elif output_activation == 'probabilities':
            if not torch.isfinite(output).all() or output.min() < 0 or output.max() > 1:
                raise RuntimeError('Expected probability output in [0,1]; verify model and --output-activation')
        else:
            raise ValueError('Invalid output activation')
        probability = output[0, 0].detach().cpu().numpy()
    if not np.isfinite(probability).all():
        raise RuntimeError('Non-finite U-Net output')
    return np.clip(cv2.resize(probability, (width, height), interpolation=cv2.INTER_LINEAR), 0, 1)


def mask_quality_flags(mask: np.ndarray, min_fraction: float, max_fraction: float):
    h, w = mask.shape
    fraction = float(np.count_nonzero(mask)) / (h * w)
    flags = []
    if fraction == 0:
        flags.append('empty')
    elif fraction < min_fraction:
        flags.append('small_region')
    if fraction > max_fraction:
        flags.append('large_region')
    if np.any(mask[0, :]) or np.any(mask[-1, :]) or np.any(mask[:, 0]) or np.any(mask[:, -1]):
        flags.append('touches_border')
    return fraction, flags


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument('--data-root', type=Path, help='Original MRI root; runs pretrained U-Net')
    source.add_argument('--cleaned-root', type=Path, help='Previously cleaned MRI root; legacy mode without U-Net')
    p.add_argument('--mask-root', type=Path, required=True)
    p.add_argument('--threshold', type=int, default=10, help='Cleaned-image threshold in [0,255]')
    p.add_argument('--probability-threshold', type=float, default=0.5)
    p.add_argument('--output-activation', choices=('probabilities', 'logits'), default='probabilities',
                   help='Published model is expected to return probabilities; use logits only if verified')
    p.add_argument('--open-kernel', type=int, default=3)
    p.add_argument('--close-kernel', type=int, default=5)
    p.add_argument('--unet-size', type=int, default=256)
    p.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    p.add_argument('--probability-root', type=Path, help='Optional U-Net probability map output')
    p.add_argument('--qa-csv', type=Path, help='QA report; defaults to MASK_ROOT/mask_quality_report.csv')
    p.add_argument('--min-area-fraction', type=float, default=0.05)
    p.add_argument('--max-area-fraction', type=float, default=0.90)
    args = p.parse_args()
    if not 0 <= args.threshold <= 255:
        p.error('--threshold must be in [0,255]')
    if not 0 < args.probability_threshold < 1:
        p.error('--probability-threshold must be in (0,1)')
    if any(k < 1 or k % 2 == 0 for k in (args.open_kernel, args.close_kernel)):
        p.error('Morphology kernel sizes must be positive odd integers')
    if args.unet_size < 32 or args.unet_size % 16:
        p.error('--unet-size must be >=32 and divisible by 16')
    if not 0 <= args.min_area_fraction < args.max_area_fraction <= 1:
        p.error('Require 0 <= min-area-fraction < max-area-fraction <= 1')
    root = args.data_root if args.data_root is not None else args.cleaned_root
    if not root.is_dir():
        p.error(f'Input root does not exist: {root}')
    if root.resolve() == args.mask_root.resolve():
        p.error('Input root and mask root must be different directories')
    model = load_unet(args.device) if args.data_root is not None else None
    if model is not None:
        print('WARNING: Published U-Net segments FLAIR lesions, not whole-brain anatomy.')
        print('WARNING: Repeating a single 2-D MRI into three channels changes model input semantics.')
    report_path = args.qa_csv or args.mask_root / 'mask_quality_report.csv'
    report_path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    count = 0
    flagged = 0
    for split in ('Training', 'Testing'):
        for cls in CLASSES:
            src_dir = root / split / cls
            if not src_dir.is_dir():
                raise FileNotFoundError(src_dir)
            dst_dir = args.mask_root / split / cls
            dst_dir.mkdir(parents=True, exist_ok=True)
            for src in list_images(src_dir):
                img = cv2.imread(str(src), cv2.IMREAD_GRAYSCALE)
                if img is None:
                    raise RuntimeError(f'Could not read: {src}')
                if model is None:
                    mask = cleaned_to_mask(img, args.threshold, args.open_kernel, args.close_kernel)
                else:
                    probability = infer_unet_probability(model, img, args.device, args.unet_size,
                                                         args.output_activation)
                    mask = refine_binary_mask(probability >= args.probability_threshold,
                                              args.open_kernel, args.close_kernel)
                    if args.probability_root is not None:
                        raw_dir = args.probability_root / split / cls
                        raw_dir.mkdir(parents=True, exist_ok=True)
                        if not cv2.imwrite(str(raw_dir / f'{src.stem}.png'),
                                           np.rint(probability * 255).astype(np.uint8)):
                            raise IOError(f'Could not save probability map: {src}')
                dst = dst_dir / f'{src.stem}.png'
                if not cv2.imwrite(str(dst), mask):
                    raise IOError(f'Could not save mask: {dst}')
                fraction, flags = mask_quality_flags(mask, args.min_area_fraction, args.max_area_fraction)
                rows.append({'split': split, 'class': cls, 'image': src.name,
                             'mask': str(dst.relative_to(args.mask_root)),
                             'mask_area_fraction': f'{fraction:.6f}',
                             'review_flags': ';'.join(flags),
                             'review_required': 'yes' if flags else 'no'})
                count += 1
                flagged += bool(flags)
    with report_path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['split', 'class', 'image', 'mask',
                                               'mask_area_fraction', 'review_flags', 'review_required'])
        writer.writeheader()
        writer.writerows(rows)
    print(f'Created {count} candidate masks under {args.mask_root}')
    print(f'QA flags: {flagged}/{count}; report: {report_path}')
    print('All candidate masks require human review; unflagged does NOT mean anatomically correct.')


if __name__ == '__main__':
    main()
