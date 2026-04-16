"""
validate.py 
"""

import argparse
import os

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset      import VOCDataset, get_val_transform
from losses       import compute_dsc
from model        import EfficientSeg
from flops_utils  import compute_gflops


def predict_tta(model, image, device):
    with torch.no_grad():
        pred       = torch.softmax(model(image.to(device)), dim=1)
        pred_hflip = torch.softmax(
            model(torch.flip(image, dims=[3]).to(device)), dim=1)
        pred_hflip = torch.flip(pred_hflip, dims=[3])
        pred_vflip = torch.softmax(
            model(torch.flip(image, dims=[2]).to(device)), dim=1)
        pred_vflip = torch.flip(pred_vflip, dims=[2])
    return (pred + pred_hflip + pred_vflip) / 3.0


def evaluate(model, loader, device, use_tta=True):
    model.eval()
    total_loss, total_dsc = 0.0, 0.0
    with torch.no_grad():
        for images, masks in loader:
            masks = masks.to(device)
            if use_tta:
                preds = predict_tta(model, images, device)
                loss  = nn.CrossEntropyLoss(ignore_index=255)(
                            torch.log(preds + 1e-8), masks)
            else:
                logits = model(images.to(device))
                loss   = nn.CrossEntropyLoss(ignore_index=255)(logits, masks)
                preds  = torch.softmax(logits, dim=1)
            total_loss += loss.item()
            total_dsc  += compute_dsc(preds, masks)
    n = len(loader)
    return total_loss / n, total_dsc / n


def parse_args():
    p = argparse.ArgumentParser(description="Validate EfficientSeg")
    p.add_argument('--data_root',   required=True,
                   help='Root of VOC dataset')
    p.add_argument('--checkpoint',  default='best_model.pth')
    p.add_argument('--batch_size',  type=int, default=16)
    p.add_argument('--num_workers', type=int, default=0)
    p.add_argument('--tta',         action='store_true',
                   help='Use test-time augmentation (flip ensemble)')
    p.add_argument('--split',       default='val',
                   choices=['train', 'val', 'trainval'],
                   help='Which split to evaluate on')
    return p.parse_args()


def main():
    args   = parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device    : {device}")
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Split     : {args.split}")
    print(f"TTA       : {args.tta}")

    img_dir   = os.path.join(args.data_root, 'JPEGImages')
    mask_dir  = os.path.join(args.data_root, 'SegmentationClass')
    split_dir = os.path.join(args.data_root, 'ImageSets', 'Segmentation')
    split_file = os.path.join(split_dir, f'{args.split}.txt')

    dataset = VOCDataset(img_dir, mask_dir, split_file, get_val_transform())
    loader  = DataLoader(dataset, batch_size=args.batch_size,
                         shuffle=False, num_workers=args.num_workers)

    model = EfficientSeg(num_classes=21)
    model.load_state_dict(torch.load(args.checkpoint, map_location='cpu'))
    model = model.to(device)

    
    gflops = compute_gflops(model, input_res=(3, 300, 300))
    print(f"GFLOPs    : {gflops:.4f}")

    val_loss, val_dsc = evaluate(model, loader, device, use_tta=args.tta)
    ratio = val_dsc / gflops if gflops > 0 else float('inf')
    print(f"\n{'='*40}")
    print(f"  Val Loss       : {val_loss:.4f}")
    print(f"  Val DSC        : {val_dsc:.4f}")
    print(f"  GFLOPs         : {gflops:.4f}")
    print(f"  DSC/GFLOPs     : {ratio:.4f}")
    print(f"{'='*40}")


if __name__ == '__main__':
    main()
