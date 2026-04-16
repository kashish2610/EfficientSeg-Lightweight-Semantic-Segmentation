"""
inference.py
"""

import argparse
import os

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from PIL import Image

from model import EfficientSeg
from flops_utils import compute_gflops

#  ImageNet normalisation
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD  = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

SUPPORTED_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp'}



def load_image(path: str, size: int) -> torch.Tensor:
    
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (size, size), interpolation=cv2.INTER_LINEAR)
    tensor = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0  
    tensor = (tensor - MEAN) / STD
    return tensor.unsqueeze(0)  

def predict(model, tensor: torch.Tensor, device: torch.device,
            use_tta: bool) -> torch.Tensor:
    
    model.eval()
    with torch.no_grad():
        t      = tensor.to(device)
        probs  = torch.softmax(model(t), dim=1)

        if use_tta:
            # Horizontal flip
            ph = torch.softmax(model(torch.flip(t, dims=[3])), dim=1)
            ph = torch.flip(ph, dims=[3])
            # Vertical flip
            pv = torch.softmax(model(torch.flip(t, dims=[2])), dim=1)
            pv = torch.flip(pv, dims=[2])
            probs = (probs + ph + pv) / 3.0

    return probs  


def to_binary_mask(probs: torch.Tensor) -> np.ndarray:
    
    pred_class = probs.argmax(dim=1).squeeze(0).cpu().numpy()  # (H, W)
    binary     = (pred_class > 0).astype(np.uint8) * 255
    return binary


def parse_args():
    p = argparse.ArgumentParser(
        description="EfficientSeg inference — produce binary segmentation masks")
    p.add_argument('--in_dir',     required=True,
                   help='Directory of input test images')
    p.add_argument('--out_dir',    required=True,
                   help='Directory to write binary output masks')
    p.add_argument('--checkpoint', default='best_model.pth',
                   help='Path to trained model weights (.pth)')
    p.add_argument('--input_size', type=int, default=300,
                   help='Spatial size fed to the model (default: 300)')
    p.add_argument('--tta',        action='store_true',
                   help='Enable test-time augmentation (horizontal + vertical flip ensemble)')
    return p.parse_args()


def main():
    args   = parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device     : {device}")
    print(f"Checkpoint : {args.checkpoint}")
    print(f"Input dir  : {args.in_dir}")
    print(f"Output dir : {args.out_dir}")
    print(f"Input size : {args.input_size}×{args.input_size}")
    print(f"TTA        : {args.tta}")

    
    model = EfficientSeg(num_classes=21)
    state = torch.load(args.checkpoint, map_location='cpu')
    model.load_state_dict(state)
    model = model.to(device)
    model.eval()
    gflops = compute_gflops(model, input_res=(3, args.input_size, args.input_size))
    print(f"Model loaded.  GFLOPs: {gflops:.4f}\n")

    
    os.makedirs(args.out_dir, exist_ok=True)

    
    all_files = sorted(os.listdir(args.in_dir))
    img_files = [f for f in all_files
                 if os.path.splitext(f)[1].lower() in SUPPORTED_EXTS]

    if not img_files:
        print("No supported image files found in input directory.")
        return

    print(f"Found {len(img_files)} image(s) to process.\n")

    for idx, fname in enumerate(img_files, 1):
        in_path  = os.path.join(args.in_dir, fname)
        
        out_path = os.path.join(args.out_dir, fname)
        
        out_path_png = os.path.splitext(out_path)[0] + '.png'

        try:
            
            tensor = load_image(in_path, args.input_size)

            
            probs  = predict(model, tensor, device, use_tta=args.tta)

           
            orig   = cv2.imread(in_path)
            oh, ow = orig.shape[:2]
            probs_resized = F.interpolate(
                probs, size=(oh, ow),
                mode='bilinear', align_corners=False)

           
            binary = to_binary_mask(probs_resized)  

            
            save_name = os.path.splitext(fname)[0] + '.png'
            save_path = os.path.join(args.out_dir, save_name)
            cv2.imwrite(save_path, binary)

            print(f"[{idx:4d}/{len(img_files)}] {fname:40s} {save_name}")

        except Exception as e:
            print(f"[{idx:4d}/{len(img_files)}] ERROR processing {fname}: {e}")

    print(f"\nDone. Binary masks written to: {args.out_dir}")


if __name__ == '__main__':
    main()
