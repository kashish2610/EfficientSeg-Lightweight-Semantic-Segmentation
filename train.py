"""
train.py 
"""

import argparse
import math
import os

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset      import VOCDataset, get_train_transform, get_val_transform
from losses       import CurriculumLoss, compute_dsc
from model        import EfficientSeg
from flops_utils  import compute_gflops




class WarmupCosineScheduler:
    def __init__(self, optimizer, warmup_epochs, total_epochs,
                 min_lr=1e-6, base_lr=3e-4):
        self.optimizer     = optimizer
        self.warmup_epochs = warmup_epochs
        self.total_epochs  = total_epochs
        self.min_lr        = min_lr
        self.base_lr       = base_lr
        self.current_epoch = 0

    def step(self):
        self.current_epoch += 1
        if self.current_epoch <= self.warmup_epochs:
            lr = self.base_lr * (self.current_epoch / self.warmup_epochs)
        else:
            progress = (self.current_epoch - self.warmup_epochs) / \
                       (self.total_epochs  - self.warmup_epochs)
            lr = self.min_lr + 0.5 * (self.base_lr - self.min_lr) * \
                 (1 + math.cos(math.pi * progress))
        for pg in self.optimizer.param_groups:
            pg['lr'] = lr
        return lr


class EarlyStopping:
    def __init__(self, patience=12, min_delta=0.001, save_path='best_model.pth'):
        self.patience   = patience
        self.min_delta  = min_delta
        self.save_path  = save_path
        self.best_dsc   = 0.0
        self.counter    = 0
        self.early_stop = False

    def __call__(self, val_dsc, model):
        if val_dsc > self.best_dsc + self.min_delta:
            self.best_dsc = val_dsc
            self.counter  = 0
            torch.save(model.state_dict(), self.save_path)
            print(f"  New best DSC: {val_dsc:.4f} — model saved to {self.save_path}")
        else:
            self.counter += 1
            print(f"  No improvement ({self.counter}/{self.patience})")
            if self.counter >= self.patience:
                self.early_stop = True

    def load_best(self, model):
        model.load_state_dict(torch.load(self.save_path, map_location='cpu'))
        print(f"Loaded best model (DSC: {self.best_dsc:.4f})")
        return model



def predict_tta(model, image, device):
    model.eval()
    with torch.no_grad():
        pred       = torch.softmax(model(image.to(device)), dim=1)
        pred_hflip = torch.softmax(
            model(torch.flip(image, dims=[3]).to(device)), dim=1)
        pred_hflip = torch.flip(pred_hflip, dims=[3])
        pred_vflip = torch.softmax(
            model(torch.flip(image, dims=[2]).to(device)), dim=1)
        pred_vflip = torch.flip(pred_vflip, dims=[2])
    return (pred + pred_hflip + pred_vflip) / 3.0


def train_one_epoch(model, loader, optimizer, device, scaler, criterion):
    model.train()
    total_loss = 0
    for images, masks in loader:
        images, masks = images.to(device), masks.to(device)
        optimizer.zero_grad()
        with torch.amp.autocast('cuda'):
            preds = model(images)
            loss  = criterion(preds, masks)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()
        total_loss += loss.item()
    return total_loss / len(loader)


import torch
import torch.nn as nn

def evaluate(model, loader, device):
    model.eval()
    total_loss, total_dsc = 0, 0

    with torch.no_grad():
        for images, masks in loader:

            images = images.to(device)
            masks  = masks.to(device)

            # TTA prediction -> probabilities (B,21,H,W)
            preds = predict_tta(model, images, device)

            # loss for training metric
            loss = nn.CrossEntropyLoss(ignore_index=255)(
                torch.log(preds + 1e-8), masks
            )
            total_loss += loss.item()

            # -----------------------------
            # Convert 21-class -> class index
            # -----------------------------
            pred_classes = torch.argmax(preds, dim=1)   # (B,H,W)

            # -----------------------------
            # Convert to binary masks
            # background = 0
            # object = 1 (all other classes)
            # -----------------------------
            pred_binary = (pred_classes > 0).float()
            gt_binary   = (masks > 0).float()

            # -----------------------------
            # Dice Score
            # -----------------------------
            intersection = (pred_binary * gt_binary).sum(dim=(1,2))
            union = pred_binary.sum(dim=(1,2)) + gt_binary.sum(dim=(1,2))

            dice = (2 * intersection + 1e-6) / (union + 1e-6)
            total_dsc += dice.mean().item()

    return total_loss / len(loader), total_dsc / len(loader)


def generate_pseudo_labels(model, val_loader, device, threshold=0.85):
    model.eval()
    pseudo_data = []
    rejected    = 0
    with torch.no_grad():
        for images, _ in val_loader:
            images         = images.to(device)
            probs          = torch.softmax(model(images), dim=1)
            confidence, pseudo_mask = probs.max(dim=1)
            img_confidence = confidence.mean(dim=(1, 2))
            for i in range(images.shape[0]):
                if img_confidence[i] >= threshold:
                    pseudo_data.append({
                        'image': images[i].cpu(),
                        'mask':  pseudo_mask[i].cpu()
                    })
                else:
                    rejected += 1
    print(f"Pseudo labels accepted   : {len(pseudo_data)}")
    print(f"Rejected (low confidence): {rejected}")
    return pseudo_data


def train_with_pseudo(model, real_loader, pseudo_data,
                      optimizer, device, scaler, criterion):
    model.train()
    total_loss = 0
    for images, masks in real_loader:
        images, masks = images.to(device), masks.to(device)
        if pseudo_data and torch.rand(1).item() > 0.5:
            idx     = torch.randint(len(pseudo_data), (images.shape[0],))
            p_imgs  = torch.stack(
                [pseudo_data[i]['image'] for i in idx]).to(device)
            p_masks = torch.stack(
                [pseudo_data[i]['mask']  for i in idx]).to(device)
            images  = torch.cat([images, p_imgs],  dim=0)
            masks   = torch.cat([masks,  p_masks], dim=0)
        optimizer.zero_grad()
        with torch.amp.autocast('cuda'):
            preds = model(images)
            loss  = criterion(preds, masks)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()
        total_loss += loss.item()
    return total_loss / len(real_loader)




def parse_args():
    p = argparse.ArgumentParser(description="Train EfficientSeg on VOC 2012")
    p.add_argument('--data_root',   default='VOC2012_train_val/VOC2012_train_val',
                   help='Root of VOC dataset (contains JPEGImages/, SegmentationClass/, ImageSets/)')
    p.add_argument('--epochs',      type=int,   default=5)
    p.add_argument('--batch_size',  type=int,   default=16)
    p.add_argument('--lr',          type=float, default=3e-4)
    p.add_argument('--save_path',   default='best_model.pth')
    p.add_argument('--num_workers', type=int,   default=0)
    p.add_argument('--pseudo_start',type=int,   default=20,
                   help='Epoch at which pseudo-label training begins')
    return p.parse_args()


def main():
    args   = parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    img_dir    = os.path.join(args.data_root, 'JPEGImages')
    mask_dir   = os.path.join(args.data_root, 'SegmentationClass')
    split_dir  = os.path.join(args.data_root, 'ImageSets', 'Segmentation')
    train_file = os.path.join(split_dir, 'train.txt')
    val_file   = os.path.join(split_dir, 'val.txt')

    train_ds = VOCDataset(img_dir, mask_dir, train_file, get_train_transform())
    val_ds   = VOCDataset(img_dir, mask_dir, val_file,   get_val_transform())

    train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                              shuffle=True,  num_workers=args.num_workers)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size,
                              shuffle=False, num_workers=args.num_workers)

    model = EfficientSeg(num_classes=21).to(device)

    
    gflops = compute_gflops(model, input_res=(3, 300, 300))
    print(f"Model GFLOPs: {gflops:.4f}")

    BASE_LR   = args.lr
    optimizer = torch.optim.AdamW([
        {'params': model.stage1.parameters(),      'lr': BASE_LR * 0.1},
        {'params': model.stage2.parameters(),      'lr': BASE_LR * 0.1},
        {'params': model.stage3.parameters(),      'lr': BASE_LR * 0.1},
        {'params': model.bottleneck.parameters(),  'lr': BASE_LR},
        {'params': model.classifier.parameters(),  'lr': BASE_LR},
    ], weight_decay=1e-4)

    scheduler   = WarmupCosineScheduler(optimizer, warmup_epochs=5,
                                        total_epochs=args.epochs, base_lr=BASE_LR)
    early_stop  = EarlyStopping(patience=12, min_delta=0.001,
                                save_path=args.save_path)
    scaler      = torch.amp.GradScaler('cuda')
    criterion   = CurriculumLoss()
    pseudo_data = []

    for epoch in range(args.epochs):
        criterion.set_epoch(epoch)

        if epoch == args.pseudo_start:
            print("\nGenerating pseudo labels from val set...")
            pseudo_data = generate_pseudo_labels(model, val_loader, device, threshold=0.85)
            print(f"Resuming with {len(pseudo_data)} pseudo samples\n")

        if epoch < args.pseudo_start or len(pseudo_data) == 0:
            train_loss = train_one_epoch(
                model, train_loader, optimizer, device, scaler, criterion)
        else:
            train_loss = train_with_pseudo(
                model, train_loader, pseudo_data,
                optimizer, device, scaler, criterion)

        val_loss, val_dsc = evaluate(model, val_loader, device)
        current_lr        = scheduler.step()

        print(f"Epoch {epoch+1:3d}/{args.epochs} | "
              f"LR: {current_lr:.2e} | "
              f"Train: {train_loss:.4f} | "
              f"Val: {val_loss:.4f} | "
              f"DSC: {val_dsc:.4f}")

        early_stop(val_dsc, model)
        if early_stop.early_stop:
            print(f"\nEarly stopping at epoch {epoch+1}")
            break

    model = early_stop.load_best(model)
    print(f"\nFinal best Val DSC: {early_stop.best_dsc:.4f}")
    print(f"Model GFLOPs      : {gflops:.4f}")
    ratio = early_stop.best_dsc / gflops if gflops > 0 else float('inf')
    print(f"DSC / GFLOPs ratio: {ratio:.4f}")


if __name__ == '__main__':
    main()
