"""
losses.py 
"""

import torch
import torch.nn as nn


class FocalTverskyLoss(nn.Module):
    def __init__(self, alpha=0.7, beta=0.3, gamma=0.75,
                 num_classes=21, ignore_index=255):
        super().__init__()
        self.alpha        = alpha
        self.beta         = beta
        self.gamma        = gamma
        self.num_classes  = num_classes
        self.ignore_index = ignore_index

    def forward(self, logits, targets):
        valid              = targets != self.ignore_index
        targets_clean      = targets.clone()
        targets_clean[~valid] = 0
        probs              = torch.softmax(logits, dim=1)
        tversky_sum, count = 0.0, 0
        for c in range(self.num_classes):
            p  = probs[:, c][valid]
            t  = (targets_clean[valid] == c).float()
            if t.sum() == 0:
                continue
            tp = (p * t).sum()
            fp = (p * (1 - t)).sum()
            fn = ((1 - p) * t).sum()
            tv = (tp + 1) / (tp + self.alpha * fn + self.beta * fp + 1)
            tversky_sum += (1 - tv) ** self.gamma
            count       += 1
        return tversky_sum / max(count, 1)


class DiceLoss(nn.Module):
    def __init__(self, num_classes=21, ignore_index=255, smooth=1.0):
        super().__init__()
        self.num_classes  = num_classes
        self.ignore_index = ignore_index
        self.smooth       = smooth

    def forward(self, logits, targets):
        valid              = targets != self.ignore_index
        targets_clean      = targets.clone()
        targets_clean[~valid] = 0
        probs              = torch.softmax(logits, dim=1)
        dice, count        = 0.0, 0
        for c in range(self.num_classes):
            p = probs[:, c][valid]
            t = (targets_clean[valid] == c).float()
            if t.sum() == 0:
                continue
            intersection = (p * t).sum()
            dice  += (2 * intersection + self.smooth) / \
                     (p.sum() + t.sum() + self.smooth)
            count += 1
        return 1 - dice / max(count, 1)


class CurriculumLoss(nn.Module):
    
    def __init__(self):
        super().__init__()
        self.tversky = FocalTverskyLoss()
        self.dice    = DiceLoss()
        self.epoch   = 0

    def set_epoch(self, epoch):
        self.epoch = epoch

    def forward(self, logits, targets):
        ce      = nn.CrossEntropyLoss(
                      ignore_index=255, label_smoothing=0.1
                  )(logits, targets)
        tversky = self.tversky(logits, targets)
        dice    = self.dice(logits, targets)
        tw      = min(0.5, 0.2 + self.epoch * 0.02)
        return (1.0 - tw) * ce + (tw * 0.5) * tversky + (tw * 0.5) * dice


def compute_dsc(preds, masks, num_classes=21):
    
    pred_labels = torch.argmax(preds, dim=1)
    valid_mask  = (masks != 255)
    dscs        = []
    for c in range(num_classes):
        p = (pred_labels == c) & valid_mask
        t = (masks == c)       & valid_mask
        if t.sum() == 0:
            continue
        intersection = (p & t).sum().float()
        dsc          = (2 * intersection) / (p.sum() + t.sum() + 1e-8)
        dscs.append(dsc.item())
    return sum(dscs) / len(dscs) if dscs else 0.0
