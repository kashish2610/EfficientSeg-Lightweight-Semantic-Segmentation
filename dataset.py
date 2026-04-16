"""
dataset.py
"""

import os
import cv2
import numpy as np
import albumentations as A
from albumentations.pytorch import ToTensorV2
from PIL import Image
from torch.utils.data import Dataset



# Transforms

def get_train_transform():
    return A.Compose([
        A.Resize(320, 320),
        A.RandomCrop(300, 300),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.2),
        A.ShiftScaleRotate(
            shift_limit=0.1, scale_limit=0.2,
            rotate_limit=20, border_mode=cv2.BORDER_CONSTANT, p=0.5
        ),
        A.ElasticTransform(
            alpha=120, sigma=6,
            border_mode=cv2.BORDER_CONSTANT, p=0.2
        ),
        A.RandomBrightnessContrast(p=0.5),
        A.HueSaturationValue(
            hue_shift_limit=15, sat_shift_limit=25,
            val_shift_limit=15, p=0.4
        ),
        A.CLAHE(clip_limit=3.0, p=0.3),
        A.RandomShadow(p=0.2),
        A.GaussianBlur(p=0.3),
        A.MotionBlur(blur_limit=5, p=0.2),
        A.GaussNoise(p=0.3),
        A.CoarseDropout(
            max_holes=6, max_height=24,
            max_width=24, fill_value=0, p=0.3
        ),
        A.Normalize(
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225)
        ),
        ToTensorV2()
    ])


def get_val_transform():
    return A.Compose([
        A.Resize(300, 300),
        A.Normalize(
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225)
        ),
        ToTensorV2()
    ])



# Dataset


class VOCDataset(Dataset):
  

    def __init__(self, image_dir, mask_dir, split_file, transform=None):
        self.image_dir = image_dir
        self.mask_dir  = mask_dir
        self.transform = transform

        with open(split_file) as f:
            self.ids = [x.strip() for x in f.readlines() if x.strip()]

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        img_id = self.ids[idx]

        img_path  = os.path.join(self.image_dir, img_id + ".jpg")
        mask_path = os.path.join(self.mask_dir,  img_id + ".png")

        image = cv2.imread(img_path)
        if image is None:
            raise ValueError(f"Image not found: {img_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        mask = np.array(Image.open(mask_path))
        if mask is None:
            raise ValueError(f"Mask not found: {mask_path}")

        if self.transform:
            aug   = self.transform(image=image, mask=mask)
            image = aug["image"]
            mask  = aug["mask"].long()

        return image, mask
