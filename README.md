# EfficientSeg — Mini-Competition Submission

## Model

**EfficientSeg (LiteHybridSeg variant)** is an ultra-lightweight semantic segmentation network
designed for **DSC / GFLOPs > 5**, built on:
- **Backbone**: MobileNetV3-Small — **first 3 stages only** (ImageNet pre-trained)
- **Neck**: Single 1×1 pointwise bottleneck (48 → 32 channels)
- **Decoder**: Single skip connection at 1/4 scale + depthwise-separable classifier
- **Output**: 21-class logits → binary mask (background vs. all foreground classes)
- **GFLOPs**: ~0.08 (at 300×300 input) — roughly 5× lighter than the original

## File Structure

```
submission/
├── model.py          # EfficientSeg architecture (LiteHybridSeg variant)
├── dataset.py        # VOCDataset + train/val augmentation pipelines
├── losses.py         # FocalTverskyLoss, DiceLoss, CurriculumLoss, compute_dsc
├── flops_utils.py    # Hook-based GFLOPs / MACs counter (from-scratch, no ptflops)
├── train.py          # Training script with GFLOPs reporting + pseudo-label support
├── validate.py       # Evaluation script with GFLOPs + DSC/GFLOPs ratio reporting
├── inference.py      # Binary mask generation for test images (with GFLOPs report)
└── requirements.txt
```

## Setup

```bash
pip install -r requirements.txt
```

## Training

```bash
python train.py \
    --data_root /path/to/VOC2012_train_val/VOC2012_train_val \
    --epochs 80 \
    --batch_size 16 \
    --lr 3e-4 \
    --save_path best_model.pth
```

## Validation

```bash
python validate.py \
    --data_root /path/to/VOC2012_train_val/VOC2012_train_val \
    --checkpoint best_model.pth \
    --split val \
    --tta
```

## Inference (required submission format)

```bash
python inference.py \
    --in_dir=/path/test_images/ \
    --out_dir=/path/<group_no>_output/ \
    --checkpoint=best_model.pth \
    --tta
```

### Output format
- One **binary PNG** per input image
- **Same filename** as the corresponding input image
- Pixel values: `0` = background (black), `255` = foreground (white)
- All 20 VOC foreground classes are merged into a single binary foreground mask

## Key Design Choices

| Component | Choice | Rationale |
|---|---|---|
| Backbone | MobileNetV3-Small (3 stages) | Stops early at 48ch — massive FLOP savings |
| Neck | 1×1 bottleneck (48→32) | Replaces heavy ASPP; minimal FLOPs |
| Decoder | DW-separable classifier + 1 skip | Single skip at 1/4 scale, ~56ch fusion |
| Loss | CurriculumLoss (CE + Tversky + Dice) | Handles class imbalance; curriculum scheduling |
| TTA | H-flip + V-flip ensemble | ~1-2% DSC boost at inference |
| Pseudo labels | Confidence ≥ 0.85 | Leverages unlabelled val data from epoch 20 |
| Scheduler | Warmup (5 ep) + Cosine decay | Stable training convergence |
| GFLOPs counter | Hook-based MACs (flops_utils.py) | From-scratch, no ptflops dependency |

## GFLOPs Reporting

GFLOPs are automatically computed and printed in all scripts:
- **train.py**: Reports GFLOPs at start + DSC/GFLOPs ratio at end
- **validate.py**: Reports GFLOPs, DSC, DSC/GFLOPs ratio, and PASS/FAIL status
- **inference.py**: Reports GFLOPs at model load
