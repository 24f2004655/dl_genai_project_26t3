# ============================================================
# CELL 1: Install & Import Libraries
# ============================================================
# We need:
# - PyTorch: Deep learning framework to build and train our model
# - albumentations: Data augmentation library that transforms
#   BOTH image and mask together (keeps them aligned)
# - OpenCV (cv2): Fast image loading
# - scikit-learn: For stratified train/val splitting
# - wandb: Experiment tracking (required by project guidelines)
# ============================================================

# !pip install -q albumentations segmentation-models-pytorch wandb

import os
import numpy as np
import pandas as pd
import cv2
import matplotlib.pyplot as plt
from tqdm.auto import tqdm
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')

# PyTorch
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torch.optim as optim
from torch.cuda.amp import autocast, GradScaler

# Augmentations
import albumentations as A
from albumentations.pytorch import ToTensorV2

# Splitting
from sklearn.model_selection import train_test_split

# Reproducibility — set ALL random seeds so results are repeatable
def seed_everything(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

seed_everything(42)

print("All libraries loaded!")
print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")


# ============================================================
# CELL 2: Configuration
# ============================================================
# Keep ALL settings in one place. This makes experimenting easy:
# want to try a different learning rate? Just change CFG.LR.
# Want more epochs? Change CFG.NUM_EPOCHS. No hunting through code.
# ============================================================

class CFG:
    SEED = 42
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # === Paths (Kaggle) ===
    DATA_DIR   = '/kaggle/input/industrial-surface-defect-detection'
    TRAIN_DIR  = f'{DATA_DIR}/train'
    TEST_DIR   = f'{DATA_DIR}/test'
    TRAIN_CSV  = f'{DATA_DIR}/train.csv'
    SAMPLE_SUB = f'{DATA_DIR}/sample_submission.csv'

    # === Image dimensions (original — no resize needed!) ===
    # 800×128 is already divisible by 16 and 32, so U-Net
    # downsampling/upsampling works perfectly without padding.
    IMG_H = 128
    IMG_W = 800
    NUM_CLASSES = 4   # defect_a, defect_b, defect_c, defect_d

    # === Training hyperparameters ===
    BATCH_SIZE  = 16   # Images per forward pass
    NUM_EPOCHS  = 30   # Full passes through training data
    LR          = 1e-3 # Starting learning rate
    WEIGHT_DECAY = 1e-4 # L2 regularization strength
    VAL_RATIO   = 0.15 # 15% of data for validation

    # === Defect type mapping ===
    DEFECT_TYPES  = ['defect_a', 'defect_b', 'defect_c', 'defect_d']
    DEFECT_TO_IDX = {'defect_a': 0, 'defect_b': 1, 'defect_c': 2, 'defect_d': 3}

print(f"Device: {CFG.DEVICE}")


# ============================================================
# CELL 3: RLE Encode/Decode Utilities
# ============================================================
# RLE (Run-Length Encoding) compresses masks efficiently.
#
# Instead of storing 102,400 pixel values (800×128), RLE stores
# only WHERE defects are, as (start, length) pairs.
#
# Example: "10 5 30 4" means:
#   → 5 defective pixels starting at position 10
#   → 4 defective pixels starting at position 30
#   → Everything else = background (no defect)
#
# ⚠️ CRITICAL: This competition uses COLUMN-MAJOR ordering!
# Pixels are counted going DOWN columns first, then moving RIGHT.
# (Not the usual left-to-right, top-to-bottom order)
#
# Fortran order visualization for a 4×3 image:
#   Position:  0  4  8
#              1  5  9
#              2  6  10
#              3  7  11
#   (goes DOWN first, then moves to next column)
# ============================================================

def decode_rle(rle_string, height=128, width=800):
    """Convert RLE string → binary mask (H×W numpy array).

    Used during TRAINING to decode ground truth masks from train.csv.
    """
    if pd.isna(rle_string) or str(rle_string).strip() == '':
        return np.zeros((height, width), dtype=np.uint8)

    numbers = list(map(int, rle_string.split()))
    starts  = numbers[0::2]   # positions where defect begins
    lengths = numbers[1::2]   # how many consecutive pixels

    mask_flat = np.zeros(height * width, dtype=np.uint8)
    for start, length in zip(starts, lengths):
        mask_flat[start : start + length] = 1

    # 'F' = Fortran / column-major order (MUST match competition format)
    return mask_flat.reshape((height, width), order='F')


def encode_rle(mask):
    """Convert binary mask → RLE string (column-major ordering).

    Used during INFERENCE to encode predictions for submission.
    This is the INVERSE of decode_rle.
    """
    # Flatten in column-major order (matching competition format)
    pixels = mask.flatten(order='F')

    # Pad with zeros to detect transitions at boundaries
    pixels = np.concatenate([[0], pixels, [0]])

    # Find indices where value changes (0→1 = defect starts, 1→0 = defect ends)
    transitions = np.where(pixels[1:] != pixels[:-1])[0]

    if len(transitions) == 0:
        return ''   # empty mask = no defect

    # Pair up: [start1, end1, start2, end2, ...] → [(start1, len1), ...]
    runs = transitions.reshape(-1, 2)
    starts  = runs[:, 0]
    lengths = runs[:, 1] - runs[:, 0]

    return ' '.join(f'{s} {l}' for s, l in zip(starts, lengths))

# Quick verification: decode then re-encode should give same result
test_rle = "10 5 30 4"
test_mask = decode_rle(test_rle, 10, 10)
re_encoded = encode_rle(test_mask)
print(f"Original:   '{test_rle}'")
print(f"Re-encoded: '{re_encoded}'")
print(f"Match: {test_rle == re_encoded}")


# ============================================================
# CELL 4: Stratified Train/Validation Split
# ============================================================
# WHY do we need a validation set?
#   → To check if our model GENERALIZES (works on unseen data)
#   → Without it, we can't tell if the model is memorizing
#     the training data (overfitting) vs actually learning
#
# WHY STRATIFIED?
#   → defect_b appears in only 2.7% of images (313 out of 11,393)
#   → Random split might put very few defect_b images in validation
#   → Stratified split ensures PROPORTIONAL representation of ALL
#     defect combinations in both train and val sets
#
# HOW?
#   → For each image, create a label like "0101" meaning:
#     defect_a=absent, defect_b=present, defect_c=absent, defect_d=present
#   → Use this combined label as the stratification key
# ============================================================

train_df = pd.read_csv(CFG.TRAIN_CSV)

# Pivot: one row per image, True/False for each defect
pivot = train_df.pivot_table(
    index='image_id',
    columns='defect_type',
    values='mask_rle',
    aggfunc='first'
)
has_defect = pivot.notna().astype(int)

# Create combined stratification label: "0101", "1000", etc.
has_defect['strat_label'] = (
    has_defect['defect_a'].astype(str)
    + has_defect['defect_b'].astype(str)
    + has_defect['defect_c'].astype(str)
    + has_defect['defect_d'].astype(str)
)

# Perform the split
all_image_ids = has_defect.index.values
strat_labels  = has_defect['strat_label'].values

train_ids, val_ids = train_test_split(
    all_image_ids,
    test_size=CFG.VAL_RATIO,
    random_state=CFG.SEED,
    stratify=strat_labels     # ← this ensures proportional defect distribution
)

# Filter DataFrame by split
train_split = train_df[train_df['image_id'].isin(train_ids)].reset_index(drop=True)
val_split   = train_df[train_df['image_id'].isin(val_ids)].reset_index(drop=True)

print(f"Train: {len(train_ids)} images  ({len(train_split)} rows)")
print(f"Val:   {len(val_ids)} images  ({len(val_split)} rows)")

# Verify: defect proportions should be ~same in train and val
print("\nDefect proportions (should be similar):")
for defect in CFG.DEFECT_TYPES:
    tr_pct = train_split[train_split['defect_type'] == defect]['mask_rle'].notna().mean()
    va_pct = val_split[val_split['defect_type'] == defect]['mask_rle'].notna().mean()
    print(f"  {defect}: train={tr_pct:.3f}  val={va_pct:.3f}")


# ============================================================
# CELL 5: Data Augmentations
# ============================================================
# WHY AUGMENT?
#   With ~9,700 training images, the model can memorize them.
#   Augmentations create "new" variations of existing images,
#   forcing the model to learn GENERAL patterns, not memorize.
#
# WHAT AUGMENTATIONS?
#   → HorizontalFlip: Steel strips look the same left↔right
#   → VerticalFlip: Defects can appear at any vertical position
#   → RandomBrightnessContrast: Simulates lighting variation
#     in factory environments
#   → ShiftScaleRotate: Small position shifts help generalization
#     (rotate_limit=0 because steel strips have fixed orientation)
#   → Normalize: Scale pixels to standard range using ImageNet
#     statistics — helps the model train faster and converge better
#
# WHY NO RANDOM CROP / HEAVY ROTATION?
#   → Images are only 128px tall — cropping loses too much info
#   → Steel strips have a fixed horizontal orientation — rotation
#     would create unrealistic images
#
# ⚠️ IMPORTANT: albumentations applies the SAME spatial transforms
# to both image AND mask — so they stay perfectly aligned!
# ============================================================

def get_train_transforms():
    """Augmentations for training (add variety)."""
    return A.Compose([
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.ShiftScaleRotate(
            shift_limit=0.1,   # shift up to 10% of image size
            scale_limit=0.1,   # zoom in/out up to 10%
            rotate_limit=0,    # NO rotation (strip images)
            border_mode=cv2.BORDER_CONSTANT,
            p=0.3
        ),
        A.RandomBrightnessContrast(
            brightness_limit=0.2,
            contrast_limit=0.2,
            p=0.3
        ),
        A.Normalize(
            mean=[0.485, 0.456, 0.406],  # ImageNet mean
            std=[0.229, 0.224, 0.225]    # ImageNet std
        ),
        ToTensorV2()  # Convert to PyTorch tensor (HWC → CHW)
    ])


def get_val_transforms():
    """For validation/test: ONLY normalize. No augmentation.
    We want to evaluate on 'real' images, not augmented ones.
    """
    return A.Compose([
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2()
    ])


# ============================================================
# CELL 6: PyTorch Dataset Class
# ============================================================
# A PyTorch Dataset tells the DataLoader:
#   1. How many samples? → __len__()
#   2. Give me sample #i → __getitem__(i)
#
# For each image, __getitem__ does:
#   1. Load the .jpg image from disk
#   2. Decode all 4 RLE masks → stack into a 4-channel mask
#   3. Apply augmentations to both image and mask
#   4. Return image tensor (3,128,800) and mask tensor (4,128,800)
#
# Output tensor shapes:
#   image: (3, 128, 800)  → 3 color channels (RGB)
#   mask:  (4, 128, 800)  → 4 binary channels (one per defect)
#     Channel 0 = defect_a presence (0 or 1 per pixel)
#     Channel 1 = defect_b presence
#     Channel 2 = defect_c presence
#     Channel 3 = defect_d presence
# ============================================================

class SteelDataset(Dataset):
    def __init__(self, df, img_dir, transforms=None):
        self.image_ids  = df['image_id'].unique()
        self.img_dir    = img_dir
        self.transforms = transforms

        # Pre-build lookup dict for fast mask retrieval
        # Structure: {image_id: {defect_type: rle_string}}
        self.masks_dict = {}
        for img_id in self.image_ids:
            img_rows = df[df['image_id'] == img_id]
            self.masks_dict[img_id] = {}
            for _, row in img_rows.iterrows():
                self.masks_dict[img_id][row['defect_type']] = row['mask_rle']

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, idx):
        image_id = self.image_ids[idx]

        # 1. Load image (OpenCV reads BGR → convert to RGB)
        img_path = os.path.join(self.img_dir, f"{image_id}.jpg")
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)   # (128, 800, 3)

        # 2. Build 4-channel mask from RLE strings
        mask = np.zeros((CFG.IMG_H, CFG.IMG_W, CFG.NUM_CLASSES), dtype=np.float32)
        for defect_type, ch in CFG.DEFECT_TO_IDX.items():
            rle = self.masks_dict[image_id].get(defect_type)
            mask[:, :, ch] = decode_rle(rle, CFG.IMG_H, CFG.IMG_W)

        # 3. Apply augmentations (to BOTH image and mask)
        if self.transforms:
            augmented = self.transforms(image=image, mask=mask)
            image = augmented['image']    # → (3, H, W) float tensor
            mask  = augmented['mask']     # → (H, W, 4) float tensor

        # 4. Mask shape: (H, W, 4) → (4, H, W) to match PyTorch convention
        if isinstance(mask, torch.Tensor):
            mask = mask.permute(2, 0, 1).float()
        else:
            mask = torch.from_numpy(mask).permute(2, 0, 1).float()

        return image, mask


# ============================================================
# CELL 7: Create DataLoaders & Verify
# ============================================================
# DataLoader handles:
#   → Batching: Group images into batches for efficient GPU use
#   → Shuffling: Randomize order each epoch (training only)
#   → Parallel loading: num_workers processes load data in background
#   → pin_memory: Speeds up CPU→GPU data transfer
# ============================================================

train_dataset = SteelDataset(train_split, CFG.TRAIN_DIR, get_train_transforms())
val_dataset   = SteelDataset(val_split,   CFG.TRAIN_DIR, get_val_transforms())

train_loader = DataLoader(
    train_dataset,
    batch_size=CFG.BATCH_SIZE,
    shuffle=True,       # randomize order each epoch
    num_workers=2,      # parallel data loading
    pin_memory=True,    # faster CPU→GPU transfer
    drop_last=True      # drop last incomplete batch (for stable BatchNorm)
)

val_loader = DataLoader(
    val_dataset,
    batch_size=CFG.BATCH_SIZE,
    shuffle=False,      # no shuffling for validation (reproducibility)
    num_workers=2,
    pin_memory=True
)

# Verify everything works
sample_img, sample_mask = next(iter(train_loader))
print(f"Image batch: {sample_img.shape}")   # → (16, 3, 128, 800)
print(f"Mask batch:  {sample_mask.shape}")   # → (16, 4, 128, 800)
print(f"Image range: [{sample_img.min():.2f}, {sample_img.max():.2f}]")
print(f"Mask values:  {sample_mask.unique().tolist()}")  # should be [0.0, 1.0]


# ============================================================
# CELL 8: Visualize a Training Batch
# ============================================================
# Always visualize your data pipeline before training!
# This catches bugs like wrong normalization, misaligned masks, etc.
# ============================================================

def visualize_batch(images, masks, num_samples=3):
    """Show images with their masks overlaid."""
    # Denormalize images for display
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std  = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    colors = ['red', 'blue', 'green', 'yellow']

    fig, axes = plt.subplots(num_samples, 5, figsize=(25, 4 * num_samples))
    for i in range(num_samples):
        # Denormalize
        img = images[i] * std + mean
        img = img.permute(1, 2, 0).numpy().clip(0, 1)

        # Original image
        axes[i, 0].imshow(img)
        axes[i, 0].set_title(f'Image {i}')
        axes[i, 0].axis('off')

        # Each defect mask
        for c in range(4):
            mask_c = masks[i, c].numpy()
            axes[i, c + 1].imshow(img)
            if mask_c.sum() > 0:
                axes[i, c + 1].imshow(mask_c, alpha=0.4, cmap='Reds')
            axes[i, c + 1].set_title(f'{CFG.DEFECT_TYPES[c]}: {"✓" if mask_c.sum() > 0 else "✗"}')
            axes[i, c + 1].axis('off')

    plt.tight_layout()
    plt.show()

sample_img, sample_mask = next(iter(train_loader))
visualize_batch(sample_img, sample_mask, num_samples=3)


# ============================================================
# CELL 9: U-Net Architecture (FROM SCRATCH — Model 1 of 3)
# ============================================================
#
# U-NET: The most popular architecture for image segmentation.
# Invented in 2015 for biomedical images — perfect for our task!
#
# KEY IDEA: Encoder-Decoder with Skip Connections
#
#   ENCODER (left side):
#     "What is in the image?"
#     → Progressively shrinks the image while learning features
#     → Each level captures more abstract patterns
#     → Like zooming out to see the big picture
#
#   DECODER (right side):
#     "Where exactly is it?"
#     → Progressively grows back to original resolution
#     → Produces a pixel-level prediction
#     → Like zooming back in to pinpoint locations
#
#   SKIP CONNECTIONS (bridges):
#     "Don't forget the fine details!"
#     → Copy features from encoder to decoder at each level
#     → Without these, the decoder loses spatial precision
#     → This is what makes U-Net special
#
#   ARCHITECTURE for our 800×128 images:
#
#     Level 0:  800×128  (64 ch)  ───skip───→  800×128  (64 ch)
#                  ↓ pool                          ↑ upsample
#     Level 1:  400×64   (128 ch) ───skip───→  400×64   (128 ch)
#                  ↓ pool                          ↑ upsample
#     Level 2:  200×32   (256 ch) ───skip───→  200×32   (256 ch)
#                  ↓ pool                          ↑ upsample
#     Level 3:  100×16   (512 ch) ───skip───→  100×16   (512 ch)
#                  ↓ pool                          ↑ upsample
#     Bottleneck: 50×8   (1024 ch)
#
#     Input: (3, 128, 800)  →  Output: (4, 128, 800)
#     Output = per-pixel logits for each of 4 defect types
#
# WHY "FROM SCRATCH"?
#   Project requires 3 models: one from scratch, one pretrained,
#   one of your choice. This U-Net uses NO pretrained weights.
# ============================================================

class DoubleConv(nn.Module):
    """Two consecutive Conv → BatchNorm → ReLU blocks.

    Why DOUBLE conv?
      → One 3×3 conv sees a 3×3 area
      → Two stacked 3×3 convs see a 5×5 area
      → More expressive than a single conv, fewer parameters than 5×5

    Why BatchNorm?
      → Normalizes activations to have mean=0, std=1
      → Stabilizes training, allows higher learning rates
      → Acts as mild regularization (reduces overfitting)
    """
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.double_conv(x)


class UNet(nn.Module):
    """U-Net for multi-label segmentation (4 defect types).

    Args:
        in_channels:  Input image channels (3 for RGB)
        out_channels: Output mask channels (4 for 4 defect types)
        features:     Channel sizes at each encoder level
    """
    def __init__(self, in_channels=3, out_channels=4, features=[64, 128, 256, 512]):
        super().__init__()

        # ---- ENCODER (Downsampling path) ----
        self.encoders = nn.ModuleList()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        ch = in_channels
        for f in features:
            self.encoders.append(DoubleConv(ch, f))
            ch = f

        # ---- BOTTLENECK (deepest level) ----
        self.bottleneck = DoubleConv(features[-1], features[-1] * 2)

        # ---- DECODER (Upsampling path) ----
        self.upconvs  = nn.ModuleList()
        self.decoders = nn.ModuleList()

        for f in reversed(features):
            # ConvTranspose2d: "learnable upsampling" — doubles spatial dims
            self.upconvs.append(
                nn.ConvTranspose2d(f * 2, f, kernel_size=2, stride=2)
            )
            # After concatenating skip: input channels = f (skip) + f (upsampled) = 2f
            self.decoders.append(DoubleConv(f * 2, f))

        # ---- FINAL OUTPUT ----
        # 1×1 conv reduces channels to number of classes
        # No activation here — we apply sigmoid in the loss function
        # (BCEWithLogitsLoss expects raw logits, not probabilities)
        self.final_conv = nn.Conv2d(features[0], out_channels, kernel_size=1)

    def forward(self, x):
        # Collect skip connections during encoding
        skips = []

        # ENCODER: extract features at multiple scales
        for encoder in self.encoders:
            x = encoder(x)
            skips.append(x)    # save for skip connection
            x = self.pool(x)   # downsample 2×

        # BOTTLENECK: deepest feature representation
        x = self.bottleneck(x)

        # DECODER: upsample and combine with skip connections
        skips = skips[::-1]  # reverse to match decoder order

        for idx in range(len(self.decoders)):
            x = self.upconvs[idx](x)         # upsample 2×

            skip = skips[idx]
            # Handle size mismatch (can happen with odd dimensions)
            if x.shape != skip.shape:
                x = F.interpolate(x, size=skip.shape[2:])

            x = torch.cat([skip, x], dim=1)  # concatenate along channels
            x = self.decoders[idx](x)         # refine features

        return self.final_conv(x)  # raw logits (no sigmoid!)


# Verify model works with our image dimensions
model = UNet(in_channels=3, out_channels=4).to(CFG.DEVICE)
dummy_input = torch.randn(2, 3, 128, 800).to(CFG.DEVICE)
dummy_output = model(dummy_input)
print(f"Input:  {dummy_input.shape}")    # (2, 3, 128, 800)
print(f"Output: {dummy_output.shape}")   # (2, 4, 128, 800) ✓

total_params = sum(p.numel() for p in model.parameters())
trainable    = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Parameters: {total_params:,} total, {trainable:,} trainable")

del dummy_input, dummy_output  # free GPU memory


# ============================================================
# CELL 10: Loss Functions
# ============================================================
# PROBLEM: Defects are TINY compared to background.
#   → defect_a covers ~0.73% of pixels
#   → defect_b covers ~0.67% of pixels
#   → 93%+ of all pixels are background (no defect)
#
# If we use only standard pixel-wise loss (BCE), the model
# could predict "no defect everywhere" and still get ~93%
# pixel accuracy! But that's useless for defect detection.
#
# SOLUTION: Combine TWO complementary loss functions:
#
# 1. BCE (Binary Cross-Entropy):
#    → Standard pixel classification loss
#    → Provides smooth, stable gradients for every pixel
#    → Problem: treats all pixels equally → background dominates
#
# 2. Dice Loss:
#    → Directly measures overlap between prediction and truth
#    → Dice = 2×|pred ∩ truth| / (|pred| + |truth|)
#    → This IS our main evaluation metric!
#    → Naturally handles class imbalance (doesn't care about
#      background pixels, only about the overlap)
#    → Problem: gradients can be noisy for very small masks
#
# COMBINED (0.5×BCE + 0.5×Dice):
#    → BCE gives stable training signal
#    → Dice focuses on the metric we actually care about
#    → Together: stable AND effective
# ============================================================

class DiceLoss(nn.Module):
    """Soft Dice Loss.

    'Soft' because we use probabilities, not hard 0/1 predictions.
    This makes the loss differentiable (can compute gradients).

    smooth term (1e-6) prevents division by zero when both
    prediction and truth are empty.
    """
    def __init__(self, smooth=1e-6):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits, targets):
        probs = torch.sigmoid(logits)  # logits → probabilities [0, 1]

        # Flatten spatial dims: (B, 4, H, W) → (B, 4, H*W)
        probs   = probs.view(probs.shape[0], probs.shape[1], -1)
        targets = targets.view(targets.shape[0], targets.shape[1], -1)

        # Dice per class per sample
        intersection = (probs * targets).sum(dim=2)
        union        = probs.sum(dim=2) + targets.sum(dim=2)

        dice = (2.0 * intersection + self.smooth) / (union + self.smooth)

        return 1.0 - dice.mean()  # Loss = 1 - Dice (lower is better)


class CombinedLoss(nn.Module):
    """BCE + Dice loss combination."""
    def __init__(self, bce_weight=0.5, dice_weight=0.5):
        super().__init__()
        self.bce  = nn.BCEWithLogitsLoss()  # handles sigmoid internally
        self.dice = DiceLoss()
        self.bce_w  = bce_weight
        self.dice_w = dice_weight

    def forward(self, logits, targets):
        return self.bce_w * self.bce(logits, targets) + self.dice_w * self.dice(logits, targets)


# ============================================================
# CELL 11: Evaluation Metrics
# ============================================================
# We track Dice coefficient per defect class and overall mean.
# This matches the competition's primary metric (70% of score).
# ============================================================

def dice_coefficient(pred, truth, smooth=1e-6):
    """Dice score between two binary masks (0 to 1, higher = better)."""
    intersection = (pred * truth).sum()
    return (2.0 * intersection + smooth) / (pred.sum() + truth.sum() + smooth)


def compute_metrics(logits, targets, threshold=0.5):
    """Compute per-class and mean Dice from model output."""
    probs = torch.sigmoid(logits)
    preds = (probs > threshold).float()

    scores = {}
    dice_values = []
    for c, name in enumerate(CFG.DEFECT_TYPES):
        d = dice_coefficient(preds[:, c], targets[:, c]).item()
        scores[f'dice_{name[-1]}'] = d   # dice_a, dice_b, dice_c, dice_d
        dice_values.append(d)

    scores['dice_mean'] = np.mean(dice_values)
    return scores


# ============================================================
# CELL 12: Training & Validation Functions
# ============================================================
# train_one_epoch: One full pass through training data
#   → Forward pass (compute predictions)
#   → Compute loss
#   → Backward pass (compute gradients)
#   → Optimizer step (update weights)
#
# validate: One full pass through validation data
#   → Forward pass ONLY (no gradient computation)
#   → @torch.no_grad() saves memory and speeds up validation
#
# Mixed Precision (AMP):
#   → Uses float16 for forward pass (2× less memory, faster)
#   → Keeps float32 for gradients (numerical stability)
#   → Free speedup on modern GPUs!
# ============================================================

def train_one_epoch(model, loader, optimizer, criterion, device, scaler=None):
    model.train()  # enable dropout, batch norm in training mode
    running_loss = 0.0
    all_metrics  = defaultdict(float)
    num_batches  = 0

    pbar = tqdm(loader, desc='  Train', leave=False)
    for images, masks in pbar:
        images = images.to(device)
        masks  = masks.to(device)

        optimizer.zero_grad()  # clear old gradients

        # Mixed precision training
        if scaler:
            with autocast():
                outputs = model(images)
                loss    = criterion(outputs, masks)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            outputs = model(images)
            loss    = criterion(outputs, masks)
            loss.backward()
            optimizer.step()

        # Track metrics
        running_loss += loss.item()
        metrics = compute_metrics(outputs.detach(), masks)
        for k, v in metrics.items():
            all_metrics[k] += v
        num_batches += 1

        pbar.set_postfix(loss=f'{loss.item():.4f}', dice=f'{metrics["dice_mean"]:.4f}')

    avg_loss    = running_loss / num_batches
    avg_metrics = {k: v / num_batches for k, v in all_metrics.items()}
    return avg_loss, avg_metrics


@torch.no_grad()  # disable gradient computation — saves memory
def validate(model, loader, criterion, device):
    model.eval()   # disable dropout, batch norm in eval mode
    running_loss = 0.0
    all_metrics  = defaultdict(float)
    num_batches  = 0

    for images, masks in tqdm(loader, desc='  Val', leave=False):
        images = images.to(device)
        masks  = masks.to(device)

        outputs = model(images)
        loss    = criterion(outputs, masks)

        running_loss += loss.item()
        metrics = compute_metrics(outputs, masks)
        for k, v in metrics.items():
            all_metrics[k] += v
        num_batches += 1

    avg_loss    = running_loss / num_batches
    avg_metrics = {k: v / num_batches for k, v in all_metrics.items()}
    return avg_loss, avg_metrics


# ============================================================
# CELL 13: Training Loop
# ============================================================
# TRAINING STRATEGY:
#
# Optimizer: AdamW
#   → Adam with proper weight decay (L2 regularization)
#   → Weight decay prevents weights from growing too large
#   → Helps prevent overfitting
#
# Scheduler: CosineAnnealingLR
#   → Gradually reduces learning rate following a cosine curve
#   → High LR at start → explores broadly
#   → Low LR at end → fine-tunes into a good minimum
#   → Better than constant LR or step decay
#
# Best model saving:
#   → Track the best validation Dice score
#   → Save model weights whenever val Dice improves
#   → At the end, we use the BEST model, not the last one
# ============================================================

# Initialize everything fresh
model     = UNet(in_channels=3, out_channels=4).to(CFG.DEVICE)
criterion = CombinedLoss(bce_weight=0.5, dice_weight=0.5)
optimizer = optim.AdamW(model.parameters(), lr=CFG.LR, weight_decay=CFG.WEIGHT_DECAY)
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=CFG.NUM_EPOCHS)

# Mixed precision (only on GPU)
scaler = GradScaler() if CFG.DEVICE.type == 'cuda' else None

# ── W&B Initialization ──
# Uncomment and fill in your roll number:
# wandb.init(
#     project="YOUR_ROLLNO-t32026",
#     name="unet-from-scratch-v1",
#     config={
#         "model": "UNet-scratch",
#         "epochs": CFG.NUM_EPOCHS,
#         "batch_size": CFG.BATCH_SIZE,
#         "lr": CFG.LR,
#         "loss": "BCE+Dice",
#         "optimizer": "AdamW",
#         "scheduler": "CosineAnnealing",
#         "img_size": f"{CFG.IMG_W}x{CFG.IMG_H}",
#     }
# )

# Training history (for plotting later)
history = {
    'train_loss': [], 'val_loss': [],
    'train_dice': [], 'val_dice': [],
    'lr': []
}

best_dice  = 0.0
best_epoch = 0

print(f"{'='*60}")
print(f"  Training U-Net from scratch")
print(f"  Epochs: {CFG.NUM_EPOCHS} | Batch size: {CFG.BATCH_SIZE}")
print(f"  LR: {CFG.LR} | Device: {CFG.DEVICE}")
print(f"{'='*60}\n")

for epoch in range(1, CFG.NUM_EPOCHS + 1):
    print(f"Epoch {epoch}/{CFG.NUM_EPOCHS}")

    # Train
    train_loss, train_metrics = train_one_epoch(
        model, train_loader, optimizer, criterion, CFG.DEVICE, scaler
    )

    # Validate
    val_loss, val_metrics = validate(
        model, val_loader, criterion, CFG.DEVICE
    )

    # Update learning rate
    scheduler.step()
    current_lr = optimizer.param_groups[0]['lr']

    # Save history
    history['train_loss'].append(train_loss)
    history['val_loss'].append(val_loss)
    history['train_dice'].append(train_metrics['dice_mean'])
    history['val_dice'].append(val_metrics['dice_mean'])
    history['lr'].append(current_lr)

    # Print results
    print(f"  Train Loss: {train_loss:.4f} | Dice: {train_metrics['dice_mean']:.4f}")
    print(f"  Val   Loss: {val_loss:.4f} | Dice: {val_metrics['dice_mean']:.4f}")
    print(f"  Per-class:  A={val_metrics['dice_a']:.4f}  B={val_metrics['dice_b']:.4f}  "
          f"C={val_metrics['dice_c']:.4f}  D={val_metrics['dice_d']:.4f}")
    print(f"  LR: {current_lr:.6f}")

    # W&B logging (uncomment when using W&B)
    # wandb.log({
    #     'epoch': epoch,
    #     'train_loss': train_loss, 'val_loss': val_loss,
    #     'train_dice': train_metrics['dice_mean'],
    #     'val_dice': val_metrics['dice_mean'],
    #     'val_dice_a': val_metrics['dice_a'],
    #     'val_dice_b': val_metrics['dice_b'],
    #     'val_dice_c': val_metrics['dice_c'],
    #     'val_dice_d': val_metrics['dice_d'],
    #     'lr': current_lr,
    # })

    # Save best model
    if val_metrics['dice_mean'] > best_dice:
        best_dice  = val_metrics['dice_mean']
        best_epoch = epoch
        torch.save(model.state_dict(), 'best_unet.pth')
        print(f"  ★ New best! Val Dice: {best_dice:.4f}")

    print()

print(f"{'='*60}")
print(f"  Done! Best Val Dice: {best_dice:.4f} at epoch {best_epoch}")
print(f"{'='*60}")

# wandb.finish()


# ============================================================
# CELL 14: Plot Training History
# ============================================================

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# Loss
axes[0].plot(history['train_loss'], label='Train')
axes[0].plot(history['val_loss'], label='Val')
axes[0].set_title('Loss')
axes[0].set_xlabel('Epoch')
axes[0].legend()
axes[0].grid(True)

# Dice
axes[1].plot(history['train_dice'], label='Train')
axes[1].plot(history['val_dice'], label='Val')
axes[1].set_title('Dice Coefficient')
axes[1].set_xlabel('Epoch')
axes[1].legend()
axes[1].grid(True)

# Learning Rate
axes[2].plot(history['lr'])
axes[2].set_title('Learning Rate')
axes[2].set_xlabel('Epoch')
axes[2].grid(True)

plt.tight_layout()
plt.show()


# ============================================================
# CELL 15: Visualize Predictions on Validation Set
# ============================================================
# Always look at your model's predictions! Numbers alone can
# be misleading. Visual inspection reveals:
#   → Is the model finding defects in the right locations?
#   → Are predictions too big/small/noisy?
#   → Which defect types does it struggle with?
# ============================================================

model.load_state_dict(torch.load('best_unet.pth'))
model.eval()

# Get a validation batch
val_images, val_masks = next(iter(val_loader))
with torch.no_grad():
    val_preds = torch.sigmoid(model(val_images.to(CFG.DEVICE))).cpu()

# Denormalize for display
mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
std  = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

fig, axes = plt.subplots(4, 3, figsize=(20, 16))
for i in range(4):
    img = (val_images[i] * std + mean).permute(1, 2, 0).numpy().clip(0, 1)

    # Original image
    axes[i, 0].imshow(img)
    axes[i, 0].set_title('Image')
    axes[i, 0].axis('off')

    # Ground truth mask (combine all 4 channels with different colors)
    truth_overlay = img.copy()
    for c in range(4):
        m = val_masks[i, c].numpy()
        if m.sum() > 0:
            color = [[1, 0, 0], [0, 0, 1], [0, 1, 0], [1, 1, 0]][c]
            for ch in range(3):
                truth_overlay[:, :, ch] = np.where(m > 0, color[ch] * 0.5 + img[:, :, ch] * 0.5, truth_overlay[:, :, ch])
    axes[i, 1].imshow(truth_overlay)
    axes[i, 1].set_title('Ground Truth')
    axes[i, 1].axis('off')

    # Predicted mask
    pred_overlay = img.copy()
    for c in range(4):
        m = (val_preds[i, c] > 0.5).numpy()
        if m.sum() > 0:
            color = [[1, 0, 0], [0, 0, 1], [0, 1, 0], [1, 1, 0]][c]
            for ch in range(3):
                pred_overlay[:, :, ch] = np.where(m > 0, color[ch] * 0.5 + img[:, :, ch] * 0.5, pred_overlay[:, :, ch])
    axes[i, 2].imshow(pred_overlay)
    axes[i, 2].set_title('Prediction')
    axes[i, 2].axis('off')

plt.suptitle('Red=defect_a  Blue=defect_b  Green=defect_c  Yellow=defect_d', fontsize=14)
plt.tight_layout()
plt.show()


# ============================================================
# CELL 16: Inference on Test Set → Generate Submission
# ============================================================
# INFERENCE PIPELINE:
#   1. Load the best saved model
#   2. For each test image:
#      a. Load and preprocess (normalize only, no augmentation)
#      b. Forward pass → logits
#      c. Sigmoid → probabilities [0, 1]
#      d. Threshold at 0.5 → binary mask
#      e. Encode each of 4 channels as RLE
#   3. Create submission.csv matching Kaggle's expected format
#
# We iterate through sample_submission.csv to ensure we match
# the exact row order Kaggle expects.
# ============================================================

model.load_state_dict(torch.load('best_unet.pth'))
model.eval()

sample_sub     = pd.read_csv(CFG.SAMPLE_SUB)
test_transforms = get_val_transforms()

# Cache predictions per image (each image is used for 4 rows)
cached_preds = {}
submission_rles = []

with torch.no_grad():
    for _, row in tqdm(sample_sub.iterrows(), total=len(sample_sub), desc='Inference'):
        img_id      = row['image_id']
        defect_type = row['defect_type']
        ch          = CFG.DEFECT_TO_IDX[defect_type]

        # Predict once per image, reuse for all 4 defect types
        if img_id not in cached_preds:
            img_path = os.path.join(CFG.TEST_DIR, f"{img_id}.jpg")
            image    = cv2.imread(img_path)
            image    = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

            aug       = test_transforms(image=image)
            img_tensor = aug['image'].unsqueeze(0).to(CFG.DEVICE)  # (1,3,128,800)

            logits = model(img_tensor)
            probs  = torch.sigmoid(logits)
            cached_preds[img_id] = (probs > 0.5).cpu().numpy()[0]  # (4,128,800)

        # Encode the specific defect channel
        mask = cached_preds[img_id][ch]
        rle  = encode_rle(mask)
        submission_rles.append(rle if rle else ' ')  # space for empty masks

        # Free memory periodically
        if len(cached_preds) > 500:
            cached_preds.clear()

# Build submission DataFrame
sample_sub['mask_rle'] = submission_rles
sample_sub.to_csv('submission.csv', index=False)

print(f"\n✓ Submission saved: submission.csv")
print(f"  Shape: {sample_sub.shape}")
non_empty = (sample_sub['mask_rle'] != ' ').sum()
print(f"  Non-empty masks: {non_empty}/{len(sample_sub)} ({non_empty/len(sample_sub)*100:.1f}%)")
print(f"\nFirst 8 rows:")
print(sample_sub.head(8))
