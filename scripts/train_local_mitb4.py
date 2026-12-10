import os
import gc
import copy
import time
import shutil
import cv2
import numpy as np
import pandas as pd
from tqdm.auto import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.amp import autocast, GradScaler

import albumentations as A
from albumentations.pytorch import ToTensorV2
from sklearn.model_selection import train_test_split
import segmentation_models_pytorch as smp

# --- Global Configuration ---
class CFG:
    seed = 42
    epochs = 30
    batch_size = 8
    accum_steps = 2        # Effective batch size = 16
    num_workers = 0        # Windows safe multiprocessing
    lr = 2.5e-4            # Optimal learning rate for mit_b4
    min_lr = 1e-6
    weight_decay = 1e-4
    
    img_height = 128
    img_width = 800
    in_channels = 1
    num_classes = 4
    defect_names = ['defect_a', 'defect_b', 'defect_c', 'defect_d']
    
    data_dir = r"D:\DLGenAI_project\dataset"
    train_csv = os.path.join(data_dir, "train.csv")
    train_img_dir = os.path.join(data_dir, "train")
    
    models_dir = r"D:\DLGenAI_project\models"
    desktop_dir = r"C:\Users\vaasa\Desktop\v8"
    save_path = os.path.join(models_dir, "best_model5_segformer_mitb4.pth")
    desktop_save_path = os.path.join(desktop_dir, "best_model5_segformer_mitb4.pth")

os.makedirs(CFG.models_dir, exist_ok=True)
os.makedirs(CFG.desktop_dir, exist_ok=True)

def seed_everything(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

seed_everything(CFG.seed)
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# --- Column-Major RLE Engine ---
def decode_rle(rle, height=128, width=800):
    if pd.isna(rle) or str(rle).strip() == "":
        return np.zeros((height, width), dtype=np.uint8)
    tokens = [int(x) for x in str(rle).split()]
    mask = np.zeros(height * width, dtype=np.uint8)
    for i in range(0, len(tokens), 2):
        start = tokens[i] - 1
        length = tokens[i + 1]
        mask[start : start + length] = 1
    return mask.reshape((height, width), order='F')

# --- Transforms ---
train_transforms = A.Compose([
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.5),
    A.RandomBrightnessContrast(brightness_limit=0.15, contrast_limit=0.15, p=0.3),
    A.Normalize(mean=(0.45,), std=(0.22,)),
    ToTensorV2()
])

val_transforms = A.Compose([
    A.Normalize(mean=(0.45,), std=(0.22,)),
    ToTensorV2()
])

# --- Dataset Class ---
class SteelDataset(Dataset):
    def __init__(self, df, img_dir, transforms):
        self.df = df.reset_index(drop=True)
        self.img_dir = img_dir
        self.transforms = transforms
        
    def __len__(self):
        return len(self.df)
        
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_id = str(row['image_id'])
        img_filename = img_id if img_id.endswith(('.jpg', '.png', '.jpeg')) else f"{img_id}.jpg"
        path = os.path.join(self.img_dir, img_filename)
        
        image = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if image is None:
            image = np.zeros((CFG.img_height, CFG.img_width), dtype=np.uint8)
            
        if image.shape != (CFG.img_height, CFG.img_width):
            image = cv2.resize(image, (CFG.img_width, CFG.img_height), interpolation=cv2.INTER_LINEAR)
            
        masks = np.zeros((CFG.img_height, CFG.img_width, CFG.num_classes), dtype=np.float32)
        for i, d in enumerate(CFG.defect_names):
            rle = row[d]
            if pd.notna(rle) and str(rle).strip() != "":
                masks[:, :, i] = decode_rle(rle, height=CFG.img_height, width=CFG.img_width)
            
        augmented = self.transforms(image=image, mask=masks)
        image_tensor = augmented['image']
        mask_tensor = augmented['mask'].permute(2, 0, 1).float()
        return image_tensor, mask_tensor

# --- Per-Channel Spatial BCEDiceLoss ---
class BCEDiceLoss(nn.Module):
    def __init__(self, bce_weight=0.5, smooth=1e-6):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.bce_weight = bce_weight
        self.smooth = smooth

    def forward(self, logits, targets):
        bce_loss = self.bce(logits, targets)
        probs = torch.sigmoid(logits)
        intersection = (probs * targets).sum(dim=(2, 3))
        union = probs.sum(dim=(2, 3)) + targets.sum(dim=(2, 3))
        dice_loss = 1.0 - ((2.0 * intersection + self.smooth) / (union + self.smooth)).mean()
        return (self.bce_weight * bce_loss) + ((1.0 - self.bce_weight) * dice_loss)

# --- Streaming Metrics ---
def evaluate_batch_streaming(logits, targets, threshold=0.5):
    probs = torch.sigmoid(logits)
    preds_bin = (probs > threshold)
    targets_bin = (targets > 0.5)
    
    fg_dices = []
    empty_correct_count = 0
    empty_total_count = 0
    
    B, C, H, W = targets.shape
    for b in range(B):
        for c in range(C):
            t = targets_bin[b, c]
            p = preds_bin[b, c]
            t_sum = t.sum().item()
            p_sum = p.sum().item()
            
            if t_sum > 0:
                inter = (p & t).sum().item()
                dice = (2.0 * inter) / (p_sum + t_sum + 1e-7)
                fg_dices.append(dice)
            else:
                empty_total_count += 1
                if p_sum == 0:
                    empty_correct_count += 1
                    
    return fg_dices, empty_correct_count, empty_total_count

def main():
    print("=" * 70)
    print("    LOCAL TRAINING: SEGFORMER MiT-B4 (61.4M PARAMS) ON RTX 3060     ")
    print("=" * 70)
    print(f"Device: {device} ({torch.cuda.get_device_name(0)})")
    
    # 1. Prepare Data
    train_raw = pd.read_csv(CFG.train_csv)
    df_pivoted = train_raw.pivot(index='image_id', columns='defect_type', values='mask_rle').reset_index()

    for d in CFG.defect_names:
        if d not in df_pivoted.columns:
            df_pivoted[d] = ' '
        df_pivoted[d] = df_pivoted[d].fillna(' ')

    # Stratified split
    for d in CFG.defect_names:
        df_pivoted[f'has_{d}'] = (df_pivoted[d].str.strip() != '').astype(int)
    df_pivoted['strata'] = (
        df_pivoted['has_defect_a'].astype(str) + '_' +
        df_pivoted['has_defect_b'].astype(str) + '_' +
        df_pivoted['has_defect_c'].astype(str) + '_' +
        df_pivoted['has_defect_d'].astype(str)
    )

    train_df, val_df = train_test_split(
        df_pivoted, test_size=0.15, random_state=CFG.seed,
        stratify=df_pivoted['strata'] if df_pivoted['strata'].value_counts().min() >= 2 else None
    )
    print(f"Dataset Loaded | Train: {len(train_df)} images | Val: {len(val_df)} images")

    train_dataset = SteelDataset(train_df, CFG.train_img_dir, train_transforms)
    val_dataset = SteelDataset(val_df, CFG.train_img_dir, val_transforms)

    train_loader = DataLoader(train_dataset, batch_size=CFG.batch_size, shuffle=True, num_workers=CFG.num_workers, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=CFG.batch_size, shuffle=False, num_workers=CFG.num_workers, pin_memory=True)

    # 2. Instantiate Model
    print("\nInstantiating SegFormer (mit_b4) + FPN Decoder with Pretrained ImageNet Weights...")
    model_5 = smp.FPN(
        encoder_name="mit_b4",
        encoder_weights="imagenet",
        in_channels=1,
        classes=4,
        activation=None
    ).to(device)

    total_params = sum(p.numel() for p in model_5.parameters())
    print(f"Model Initialized! Total Parameters: {total_params:,}")

    # 3. Setup Training Components
    optimizer = optim.AdamW(model_5.parameters(), lr=CFG.lr, weight_decay=CFG.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=CFG.epochs, eta_min=CFG.min_lr)
    scaler = GradScaler('cuda')
    criterion = BCEDiceLoss(bce_weight=0.5, smooth=1e-6).to(device)

    best_score = 0.0
    start_total_time = time.time()

    print(f"\n{'='*70}\nStarting 30-Epoch Training on RTX 3060 (Batch Size: {CFG.batch_size}, Accum: {CFG.accum_steps})\n{'='*70}")

    for epoch in range(1, CFG.epochs + 1):
        t0 = time.time()
        model_5.train()
        train_loss = 0.0
        optimizer.zero_grad()
        
        for step, (images, masks) in enumerate(tqdm(train_loader, desc=f"[Epoch {epoch:02d}/{CFG.epochs}] Train", leave=False)):
            images = images.to(device)
            masks = masks.to(device)
            
            with autocast('cuda'):
                logits = model_5(images)
                loss = criterion(logits, masks)
                loss = loss / CFG.accum_steps
                
            scaler.scale(loss).backward()
            
            if (step + 1) % CFG.accum_steps == 0 or (step + 1) == len(train_loader):
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                
            train_loss += loss.item() * CFG.accum_steps
            del images, masks, logits, loss
            
        train_loss /= len(train_loader)
        scheduler.step()
        
        # Validation Evaluation
        model_5.eval()
        val_loss = 0.0
        all_fg_dices = []
        total_empty_correct = 0
        total_empty_samples = 0
        
        with torch.no_grad():
            for images, masks in tqdm(val_loader, desc=f"[Epoch {epoch:02d}/{CFG.epochs}] Val", leave=False):
                images = images.to(device)
                masks = masks.to(device)
                with autocast('cuda'):
                    logits = model_5(images)
                    loss = criterion(logits, masks)
                val_loss += loss.item()
                
                dices, correct_empty, total_empty = evaluate_batch_streaming(logits, masks, threshold=0.5)
                all_fg_dices.extend(dices)
                total_empty_correct += correct_empty
                total_empty_samples += total_empty
                del images, masks, logits, loss
                
        val_loss /= len(val_loader)
        fg_dice = float(np.mean(all_fg_dices)) if all_fg_dices else 0.0
        empty_acc = float(total_empty_correct / total_empty_samples) if total_empty_samples > 0 else 1.0
        comp_score = (0.70 * fg_dice) + (0.30 * empty_acc)
        epoch_time = time.time() - t0
        
        print(f"Epoch {epoch:02d}/{CFG.epochs} ({epoch_time:.0f}s) | Train: {train_loss:.4f} | Val: {val_loss:.4f} | Comp Score: {comp_score:.5f} (FG: {fg_dice:.4f}, Empty: {empty_acc:.4f}) | LR: {scheduler.get_last_lr()[0]:.6f}")
        
        if comp_score > best_score:
            best_score = comp_score
            torch.save(copy.deepcopy(model_5.state_dict()), CFG.save_path)
            shutil.copyfile(CFG.save_path, CFG.desktop_save_path)
            print(f"  [x] New Best Model 5 Checkpoint Saved! Score: {best_score:.5f}")
            
        gc.collect()
        torch.cuda.empty_cache()

    total_time = (time.time() - start_total_time) / 60
    print("\n" + "=" * 70)
    print(f"Training Complete in {total_time:.1f} minutes! Peak Validation Score: {best_score:.5f}")
    print(f"Saved Checkpoint: {CFG.save_path}")
    print(f"Saved Checkpoint: {CFG.desktop_save_path}")
    print("=" * 70)

if __name__ == "__main__":
    main()
