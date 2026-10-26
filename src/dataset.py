import os
import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
import albumentations as A
from albumentations.pytorch import ToTensorV2
from src.utils import decode_rle

def get_transforms():
    """Returns training and validation albumentations pipelines."""
    train_transform = A.Compose([
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomBrightnessContrast(brightness_limit=0.15, contrast_limit=0.15, p=0.3),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])

    val_transform = A.Compose([
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])
    
    return train_transform, val_transform

def prepare_stratified_df(train_csv_path, val_ratio=0.15, seed=42):
    """Pivots train.csv and creates multi-label stratified train and validation splits."""
    from sklearn.model_selection import train_test_split
    
    train_df_raw = pd.read_csv(train_csv_path)
    df_pivoted = train_df_raw.pivot(
        index='image_id', 
        columns='defect_type', 
        values='mask_rle'
    ).reset_index()

    for defect in ['defect_a', 'defect_b', 'defect_c', 'defect_d']:
        df_pivoted[f'has_{defect}'] = df_pivoted[defect].notna()

    df_pivoted['label_combo'] = (
        df_pivoted['has_defect_a'].astype(int).astype(str) + '_' +
        df_pivoted['has_defect_b'].astype(int).astype(str) + '_' +
        df_pivoted['has_defect_c'].astype(int).astype(str) + '_' +
        df_pivoted['has_defect_d'].astype(int).astype(str)
    )

    train_df, val_df = train_test_split(
        df_pivoted,
        test_size=val_ratio,
        random_state=seed,
        stratify=df_pivoted['label_combo']
    )
    return train_df, val_df

class SurfaceDefectDataset(Dataset):
    """PyTorch Dataset loading industrial steel strip images and 4-channel target masks."""
    def __init__(self, df, img_dir, transform=None):
        self.df = df.reset_index(drop=True)
        self.img_dir = img_dir
        self.transform = transform
        self.defect_cols = ['defect_a', 'defect_b', 'defect_c', 'defect_d']
        
    def __len__(self):
        return len(self.df)
        
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        image_path = os.path.join(self.img_dir, f"{row['image_id']}.jpg")
        
        image = cv2.imread(image_path)
        if image is None:
            raise FileNotFoundError(f"Image not found at: {image_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        mask = np.zeros((128, 800, 4), dtype=np.float32)
        for ch_idx, col in enumerate(self.defect_cols):
            rle = row[col]
            if pd.notna(rle) and str(rle).strip() != "":
                mask[:, :, ch_idx] = decode_rle(rle, height=128, width=800)
                
        if self.transform:
            augmented = self.transform(image=image, mask=mask)
            image = augmented['image']                     # [3, 128, 800]
            mask = augmented['mask'].permute(2, 0, 1)      # [4, 128, 800]
            
        return image, mask

class SurfaceTestDataset(Dataset):
    """PyTorch Dataset for generating Kaggle test predictions."""
    def __init__(self, test_dir, sample_sub_df, transform=None):
        self.test_dir = test_dir
        self.image_ids = sample_sub_df['image_id'].drop_duplicates().tolist()
        self.transform = transform

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, idx):
        image_id = self.image_ids[idx]
        image_path = os.path.join(self.test_dir, f"{image_id}.jpg")
        
        image = cv2.imread(image_path)
        if image is None:
            raise FileNotFoundError(f"Test image not found: {image_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        if self.transform:
            augmented = self.transform(image=image)
            image = augmented['image']
            
        return image, image_id
