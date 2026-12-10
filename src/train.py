import os
import gc
import numpy as np
import torch
from torch.cuda.amp import autocast, GradScaler
from tqdm.auto import tqdm
from src.utils import evaluate_batch

scaler = GradScaler()

def train_one_epoch(model, loader, optimizer, criterion, device):
    """Executes one training epoch with mixed-precision (AMP)."""
    model.train()
    running_loss = 0.0
    
    pbar = tqdm(loader, desc="  Train", leave=False)
    for images, masks in pbar:
        images = images.to(device)
        masks  = masks.to(device)
        
        optimizer.zero_grad()
        
        with autocast():
            outputs = model(images)
            loss = criterion(outputs, masks)
            
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        
        running_loss += loss.item()
        pbar.set_postfix(loss=f"{loss.item():.4f}")
        
        del images, masks, outputs
        
    return running_loss / len(loader)

@torch.no_grad()
def validate(model, loader, criterion, device, threshold=0.5):
    """Executes validation without accumulating full tensors in memory."""
    model.eval()
    running_loss = 0.0
    
    all_fg_dices = []
    total_empty_correct = 0
    total_empty_samples = 0
    
    for images, masks in tqdm(loader, desc="  Val", leave=False):
        images = images.to(device)
        masks  = masks.to(device)
        
        with autocast():
            outputs = model(images)
            loss = criterion(outputs, masks)
            
        running_loss += loss.item()
        
        dices, correct_empty, total_empty = evaluate_batch(outputs, masks, threshold=threshold)
        all_fg_dices.extend(dices)
        total_empty_correct += correct_empty
        total_empty_samples += total_empty
        
        del outputs, images, masks
        
    val_loss = running_loss / len(loader)
    
    fg_dice   = np.mean(all_fg_dices) if all_fg_dices else 0.0
    empty_acc = (total_empty_correct / total_empty_samples) if total_empty_samples > 0 else 1.0
    fp_score  = empty_acc
    
    comp_score = 0.70 * fg_dice + 0.20 * fp_score + 0.10 * empty_acc
    
    return val_loss, {
        'total_score': comp_score,
        'fg_dice': fg_dice,
        'empty_acc': empty_acc
    }
