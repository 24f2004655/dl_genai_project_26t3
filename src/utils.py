import os
import random
import numpy as np
import torch

def seed_everything(seed=42):
    """Ensure reproducibility across python, numpy, and torch."""
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def decode_rle(rle, height=128, width=800):
    """
    Decodes column-major (Fortran order) RLE string into a 2D binary numpy array [H, W].
    """
    if not rle or (isinstance(rle, float) and np.isnan(rle)) or str(rle).strip() == "":
        return np.zeros((height, width), dtype=np.uint8)
        
    rle_numbers = list(map(int, str(rle).split()))
    starts = rle_numbers[0::2]
    lengths = rle_numbers[1::2]
    
    mask = np.zeros(height * width, dtype=np.uint8)
    for start, length in zip(starts, lengths):
        start = start - 1
        mask[start:start + length] = 1
        
    return mask.reshape((height, width), order="F")

def mask_to_rle(mask, min_pixels=150):
    """
    Encodes a 2D binary mask [H, W] into a column-major RLE string.
    Removes small noise blobs (< min_pixels) to suppress false positives.
    """
    if mask.sum() < min_pixels:
        return " "
        
    pixels = mask.T.flatten()
    pixels = np.concatenate([[0], pixels, [0]])
    runs = np.where(pixels[1:] != pixels[:-1])[0] + 1
    runs[1::2] -= runs[::2]
    return ' '.join(str(x) for x in runs)

def evaluate_batch(preds_logits, targets, threshold=0.5):
    """
    Streaming batch-level metric calculation for official competition score:
    Score = 0.70 * FG_Dice + 0.20 * FP_Score + 0.10 * Empty_Acc
    """
    probs = torch.sigmoid(preds_logits)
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
