import torch
import numpy as np
import pandas as pd
from tqdm.auto import tqdm
from src.utils import mask_to_rle

DEFECT_NAMES = ['defect_a', 'defect_b', 'defect_c', 'defect_d']

@torch.no_grad()
def run_inference(model, test_loader, sample_sub_path, output_csv_path, device, threshold=0.5, min_pixels=150):
    """Generates Kaggle submission file for a single trained model."""
    model.eval()
    pred_dict = {}
    
    print(f"Generating predictions -> {output_csv_path}...")
    for images, image_ids in tqdm(test_loader, desc="Inference"):
        images = images.to(device)
        
        with torch.amp.autocast('cuda'):
            outputs = model(images)
            probs = torch.sigmoid(outputs)
            
        preds = (probs > threshold).cpu().numpy().astype(np.uint8)
        
        for b in range(len(image_ids)):
            img_id = image_ids[b]
            for c_idx, defect_name in enumerate(DEFECT_NAMES):
                mask_2d = preds[b, c_idx]
                rle_str = mask_to_rle(mask_2d, min_pixels=min_pixels)
                pred_dict[(img_id, defect_name)] = rle_str

    sub = pd.read_csv(sample_sub_path)
    sub['mask_rle'] = sub.apply(
        lambda row: pred_dict.get((row['image_id'], row['defect_type']), " "), 
        axis=1
    )
    sub.to_csv(output_csv_path, index=False)
    print(f"Saved: {output_csv_path}")
    return sub

@torch.no_grad()
def run_ensemble_inference(model_a, model_b, test_loader, sample_sub_path, output_csv_path, device, 
                           weight_a=0.45, weight_b=0.55, threshold=0.5, min_pixels=150):
    """Generates blended ensemble submission between two architectures."""
    model_a.eval()
    model_b.eval()
    pred_dict = {}
    
    print(f"Generating Ensemble predictions -> {output_csv_path}...")
    for images, image_ids in tqdm(test_loader, desc="Ensemble Inference"):
        images = images.to(device)
        
        with torch.amp.autocast('cuda'):
            pa = torch.sigmoid(model_a(images))
            pb = torch.sigmoid(model_b(images))
            p_blend = (weight_a * pa) + (weight_b * pb)
            
        preds = (p_blend > threshold).cpu().numpy().astype(np.uint8)
        
        for b in range(len(image_ids)):
            img_id = image_ids[b]
            for c_idx, defect_name in enumerate(DEFECT_NAMES):
                mask_2d = preds[b, c_idx]
                rle_str = mask_to_rle(mask_2d, min_pixels=min_pixels)
                pred_dict[(img_id, defect_name)] = rle_str

    sub = pd.read_csv(sample_sub_path)
    sub['mask_rle'] = sub.apply(
        lambda row: pred_dict.get((row['image_id'], row['defect_type']), " "), 
        axis=1
    )
    sub.to_csv(output_csv_path, index=False)
    print(f"Saved ensemble submission: {output_csv_path}")
    return sub
