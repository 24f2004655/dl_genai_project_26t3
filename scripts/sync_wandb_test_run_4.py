import os
import json
import re
import wandb

# Ensure CoreWeave endpoint is used
os.environ["WANDB_BASE_URL"] = "https://api.forge.coreweave.com"

ENTITY = "vaikunth-indian-institute-of-technology-madras"
PROJECT = "24f2004655-t32026"
GROUP = "test_run_4"

print(f"Logging in to CoreWeave Forge W&B ({ENTITY}/{PROJECT})...")
wandb.login(host="https://api.forge.coreweave.com")

# 1. Parse execution history from v8 notebook
nb = json.load(open('notebooks/v8_from_desktop.ipynb', 'r', encoding='utf-8'))

def parse_epochs(cell_idx):
    c = nb['cells'][cell_idx]
    history = []
    text = ""
    for out in c.get('outputs', []):
        text += ''.join(out.get('text', [])) + "\n"
        
    pattern = re.compile(
        r'Epoch\s+(\d+)\s+\|\s+Train:\s+([0-9.]+)\s+\|\s+Val:\s+([0-9.]+)\s+\|\s+Comp Score:\s+([0-9.]+)\s+\(FG Dice:\s+([0-9.]+),\s+FP:\s+([0-9.]+)\)'
    )
    for match in pattern.finditer(text):
        ep, tr_loss, val_loss, comp, fg, fp = match.groups()
        history.append({
            "epoch": int(ep),
            "train_loss": float(tr_loss),
            "val_loss": float(val_loss),
            "comp_score": float(comp),
            "fg_dice": float(fg),
            "fp_score": float(fp)
        })
    return history

h1 = parse_epochs(98)
h2 = parse_epochs(100)
h3 = parse_epochs(102)

print(f"Extracted: Model 1 ({len(h1)} epochs), Model 2 ({len(h2)} epochs), Model 3 ({len(h3)} epochs)")

runs_data = [
    {
        "name": "test_run_4_model1_hybrid_scratch_unet",
        "group": GROUP,
        "config": {
            "run": "test_run_4",
            "model_type": "Scratch",
            "architecture": "Hybrid Res-SE-ASPP U-Net",
            "backbone": "Custom Scratch (Residual + SE + ASPP)",
            "in_channels": 1,
            "batch_size": 16,
            "epochs": len(h1),
            "lr": 1e-3,
            "optimizer": "AdamW",
            "loss": "BCE + Soft Dice (Per-Channel)"
        },
        "summary": {
            "best_comp_score": 0.64875,
            "final_val_loss": h1[-1]["val_loss"] if h1 else 0.4611,
            "peak_fg_dice": max([x["fg_dice"] for x in h1]) if h1 else 0.6167
        },
        "history": h1
    },
    {
        "name": "test_run_4_model2_resnet34_unet",
        "group": GROUP,
        "config": {
            "run": "test_run_4",
            "model_type": "Pretrained",
            "architecture": "U-Net",
            "backbone": "ResNet-34",
            "in_channels": 1,
            "batch_size": 16,
            "epochs": len(h2),
            "lr": 5e-4,
            "optimizer": "AdamW",
            "loss": "BCE + Soft Dice (Per-Channel)"
        },
        "summary": {
            "best_comp_score": 0.67146,
            "final_val_loss": h2[-1]["val_loss"] if h2 else 0.4617,
            "peak_fg_dice": max([x["fg_dice"] for x in h2]) if h2 else 0.6052
        },
        "history": h2
    },
    {
        "name": "test_run_4_model3_deeplabv3p_effnet",
        "group": GROUP,
        "config": {
            "run": "test_run_4",
            "model_type": "Pretrained",
            "architecture": "DeepLabV3+",
            "backbone": "EfficientNet-B2",
            "in_channels": 1,
            "batch_size": 16,
            "epochs": len(h3),
            "lr": 5e-4,
            "optimizer": "AdamW",
            "loss": "BCE + Soft Dice (Per-Channel)"
        },
        "summary": {
            "best_comp_score": 0.70226,
            "final_val_loss": h3[-1]["val_loss"] if h3 else 0.3939,
            "peak_fg_dice": max([x["fg_dice"] for x in h3]) if h3 else 0.6433
        },
        "history": h3
    },
    {
        "name": "test_run_4_ensemble_4pass_tta",
        "group": GROUP,
        "config": {
            "run": "test_run_4",
            "method": "Specialist Weighted Blend (ResNet + DeepLab + Scratch)",
            "specialist_weights": {
                "defect_a": [0.15, 0.45, 0.40],
                "defect_b": [0.10, 0.75, 0.15],
                "defect_c": [0.10, 0.20, 0.70],
                "defect_d": [0.10, 0.45, 0.45]
            },
            "tta": "4-Pass (Original + H-Flip + V-Flip + HV-Flip)",
            "conflict_resolver": "Spatial Conflict Resolver (Argmax)",
            "defect_counts": {
                "defect_a": 333,
                "defect_b": 185,
                "defect_c": 1424,
                "defect_d": 1001,
                "total": 2943
            }
        },
        "summary": {
            "kaggle_public_lb": 0.68769,
            "status": "Verified on Kaggle Leaderboard (Version 8)"
        },
        "history": []
    }
]

print(f"Pushing {len(runs_data)} runs to CoreWeave W&B (Group: {GROUP})...")
settings = wandb.Settings(base_url="https://api.forge.coreweave.com", init_timeout=120)

for run_data in runs_data:
    r = wandb.init(
        entity=ENTITY,
        project=PROJECT,
        group=run_data["group"],
        name=run_data["name"],
        config=run_data["config"],
        settings=settings,
        reinit=True
    )
    for h in run_data["history"]:
        wandb.log(h)
    for k, v in run_data["summary"].items():
        r.summary[k] = v
    r.finish()
    print(f"--> Successfully synced: {run_data['name']}")

print(f"\nALL RUNS SYNCED! Live at: https://forge.coreweave.com/wandb/{ENTITY}/{PROJECT}")
