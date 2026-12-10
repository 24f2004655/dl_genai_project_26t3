"""
Sync local RTX 3060 training logs (M5, M6, M7) and the final Top-4 ensemble
summary to CoreWeave Forge W&B (24f2004655-t32026).
"""

import json
import os
import re
from pathlib import Path

os.environ["WANDB_BASE_URL"] = "https://api.forge.coreweave.com"
import wandb

ENTITY = "vaikunth-indian-institute-of-technology-madras"
PROJECT = "24f2004655-t32026"
GROUP = "final_top4"

ROOT = Path(__file__).resolve().parent.parent
LOGS_DIR = ROOT / "evidence" / "logs"
PARAMS_PATH = ROOT / "tuned_params.json"

EPOCH_RE = re.compile(
    r"Epoch\s+(\d+)/(\d+)\s+\((\d+)s\)\s+\|\s+Train:\s+([0-9.]+)\s+\|\s+Val:\s+([0-9.]+|nan)\s+\|\s+"
    r"Comp Score:\s+([0-9.]+)\s+\(FG:\s+([0-9.]+),\s+Empty:\s+([0-9.]+)\)\s+\|\s+LR:\s+([0-9.]+)"
)


def parse_training_log(log_path: Path):
    """Extract per-epoch metrics verbatim from a local training console log."""
    text = log_path.read_text(encoding="utf-8", errors="ignore")
    history = []
    for match in EPOCH_RE.finditer(text):
        ep, _, secs, tr, val, comp, fg, empty, lr = match.groups()
        row = {
            "epoch": int(ep),
            "epoch_time_s": int(secs),
            "train_loss": float(tr),
            "comp_score": float(comp),
            "fg_dice": float(fg),
            "empty_acc": float(empty),
            "fp_score": float(empty),
            "lr": float(lr),
        }
        if val != "nan":
            row["val_loss"] = float(val)
        history.append(row)
    assert len(history) == 30, f"Expected 30 epochs in {log_path}, found {len(history)}"
    return history


def build_runs():
    h5 = parse_training_log(LOGS_DIR / "m5_segformer_mitb4_task-2743.log")
    h6 = parse_training_log(LOGS_DIR / "m6_densenet121_task-2924.log")
    h7 = parse_training_log(LOGS_DIR / "m7_se_resnext50_task-3097.log")

    tuned_params = json.loads(PARAMS_PATH.read_text(encoding="utf-8"))

    return [
        {
            "name": "model5_fpn_mitb4",
            "config": {
                "group": GROUP,
                "model_id": "M5",
                "model_type": "Pretrained",
                "architecture": "FPN",
                "backbone": "mit_b4",
                "params": 62723908,
                "in_channels": 1,
                "input_size": "128x800",
                "batch_size": 8,
                "accum_steps": 2,
                "effective_batch_size": 16,
                "epochs": len(h5),
                "lr": 2.5e-4,
                "min_lr": 1e-6,
                "weight_decay": 1e-4,
                "optimizer": "AdamW",
                "scheduler": "CosineAnnealingLR",
                "loss": "BCE + Soft Dice (Per-Channel)",
                "hardware": "RTX 3060 Laptop (6 GB)",
                "source_log": "evidence/logs/m5_segformer_mitb4_task-2743.log",
            },
            "summary": {
                "best_comp_score": max(r["comp_score"] for r in h5),
                "best_val_score": max(r["comp_score"] for r in h5),
                "peak_fg_dice": max(r["fg_dice"] for r in h5),
                "peak_empty_acc": max(r["empty_acc"] for r in h5),
                "final_val_loss": h5[-1].get("val_loss"),
                "epochs_trained": len(h5),
            },
            "history": h5,
        },
        {
            "name": "model6_unet_densenet121",
            "config": {
                "group": GROUP,
                "model_id": "M6",
                "model_type": "Pretrained",
                "architecture": "Unet",
                "backbone": "densenet121",
                "params": 13601796,
                "in_channels": 1,
                "input_size": "128x800",
                "batch_size": 16,
                "accum_steps": 1,
                "effective_batch_size": 16,
                "epochs": len(h6),
                "lr": 3e-4,
                "min_lr": 1e-6,
                "weight_decay": 1e-4,
                "optimizer": "AdamW",
                "scheduler": "CosineAnnealingLR",
                "loss": "BCE + Soft Dice (Per-Channel)",
                "hardware": "RTX 3060 Laptop (6 GB)",
                "source_log": "evidence/logs/m6_densenet121_task-2924.log",
            },
            "summary": {
                "best_comp_score": max(r["comp_score"] for r in h6),
                "best_val_score": max(r["comp_score"] for r in h6),
                "peak_fg_dice": max(r["fg_dice"] for r in h6),
                "peak_empty_acc": max(r["empty_acc"] for r in h6),
                "final_val_loss": h6[-1].get("val_loss"),
                "epochs_trained": len(h6),
            },
            "history": h6,
        },
        {
            "name": "model7_unet_seresnext50",
            "config": {
                "group": GROUP,
                "model_id": "M7",
                "model_type": "Pretrained",
                "architecture": "Unet",
                "backbone": "se_resnext50_32x4d",
                "params": 34518132,
                "in_channels": 1,
                "input_size": "128x800",
                "batch_size": 16,
                "accum_steps": 1,
                "effective_batch_size": 16,
                "epochs": len(h7),
                "lr": 3e-4,
                "min_lr": 1e-6,
                "weight_decay": 1e-4,
                "optimizer": "AdamW",
                "scheduler": "CosineAnnealingLR",
                "loss": "BCE + Soft Dice (Per-Channel)",
                "hardware": "RTX 3060 Laptop (6 GB)",
                "source_log": "evidence/logs/m7_se_resnext50_task-3097.log",
            },
            "summary": {
                "best_comp_score": max(r["comp_score"] for r in h7),
                "best_val_score": max(r["comp_score"] for r in h7),
                "peak_fg_dice": max(r["fg_dice"] for r in h7),
                "peak_empty_acc": max(r["empty_acc"] for r in h7),
                "final_val_loss": h7[-1].get("val_loss"),
                "epochs_trained": len(h7),
            },
            "history": h7,
        },
        {
            "name": "final_top4_ensemble",
            "config": {
                "group": GROUP,
                "models": ["M3 DeepLabV3Plus(efficientnet-b2)", "M5 FPN(mit_b4)", "M6 Unet(densenet121)", "M7 Unet(se_resnext50_32x4d)"],
                "total_params": 8642934 + 62723908 + 13601796 + 34518132,
                "tta": "4-pass (original, H-flip, V-flip, HV-flip)",
                "blend_weights": {
                    "defect_a": [0.30, 0.20, 0.20, 0.30],
                    "defect_b": [0.15, 0.10, 0.35, 0.40],
                    "defect_c": [0.35, 0.30, 0.10, 0.25],
                    "defect_d": [0.25, 0.40, 0.10, 0.25],
                },
                "conflict_resolver": "argmax across conflicting classes",
                "morphology": {"defect_a": "3x3 ellipse close", "defect_b": "3x3 ellipse close", "defect_c": "3x3 ellipse close", "defect_d": "7x1 rect close"},
                "tuned_params": tuned_params,
            },
            "summary": {
                "val_comp_score_tuned": 0.74979,
                "kaggle_public_lb_local": 0.70889,
                "kaggle_public_lb_final": 0.70910,
                "positive_masks_local": 2851,
                "positive_masks_kaggle": 2852,
            },
            "history": [],
        },
    ]


def main():
    runs_data = build_runs()
    for r in runs_data:
        print(f"Prepared {r['name']}: {len(r['history'])} epochs | summary={r['summary']}")

    wandb.login(host="https://api.forge.coreweave.com")
    settings = wandb.Settings(base_url="https://api.forge.coreweave.com", init_timeout=120)

    for run_data in runs_data:
        r = wandb.init(
            entity=ENTITY,
            project=PROJECT,
            group=GROUP,
            name=run_data["name"],
            config=run_data["config"],
            settings=settings,
            reinit=True,
        )
        for row in run_data["history"]:
            wandb.log(row)
        for k, v in run_data["summary"].items():
            r.summary[k] = v
        r.finish()
        print(f"Synced: {run_data['name']}")


if __name__ == "__main__":
    main()
