"""
Log a saved per-epoch training CSV to CoreWeave Forge W&B (24f2004655-t32026)
without inventing fields or modifying existing runs.
"""

import csv
import os
from pathlib import Path

os.environ["WANDB_BASE_URL"] = "https://api.forge.coreweave.com"
import wandb

ENTITY = "vaikunth-indian-institute-of-technology-madras"
PROJECT = "24f2004655-t32026"
RUN_NAME = "model4_fpn_mitb2_kaggle"
GROUP = "m4_experiment"

ROOT = Path(__file__).resolve().parent.parent
CSV_PATH = ROOT / "logs" / "m4_mitb2_kaggle.csv"

RUN_NOTES = (
    "Imported on Dec 9, 2026 from the printed training log of Kaggle notebook "
    "notebookb1847098b5 (SegFormer mit_b2, batch 16, 30 epochs). "
    "The model was trained earlier without W&B logging. Values are copied "
    "exactly as printed; nothing was re-run or changed. M4 was an intermediate "
    "experiment replaced by M5 (mit_b4) and is not part of either submission."
)


def load_csv_history(csv_path: Path):
    rows = []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append({
                "epoch": int(r["epoch"]),
                "train_loss": float(r["train_loss"]),
                "val_loss": float(r["val_loss"]),
                "comp_score": float(r["comp_score"]),
                "fg_dice": float(r["fg_dice"]),
                "empty_acc": float(r["empty_acc"]),
            })
    assert len(rows) == 30, f"Expected 30 rows, got {len(rows)}"
    return rows


def main():
    history = load_csv_history(CSV_PATH)
    best_comp = max(r["comp_score"] for r in history)
    config = {
        "model_id": "M4",
        "model_type": "Pretrained",
        "arch": "FPN(mit_b2)",
        "backbone": "mit_b2",
        "params": 26077508,
        "in_channels": 1,
        "input_size": "128x800",
        "seed": 42,
        "batch_size": 16,
        "epochs": len(history),
        "hardware": "Kaggle Tesla T4",
        "source_notebook": "notebookb1847098b5.ipynb",
        "source_csv": "logs/m4_mitb2_kaggle.csv",
    }

    wandb.login(host="https://api.forge.coreweave.com")
    settings = wandb.Settings(base_url="https://api.forge.coreweave.com", init_timeout=120)
    run = wandb.init(
        entity=ENTITY,
        project=PROJECT,
        group=GROUP,
        name=RUN_NAME,
        tags=["kaggle-t4", "imported-from-csv"],
        notes=RUN_NOTES,
        config=config,
        settings=settings,
        reinit=True,
    )
    for row in history:
        run.log(row, step=row["epoch"])
    run.summary["best_comp_score"] = best_comp
    run.summary["best_val_score"] = best_comp
    run.summary["peak_fg_dice"] = max(r["fg_dice"] for r in history)
    run.summary["peak_empty_acc"] = max(r["empty_acc"] for r in history)
    run.summary["final_val_loss"] = history[-1]["val_loss"]
    run.summary["epochs_trained"] = len(history)
    run_id = run.id
    run.finish()
    print(f"Uploaded W&B run: {run_id} ({RUN_NAME}) | best_comp_score={best_comp:.5f} | epochs={len(history)}")


if __name__ == "__main__":
    main()
