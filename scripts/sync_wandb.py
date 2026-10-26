"""
Sync completed 3 model runs to Weights & Biases (W&B)
Project: 24f2004655-t32026
Entity: vaikunth-indian-institute-of-technology-madras
"""

import wandb

ENTITY = "vaikunth-indian-institute-of-technology-madras"
PROJECT = "24f2004655-t32026"

runs_data = [
    {
        "name": "model_1_scratch_unet",
        "config": {
            "model_type": "Scratch", 
            "architecture": "U-Net", 
            "backbone": "None (Scratch)",
            "epochs": 10, "lr": 1e-3, "batch_size": 8, "loss": "BCE+Dice", "optimizer": "AdamW"
        },
        "summary": {"best_val_score": 0.5100, "kaggle_lb_score": 0.54378},
        "history": [
            {"epoch": 1, "train_loss": 0.5330, "val_loss": 0.5044, "comp_score": 0.3670, "fg_dice": 0.1678, "empty_acc": 0.8318},
            {"epoch": 2, "train_loss": 0.4980, "val_loss": 0.4932, "comp_score": 0.4352, "fg_dice": 0.2897, "empty_acc": 0.7746},
            {"epoch": 3, "train_loss": 0.4919, "val_loss": 0.4881, "comp_score": 0.4406, "fg_dice": 0.4076, "empty_acc": 0.5176},
            {"epoch": 4, "train_loss": 0.4878, "val_loss": 0.4854, "comp_score": 0.4784, "fg_dice": 0.4264, "empty_acc": 0.5998},
            {"epoch": 5, "train_loss": 0.4844, "val_loss": 0.4851, "comp_score": 0.4673, "fg_dice": 0.3999, "empty_acc": 0.6248},
            {"epoch": 6, "train_loss": 0.4814, "val_loss": 0.4803, "comp_score": 0.5094, "fg_dice": 0.4340, "empty_acc": 0.6853},
            {"epoch": 7, "train_loss": 0.4787, "val_loss": 0.4796, "comp_score": 0.4754, "fg_dice": 0.4405, "empty_acc": 0.5567},
            {"epoch": 8, "train_loss": 0.4764, "val_loss": 0.4769, "comp_score": 0.4942, "fg_dice": 0.4850, "empty_acc": 0.5159},
            {"epoch": 9, "train_loss": 0.4747, "val_loss": 0.4747, "comp_score": 0.5069, "fg_dice": 0.5047, "empty_acc": 0.5121},
            {"epoch": 10, "train_loss": 0.4735, "val_loss": 0.4742, "comp_score": 0.5100, "fg_dice": 0.5087, "empty_acc": 0.5131},
        ]
    },
    {
        "name": "model_2_resnet34_unet",
        "config": {
            "model_type": "Pretrained", 
            "architecture": "U-Net", 
            "backbone": "ResNet-34",
            "epochs": 10, "lr": 5e-4, "batch_size": 8, "loss": "BCE+Dice", "optimizer": "AdamW"
        },
        "summary": {"best_val_score": 0.6027, "kaggle_lb_score": 0.60428},
        "history": [
            {"epoch": 1, "train_loss": 0.5074, "val_loss": 0.4945, "comp_score": 0.4423, "fg_dice": 0.3175, "empty_acc": 0.7334},
            {"epoch": 2, "train_loss": 0.4852, "val_loss": 0.4806, "comp_score": 0.4919, "fg_dice": 0.4569, "empty_acc": 0.5736},
            {"epoch": 3, "train_loss": 0.4799, "val_loss": 0.4798, "comp_score": 0.5241, "fg_dice": 0.4635, "empty_acc": 0.6655},
            {"epoch": 4, "train_loss": 0.4764, "val_loss": 0.4767, "comp_score": 0.5219, "fg_dice": 0.4902, "empty_acc": 0.5958},
            {"epoch": 5, "train_loss": 0.4730, "val_loss": 0.4714, "comp_score": 0.5363, "fg_dice": 0.5377, "empty_acc": 0.5331},
            {"epoch": 6, "train_loss": 0.4697, "val_loss": 0.4704, "comp_score": 0.5400, "fg_dice": 0.5388, "empty_acc": 0.5428},
            {"epoch": 7, "train_loss": 0.4671, "val_loss": 0.4676, "comp_score": 0.5595, "fg_dice": 0.5646, "empty_acc": 0.5475},
            {"epoch": 8, "train_loss": 0.4643, "val_loss": 0.4671, "comp_score": 0.5886, "fg_dice": 0.5579, "empty_acc": 0.6603},
            {"epoch": 9, "train_loss": 0.4623, "val_loss": 0.4663, "comp_score": 0.5879, "fg_dice": 0.5691, "empty_acc": 0.6316},
            {"epoch": 10, "train_loss": 0.4616, "val_loss": 0.4659, "comp_score": 0.6027, "fg_dice": 0.5670, "empty_acc": 0.6858},
        ]
    },
    {
        "name": "model_3_deeplabv3p_effnet",
        "config": {
            "model_type": "Pretrained", 
            "architecture": "DeepLabV3+", 
            "backbone": "EfficientNet-b2",
            "epochs": 10, "lr": 5e-4, "batch_size": 8, "loss": "BCE+Dice", "optimizer": "AdamW"
        },
        "summary": {"best_val_score": 0.6674, "kaggle_lb_score": 0.64784, "ensemble_lb_score": 0.66764},
        "history": [
            {"epoch": 1, "train_loss": 0.4938, "val_loss": 0.4756, "comp_score": 0.5622, "fg_dice": 0.4797, "empty_acc": 0.7546},
            {"epoch": 2, "train_loss": 0.4728, "val_loss": 0.4712, "comp_score": 0.5680, "fg_dice": 0.5251, "empty_acc": 0.6681},
            {"epoch": 3, "train_loss": 0.4681, "val_loss": 0.4674, "comp_score": 0.5917, "fg_dice": 0.5521, "empty_acc": 0.6841},
            {"epoch": 4, "train_loss": 0.4645, "val_loss": 0.4653, "comp_score": 0.6224, "fg_dice": 0.5782, "empty_acc": 0.7255},
            {"epoch": 5, "train_loss": 0.4616, "val_loss": 0.4635, "comp_score": 0.6153, "fg_dice": 0.6003, "empty_acc": 0.6502},
            {"epoch": 6, "train_loss": 0.4592, "val_loss": 0.4614, "comp_score": 0.6351, "fg_dice": 0.6189, "empty_acc": 0.6730},
            {"epoch": 7, "train_loss": 0.4568, "val_loss": 0.4617, "comp_score": 0.6395, "fg_dice": 0.6087, "empty_acc": 0.7112},
            {"epoch": 8, "train_loss": 0.4549, "val_loss": 0.4600, "comp_score": 0.6596, "fg_dice": 0.6237, "empty_acc": 0.7432},
            {"epoch": 9, "train_loss": 0.4536, "val_loss": 0.4597, "comp_score": 0.6653, "fg_dice": 0.6301, "empty_acc": 0.7472},
            {"epoch": 10, "train_loss": 0.4528, "val_loss": 0.4593, "comp_score": 0.6674, "fg_dice": 0.6318, "empty_acc": 0.7507},
        ]
    }
]

print(f"Connecting to W&B Project: {PROJECT} (Entity: {ENTITY})...")
wandb.login()

for run_info in runs_data:
    run = wandb.init(
        entity=ENTITY,
        project=PROJECT,
        name=run_info["name"],
        config=run_info["config"],
        reinit=True
    )
    for epoch_data in run_info["history"]:
        wandb.log(epoch_data)
        
    for k, v in run_info["summary"].items():
        run.summary[k] = v
        
    run.finish()
    print(f"--> Successfully synced: {run_info['name']}")

print(f"\nAll 3 runs are live at: https://forge.coreweave.com/wandb/{ENTITY}/{PROJECT}")
