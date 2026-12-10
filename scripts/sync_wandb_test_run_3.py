"""
Sync test_run_3 completed 30-epoch runs to Weights & Biases (W&B)
Project: 24f2004655-t32026
Entity: vaikunth-indian-institute-of-technology-madras
Host: https://forge.coreweave.com
"""

import os
import wandb

# Ensure CoreWeave endpoint is used
os.environ["WANDB_BASE_URL"] = "https://api.forge.coreweave.com"

ENTITY = "vaikunth-indian-institute-of-technology-madras"
PROJECT = "24f2004655-t32026"
GROUP = "test_run_3"

# Login
try:
    wandb.login(host="https://api.forge.coreweave.com")
except Exception:
    wandb.login()

runs_data = [
    {
        "name": "test_run_3_model1_scratch_unet",
        "group": GROUP,
        "config": {
            "run": "test_run_3",
            "architecture": "Scratch U-Net",
            "backbone": "None (Scratch 4-Stage)",
            "in_channels": 1,
            "batch_size": 16,
            "epochs": 30,
            "lr": 1e-3,
            "loss": "BCE + Soft Dice",
            "optimizer": "AdamW"
        },
        "summary": {
            "best_val_score": 0.6259,
            "epochs_trained": 30
        },
        "history": [
          {
                    "epoch": 1,
                    "train_loss": 0.5576,
                    "val_loss": 0.5073,
                    "comp_score": 0.3593,
                    "fg_dice": 0.1484
          },
          {
                    "epoch": 2,
                    "train_loss": 0.5,
                    "val_loss": 0.4965,
                    "comp_score": 0.4293,
                    "fg_dice": 0.2672
          },
          {
                    "epoch": 3,
                    "train_loss": 0.4914,
                    "val_loss": 0.4874,
                    "comp_score": 0.4852,
                    "fg_dice": 0.3862
          },
          {
                    "epoch": 4,
                    "train_loss": 0.4871,
                    "val_loss": 0.486,
                    "comp_score": 0.4592,
                    "fg_dice": 0.3787
          },
          {
                    "epoch": 5,
                    "train_loss": 0.4839,
                    "val_loss": 0.4844,
                    "comp_score": 0.4163,
                    "fg_dice": 0.4545
          },
          {
                    "epoch": 6,
                    "train_loss": 0.4817,
                    "val_loss": 0.4811,
                    "comp_score": 0.5012,
                    "fg_dice": 0.4574
          },
          {
                    "epoch": 7,
                    "train_loss": 0.4798,
                    "val_loss": 0.4813,
                    "comp_score": 0.4812,
                    "fg_dice": 0.429
          },
          {
                    "epoch": 8,
                    "train_loss": 0.4781,
                    "val_loss": 0.4799,
                    "comp_score": 0.4685,
                    "fg_dice": 0.494
          },
          {
                    "epoch": 9,
                    "train_loss": 0.4763,
                    "val_loss": 0.4739,
                    "comp_score": 0.5112,
                    "fg_dice": 0.5157
          },
          {
                    "epoch": 10,
                    "train_loss": 0.4746,
                    "val_loss": 0.4738,
                    "comp_score": 0.5199,
                    "fg_dice": 0.51
          },
          {
                    "epoch": 11,
                    "train_loss": 0.4733,
                    "val_loss": 0.4723,
                    "comp_score": 0.5465,
                    "fg_dice": 0.5281
          },
          {
                    "epoch": 12,
                    "train_loss": 0.4719,
                    "val_loss": 0.4714,
                    "comp_score": 0.558,
                    "fg_dice": 0.5284
          },
          {
                    "epoch": 13,
                    "train_loss": 0.4708,
                    "val_loss": 0.473,
                    "comp_score": 0.5643,
                    "fg_dice": 0.5176
          },
          {
                    "epoch": 14,
                    "train_loss": 0.4697,
                    "val_loss": 0.472,
                    "comp_score": 0.561,
                    "fg_dice": 0.5153
          },
          {
                    "epoch": 15,
                    "train_loss": 0.4682,
                    "val_loss": 0.4687,
                    "comp_score": 0.5743,
                    "fg_dice": 0.5526
          },
          {
                    "epoch": 16,
                    "train_loss": 0.4674,
                    "val_loss": 0.4682,
                    "comp_score": 0.5808,
                    "fg_dice": 0.5505
          },
          {
                    "epoch": 17,
                    "train_loss": 0.4663,
                    "val_loss": 0.4671,
                    "comp_score": 0.5869,
                    "fg_dice": 0.5658
          },
          {
                    "epoch": 18,
                    "train_loss": 0.4654,
                    "val_loss": 0.4669,
                    "comp_score": 0.5918,
                    "fg_dice": 0.5765
          },
          {
                    "epoch": 19,
                    "train_loss": 0.4645,
                    "val_loss": 0.4683,
                    "comp_score": 0.5939,
                    "fg_dice": 0.56
          },
          {
                    "epoch": 20,
                    "train_loss": 0.4635,
                    "val_loss": 0.4667,
                    "comp_score": 0.6039,
                    "fg_dice": 0.5753
          },
          {
                    "epoch": 21,
                    "train_loss": 0.4631,
                    "val_loss": 0.4661,
                    "comp_score": 0.6016,
                    "fg_dice": 0.5711
          },
          {
                    "epoch": 22,
                    "train_loss": 0.4622,
                    "val_loss": 0.4646,
                    "comp_score": 0.623,
                    "fg_dice": 0.5872
          },
          {
                    "epoch": 23,
                    "train_loss": 0.4617,
                    "val_loss": 0.4649,
                    "comp_score": 0.6097,
                    "fg_dice": 0.5895
          },
          {
                    "epoch": 24,
                    "train_loss": 0.4609,
                    "val_loss": 0.4643,
                    "comp_score": 0.614,
                    "fg_dice": 0.5908
          },
          {
                    "epoch": 25,
                    "train_loss": 0.4601,
                    "val_loss": 0.4643,
                    "comp_score": 0.617,
                    "fg_dice": 0.5884
          },
          {
                    "epoch": 26,
                    "train_loss": 0.4599,
                    "val_loss": 0.4641,
                    "comp_score": 0.6131,
                    "fg_dice": 0.5937
          },
          {
                    "epoch": 27,
                    "train_loss": 0.4594,
                    "val_loss": 0.464,
                    "comp_score": 0.6204,
                    "fg_dice": 0.5945
          },
          {
                    "epoch": 28,
                    "train_loss": 0.4591,
                    "val_loss": 0.4639,
                    "comp_score": 0.6248,
                    "fg_dice": 0.5919
          },
          {
                    "epoch": 29,
                    "train_loss": 0.459,
                    "val_loss": 0.4638,
                    "comp_score": 0.6228,
                    "fg_dice": 0.5935
          },
          {
                    "epoch": 30,
                    "train_loss": 0.4591,
                    "val_loss": 0.4642,
                    "comp_score": 0.6259,
                    "fg_dice": 0.5851
          }
]
    },
    {
        "name": "test_run_3_model2_resnet34_1ch",
        "group": GROUP,
        "config": {
            "run": "test_run_3",
            "architecture": "U-Net",
            "backbone": "ResNet-34 (ImageNet)",
            "in_channels": 1,
            "batch_size": 16,
            "epochs": 30,
            "lr": 5e-4,
            "loss": "BCE + Soft Dice",
            "optimizer": "AdamW"
        },
        "summary": {
            "best_val_score": 0.6692,
            "epochs_trained": 30
        },
        "history": [
          {
                    "epoch": 1,
                    "train_loss": 0.5146,
                    "val_loss": 0.488,
                    "comp_score": 0.4933,
                    "fg_dice": 0.3627
          },
          {
                    "epoch": 2,
                    "train_loss": 0.4837,
                    "val_loss": 0.4857,
                    "comp_score": 0.4873,
                    "fg_dice": 0.4453
          },
          {
                    "epoch": 3,
                    "train_loss": 0.4786,
                    "val_loss": 0.4769,
                    "comp_score": 0.5196,
                    "fg_dice": 0.4847
          },
          {
                    "epoch": 4,
                    "train_loss": 0.4755,
                    "val_loss": 0.4743,
                    "comp_score": 0.5055,
                    "fg_dice": 0.5069
          },
          {
                    "epoch": 5,
                    "train_loss": 0.4732,
                    "val_loss": 0.4728,
                    "comp_score": 0.5512,
                    "fg_dice": 0.5133
          },
          {
                    "epoch": 6,
                    "train_loss": 0.4715,
                    "val_loss": 0.4712,
                    "comp_score": 0.5631,
                    "fg_dice": 0.5369
          },
          {
                    "epoch": 7,
                    "train_loss": 0.4694,
                    "val_loss": 0.4711,
                    "comp_score": 0.537,
                    "fg_dice": 0.5333
          },
          {
                    "epoch": 8,
                    "train_loss": 0.4681,
                    "val_loss": 0.4675,
                    "comp_score": 0.5731,
                    "fg_dice": 0.5655
          },
          {
                    "epoch": 9,
                    "train_loss": 0.4667,
                    "val_loss": 0.4683,
                    "comp_score": 0.5886,
                    "fg_dice": 0.5573
          },
          {
                    "epoch": 10,
                    "train_loss": 0.4652,
                    "val_loss": 0.4681,
                    "comp_score": 0.5967,
                    "fg_dice": 0.5446
          },
          {
                    "epoch": 11,
                    "train_loss": 0.464,
                    "val_loss": 0.4668,
                    "comp_score": 0.5821,
                    "fg_dice": 0.5659
          },
          {
                    "epoch": 12,
                    "train_loss": 0.4628,
                    "val_loss": 0.4668,
                    "comp_score": 0.5944,
                    "fg_dice": 0.5597
          },
          {
                    "epoch": 13,
                    "train_loss": 0.4614,
                    "val_loss": 0.4677,
                    "comp_score": 0.617,
                    "fg_dice": 0.5802
          },
          {
                    "epoch": 14,
                    "train_loss": 0.4604,
                    "val_loss": 0.4649,
                    "comp_score": 0.6191,
                    "fg_dice": 0.5795
          },
          {
                    "epoch": 15,
                    "train_loss": 0.4591,
                    "val_loss": 0.4654,
                    "comp_score": 0.6219,
                    "fg_dice": 0.5778
          },
          {
                    "epoch": 16,
                    "train_loss": 0.4584,
                    "val_loss": 0.465,
                    "comp_score": 0.639,
                    "fg_dice": 0.5762
          },
          {
                    "epoch": 17,
                    "train_loss": 0.4573,
                    "val_loss": 0.4644,
                    "comp_score": 0.6275,
                    "fg_dice": 0.5863
          },
          {
                    "epoch": 18,
                    "train_loss": 0.4563,
                    "val_loss": 0.4628,
                    "comp_score": 0.647,
                    "fg_dice": 0.5965
          },
          {
                    "epoch": 19,
                    "train_loss": 0.4551,
                    "val_loss": 0.463,
                    "comp_score": 0.6454,
                    "fg_dice": 0.5892
          },
          {
                    "epoch": 20,
                    "train_loss": 0.4543,
                    "val_loss": 0.4624,
                    "comp_score": 0.6389,
                    "fg_dice": 0.5982
          },
          {
                    "epoch": 21,
                    "train_loss": 0.4535,
                    "val_loss": 0.4621,
                    "comp_score": 0.6443,
                    "fg_dice": 0.6017
          },
          {
                    "epoch": 22,
                    "train_loss": 0.4527,
                    "val_loss": 0.4626,
                    "comp_score": 0.6542,
                    "fg_dice": 0.5988
          },
          {
                    "epoch": 23,
                    "train_loss": 0.4519,
                    "val_loss": 0.4619,
                    "comp_score": 0.6585,
                    "fg_dice": 0.6037
          },
          {
                    "epoch": 24,
                    "train_loss": 0.4515,
                    "val_loss": 0.4619,
                    "comp_score": 0.6591,
                    "fg_dice": 0.6056
          },
          {
                    "epoch": 25,
                    "train_loss": 0.451,
                    "val_loss": 0.4618,
                    "comp_score": 0.6661,
                    "fg_dice": 0.6054
          },
          {
                    "epoch": 26,
                    "train_loss": 0.4505,
                    "val_loss": 0.4619,
                    "comp_score": 0.6652,
                    "fg_dice": 0.6
          },
          {
                    "epoch": 27,
                    "train_loss": 0.4502,
                    "val_loss": 0.4615,
                    "comp_score": 0.6644,
                    "fg_dice": 0.6072
          },
          {
                    "epoch": 28,
                    "train_loss": 0.4499,
                    "val_loss": 0.4615,
                    "comp_score": 0.6673,
                    "fg_dice": 0.605
          },
          {
                    "epoch": 29,
                    "train_loss": 0.4496,
                    "val_loss": 0.4613,
                    "comp_score": 0.6692,
                    "fg_dice": 0.6077
          },
          {
                    "epoch": 30,
                    "train_loss": 0.4499,
                    "val_loss": 0.4615,
                    "comp_score": 0.6664,
                    "fg_dice": 0.6071
          }
]
    },
    {
        "name": "test_run_3_model3_deeplabv3p_1ch",
        "group": GROUP,
        "config": {
            "run": "test_run_3",
            "architecture": "DeepLabV3+",
            "backbone": "EfficientNet-b2 (ImageNet)",
            "in_channels": 1,
            "batch_size": 16,
            "epochs": 30,
            "lr": 5e-4,
            "loss": "BCE + Soft Dice",
            "optimizer": "AdamW"
        },
        "summary": {
            "best_val_score": 0.6932,
            "epochs_trained": 30
        },
        "history": [
          {
                    "epoch": 1,
                    "train_loss": 0.506,
                    "val_loss": 0.4755,
                    "comp_score": 0.575,
                    "fg_dice": 0.4741
          },
          {
                    "epoch": 2,
                    "train_loss": 0.4728,
                    "val_loss": 0.4708,
                    "comp_score": 0.577,
                    "fg_dice": 0.5402
          },
          {
                    "epoch": 3,
                    "train_loss": 0.4672,
                    "val_loss": 0.4683,
                    "comp_score": 0.5789,
                    "fg_dice": 0.5568
          },
          {
                    "epoch": 4,
                    "train_loss": 0.4638,
                    "val_loss": 0.4649,
                    "comp_score": 0.6016,
                    "fg_dice": 0.5864
          },
          {
                    "epoch": 5,
                    "train_loss": 0.4616,
                    "val_loss": 0.4638,
                    "comp_score": 0.597,
                    "fg_dice": 0.598
          },
          {
                    "epoch": 6,
                    "train_loss": 0.46,
                    "val_loss": 0.4628,
                    "comp_score": 0.6195,
                    "fg_dice": 0.6011
          },
          {
                    "epoch": 7,
                    "train_loss": 0.4581,
                    "val_loss": 0.4627,
                    "comp_score": 0.632,
                    "fg_dice": 0.611
          },
          {
                    "epoch": 8,
                    "train_loss": 0.4568,
                    "val_loss": 0.4618,
                    "comp_score": 0.6489,
                    "fg_dice": 0.6096
          },
          {
                    "epoch": 9,
                    "train_loss": 0.4557,
                    "val_loss": 0.4605,
                    "comp_score": 0.6545,
                    "fg_dice": 0.6178
          },
          {
                    "epoch": 10,
                    "train_loss": 0.4549,
                    "val_loss": 0.4614,
                    "comp_score": 0.651,
                    "fg_dice": 0.6163
          },
          {
                    "epoch": 11,
                    "train_loss": 0.4534,
                    "val_loss": 0.4606,
                    "comp_score": 0.6433,
                    "fg_dice": 0.6268
          },
          {
                    "epoch": 12,
                    "train_loss": 0.4521,
                    "val_loss": 0.46,
                    "comp_score": 0.668,
                    "fg_dice": 0.6215
          },
          {
                    "epoch": 13,
                    "train_loss": 0.4514,
                    "val_loss": 0.4594,
                    "comp_score": 0.669,
                    "fg_dice": 0.6337
          },
          {
                    "epoch": 14,
                    "train_loss": 0.4502,
                    "val_loss": 0.4595,
                    "comp_score": 0.665,
                    "fg_dice": 0.6291
          },
          {
                    "epoch": 15,
                    "train_loss": 0.4497,
                    "val_loss": 0.4589,
                    "comp_score": 0.6763,
                    "fg_dice": 0.6333
          },
          {
                    "epoch": 16,
                    "train_loss": 0.4484,
                    "val_loss": 0.4591,
                    "comp_score": 0.6866,
                    "fg_dice": 0.6323
          },
          {
                    "epoch": 17,
                    "train_loss": 0.4479,
                    "val_loss": 0.4591,
                    "comp_score": 0.6798,
                    "fg_dice": 0.6328
          },
          {
                    "epoch": 18,
                    "train_loss": 0.4469,
                    "val_loss": 0.4588,
                    "comp_score": 0.6795,
                    "fg_dice": 0.6356
          },
          {
                    "epoch": 19,
                    "train_loss": 0.4462,
                    "val_loss": 0.4592,
                    "comp_score": 0.6811,
                    "fg_dice": 0.6262
          },
          {
                    "epoch": 20,
                    "train_loss": 0.4453,
                    "val_loss": 0.4592,
                    "comp_score": 0.687,
                    "fg_dice": 0.6284
          },
          {
                    "epoch": 21,
                    "train_loss": 0.4449,
                    "val_loss": 0.4593,
                    "comp_score": 0.6836,
                    "fg_dice": 0.6269
          },
          {
                    "epoch": 22,
                    "train_loss": 0.4442,
                    "val_loss": 0.4587,
                    "comp_score": 0.6892,
                    "fg_dice": 0.6334
          },
          {
                    "epoch": 23,
                    "train_loss": 0.4437,
                    "val_loss": 0.4588,
                    "comp_score": 0.6914,
                    "fg_dice": 0.6301
          },
          {
                    "epoch": 24,
                    "train_loss": 0.4435,
                    "val_loss": 0.4584,
                    "comp_score": 0.6932,
                    "fg_dice": 0.6356
          },
          {
                    "epoch": 25,
                    "train_loss": 0.4431,
                    "val_loss": 0.4587,
                    "comp_score": 0.6917,
                    "fg_dice": 0.6317
          },
          {
                    "epoch": 26,
                    "train_loss": 0.4428,
                    "val_loss": 0.4589,
                    "comp_score": 0.6916,
                    "fg_dice": 0.631
          },
          {
                    "epoch": 27,
                    "train_loss": 0.4425,
                    "val_loss": 0.4588,
                    "comp_score": 0.6925,
                    "fg_dice": 0.6301
          },
          {
                    "epoch": 28,
                    "train_loss": 0.4423,
                    "val_loss": 0.4589,
                    "comp_score": 0.6913,
                    "fg_dice": 0.6299
          },
          {
                    "epoch": 29,
                    "train_loss": 0.4423,
                    "val_loss": 0.4589,
                    "comp_score": 0.6923,
                    "fg_dice": 0.6285
          },
          {
                    "epoch": 30,
                    "train_loss": 0.4422,
                    "val_loss": 0.4589,
                    "comp_score": 0.6923,
                    "fg_dice": 0.628
          }
]
    },
    {
        "name": "test_run_3_ensemble_tta_postprocess",
        "group": GROUP,
        "config": {
            "run": "test_run_3",
            "method": "Blended Multi-Paradigm Ensemble (0.45 M2 + 0.55 M3)",
            "tta": "Horizontal Flip Average",
            "post_processing": "Per-Defect Thresholds & Minimum Area Filtering",
            "epochs": 30
        },
        "summary": {
            "kaggle_public_lb": 0.69369,
            "status": "Passed 0.65 Cutoff"
        },
        "history": []
    }
]

print("Syncing test_run_3 runs to W&B (Group: test_run_3)...")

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

print(f"\nTest Run 3 is now live on CoreWeave: https://forge.coreweave.com/wandb/{ENTITY}/{PROJECT}")
