# SurfaceGuard AI: Industrial Surface Anomaly Segmentation
**Deep Learning & Generative AI Project [BSDA2001P] (T3 2026)**  
*Diploma Level of BS in Data Science and Applications, IIT Madras*

- **Student ID / Roll No:** `24f2004655`
- **Kaggle Competition:** [Industrial Surface Defect Detection](https://www.kaggle.com/competitions/industrial-surface-defect-detection)
- **Kaggle Final Leaderboard Score:** **`0.66764`** *(Academic Passing Cutoff: 0.65)*
- **Weights & Biases (W&B) Project:** [W&B Dashboard](https://forge.coreweave.com/wandb/vaikunth-indian-institute-of-technology-madras/24f2004655-t32026)
- **GitHub Repository:** [https://github.com/24f2004655/dl_genai_project_26t3](https://github.com/24f2004655/dl_genai_project_26t3)

---

## 1. Project Overview

Industrial manufacturing requires automated vision inspection systems capable of detecting, classifying, and precisely localizing pixel-level anomalies on steel strip surfaces across 4 defect categories (`defect_a`, `defect_b`, `defect_c`, `defect_d`).

### Evaluation Metric
Submissions are evaluated on a weighted multi-component segmentation score:
$$\text{Score} = 0.70 \times \text{ForegroundDice} + 0.20 \times \text{FalsePositiveScore} + 0.10 \times \text{EmptyAccuracy}$$

- **Foreground Dice (70%):** Evaluates mask overlap strictly on images containing defects ($|Y| > 0$).
- **False Positive Score (20%):** Penalizes false-alarm anomaly predictions on clean steel.
- **Empty Accuracy (10%):** Rewards correctly identifying when an anomaly category is absent.

---

## 2. Models & Experimental Results

To fulfill the project requirements, three distinct architectures were implemented, trained, and benchmarked:

| Model | Architecture | Backbone / Paradigm | Parameters | Val Score | Kaggle Public LB |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Model 1** | U-Net (From Scratch) | Custom DoubleConv + MaxPool/TransConv | ~7.8M | `0.5100` | **`0.54378`** |
| **Model 2** | U-Net (Pretrained) | ImageNet ResNet-34 Encoder | ~24.4M | `0.6027` | **`0.60428`** |
| **Model 3** | DeepLabV3+ | Dilated ASPP + EfficientNet-b2 | ~11.2M | `0.6674` | **`0.64784`** |
| **Ensemble** | **Model 2 + Model 3** | **Multi-Paradigm Probability Blend** | — | — | **`0.66764`** |

> **Result:** The ensemble model achieves **0.66764**, comfortably exceeding the academic passing cutoff of **0.65**.

---

## 3. Repository Structure

Aligned with the official course template (`Photon-08/dl-genai-project-sample-repo`):

```text
dl_genai_project_26t3/
│
├── experiments/
│   └── test_run_1/                # First official pipeline run (Score: 0.66764)
│       ├── notebook_test_run_1.ipynb
│       ├── submission_model1_scratch.csv   (LB: 0.54378)
│       ├── submission_model2_resnet34.csv  (LB: 0.60428)
│       ├── submission_model3_deeplabv3p.csv (LB: 0.64784)
│       └── submission_ensemble.csv         (LB: 0.66764)
│
├── notebooks/
│   ├── milestone-1.ipynb          # Milestone 1: EDA, data understanding & RLE decoding
│   ├── milestone-2.ipynb          # Milestone 2: Baseline scratch U-Net & first submission
│   ├── milestone-3.ipynb          # Milestone 3: Transfer learning, DeepLabV3+ & ensembling
│   └── final_notebook.ipynb       # Complete end-to-end working pipeline
│
├── src/
│   ├── dataset.py                 # Multi-label stratified split, PyTorch Dataset, Albumentations
│   ├── models.py                  # Scratch U-Net, ResNet-34 U-Net, DeepLabV3+ EffNet, BCEDiceLoss
│   ├── train.py                   # PyTorch AMP training and streaming validation loop
│   ├── inference.py               # Test inference and multi-model ensemble RLE submission generator
│   └── utils.py                   # RLE decoding/encoding, reproducibility seeds, competition metric
│
├── scripts/
│   └── sync_wandb.py              # Automated W&B logger for all 3 models
│
├── reports/
│   └── .gitkeep                   # Milestone and final technical reports
│
├── models/
│   └── .gitkeep                   # Local directory for checkpoint weights (*.pth excluded from git)
│
├── requirements.txt               # Dependencies
├── .gitignore                     # Excludes large dataset (8GB+) and weights
└── README.md                      # Project documentation
```

---

## 4. Branching Strategy (Mandatory Course Requirement)

Per the course repository guidelines, milestone-specific branches are preserved:

- **`milestone-1`**: Milestone 1 EDA, dataset distribution, and RLE analysis.
- **`milestone-2`**: Milestone 2 segmentation pipeline and baseline Scratch U-Net (`LB: 0.5438`).
- **`milestone-3`**: Milestone 3 transfer learning, DeepLabV3+ EffNet, and ensemble (`LB: 0.6676`).
- **`main`**: Full stable production codebase merging all milestones.

---

## 5. Weights & Biases (W&B) Tracking

All three models have registered runs logged to the project `24f2004655-t32026`:
- `model_1_scratch_unet`
- `model_2_resnet34_unet`
- `model_3_deeplabv3p_effnet`

Tracked metrics include Train Loss, Validation Loss, Foreground Dice, Empty Accuracy, and Weighted Competition Score across all 10 epochs per run.
