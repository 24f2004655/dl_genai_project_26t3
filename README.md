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

To fulfill the project requirements, multiple distinct architectures and input representations were benchmarked across two primary experiment runs:

### Experiment Run 1 (`test_run_1`) — 3-Channel RGB Baseline
| Model | Architecture | Backbone / Paradigm | Parameters | Val Score | Kaggle Public LB |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Model 1** | U-Net (From Scratch) | Custom DoubleConv + MaxPool/TransConv | ~7.8M | `0.5100` | **`0.54378`** |
| **Model 2** | U-Net (Pretrained) | ImageNet ResNet-34 Encoder | ~24.4M | `0.6027` | **`0.60428`** |
| **Model 3** | DeepLabV3+ | Dilated ASPP + EfficientNet-b2 | ~11.2M | `0.6674` | **`0.64784`** |
| **Ensemble** | **Model 2 + Model 3** | **Multi-Paradigm Probability Blend** | — | — | **`0.66764`** |

### Experiment Run 2 (`test_run_2`) — 1-Channel Grayscale Adaptation
| Model | Architecture | Backbone / Paradigm | Parameters | Val Score | Kaggle Public LB |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Model 2 (1-Ch)** | U-Net (Pretrained) | 1-Channel ResNet-34 Encoder | ~24.4M | `0.6097` | **`0.59960`** |
| **Model 3 (1-Ch)** | DeepLabV3+ | 1-Channel EfficientNet-b2 | ~11.2M | `0.6700` | — |
| **Ensemble (1-Ch)**| **Model 2 + Model 3** | **1-Channel Blended Ensemble** | — | — | **`0.66663`** |

### Experiment Run 3 (`test_run_3`) — Post-Processing & Test-Time Augmentation
| Model | Architecture | Backbone / Paradigm | Post-Processing | Kaggle Public LB |
| :--- | :--- | :--- | :--- | :--- |
| **Ensemble + TTA** | **Model 2 + Model 3** | **1-Ch Blend (ResNet-34 + DeepLab)** | **Horizontal Flip TTA + Per-Defect Thresholds** | **`0.67119`** |

> **Result:** All ensemble pipelines comfortably exceed the academic passing cutoff of **0.65**. The 1-channel pipeline reduced memory by **66.7%**, while TTA and threshold tuning pushed the score to **0.67119**.

---

## 3. Repository Structure

```text
dl_genai_project_26t3/
│
├── experiments/
│   ├── test_run_1/                     # 3-Channel RGB Baseline (Score: 0.66764)
│   │   ├── notebook_test_run_1.ipynb   # Complete Kaggle notebook with all outputs
│   │   ├── submission_model1_scratch.csv   (LB: 0.54378)
│   │   ├── submission_model2_resnet34.csv  (LB: 0.60428)
│   │   ├── submission_model3_deeplabv3p.csv (LB: 0.64784)
│   │   └── submission_ensemble.csv         (LB: 0.66764)
│   │
│   ├── test_run_2/                     # 1-Channel Grayscale Adaptation (Score: 0.66663)
│   │   ├── notebook_test_run_2.ipynb   # End-to-end 1-channel notebook with all outputs
│   │   ├── submission_test_2_model_1ch.csv      (LB: 0.59960)
│   │   ├── submission_test_2_model3_1ch.csv     (Single model submission)
│   │   └── submission_test_2_ensemble_1ch.csv   (LB: 0.66663)
│   │
│   └── test_run_3/                     # TTA + Per-Defect Thresholds & Clean Pipeline
│       ├── notebook_test_run_3.ipynb   # Clean end-to-end 20-30 epochs training notebook
│       └── submission_test_3_tta_postprocess.csv (LB: 0.67119)
│
├── .gitignore                          # Excludes datasets and large weights
└── README.md                           # Project documentation
```

---

## 5. Weights & Biases (W&B) Tracking

All three models have registered runs logged to the project `24f2004655-t32026`:
- `model_1_scratch_unet`
- `model_2_resnet34_unet`
- `model_3_deeplabv3p_effnet`

Tracked metrics include Train Loss, Validation Loss, Foreground Dice, Empty Accuracy, and Weighted Competition Score across all 10 epochs per run.
