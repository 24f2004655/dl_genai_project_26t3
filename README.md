# SurfaceGuard AI: Industrial Surface Anomaly Segmentation
**Deep Learning & Generative AI Project (T3 2026)**  
*Diploma Level of BS in Data Science and Applications, IIT Madras*

- **Student ID / Roll No:** `24f2004655`
- **Kaggle Competition:** [Industrial Surface Defect Detection](https://www.kaggle.com/competitions/industrial-surface-defect-detection)
- **Kaggle Final Leaderboard Score:** **`0.66764`** *(Passing Cutoff: 0.65)*
- **Weights & Biases (W&B) Project:** [W&B Dashboard](https://forge.coreweave.com/wandb/vaikunth-indian-institute-of-technology-madras/24f2004655-t32026)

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

## 3. Pipeline Highlights

1. **Aspect-Ratio Preservation**: Input industrial strip images are $800 \times 128$. Both dimensions are multiples of 32, allowing standard 5-stage encoder-decoder downsampling/upsampling without distortive resizing or padding.
2. **Multi-Label Stratified Splitting**: Solved the extreme class imbalance (`defect_b` only accounts for 2.7% of samples) by stratifying on 4-bit binary presence vectors `[has_a, has_b, has_c, has_d]`.
3. **Loss Function**: Hybrid **BCEWithLogits + Soft Dice Loss** ($0.5 \times \text{BCE} + 0.5 \times \text{Dice}$) to mitigate extreme foreground-background imbalance (>90% clean pixels).
4. **Post-Processing (Area Filtering)**: Connected-component noise removal with a minimum threshold of 150 pixels, eliminating false-alarm artifacts and maximizing the 30% False-Positive/Empty-Accuracy score components.
5. **Optimization**: AdamW optimizer with Cosine Annealing learning rate schedule, mixed-precision (PyTorch AMP `autocast`), and gradient scaling.

---

## 4. Repository Structure

```text
├── README.md                                  # Project overview and documentation
├── .gitignore                                 # Excludes dataset and large weights
├── dl-24f2004655-notebook-t32026.ipynb         # EDA and preliminary notebook
├── test_run_2/
│   ├── dl-24f2004655-notebook-t32026_test_run_2.ipynb # Full end-to-end Kaggle training notebook
│   ├── submission_test_2_model-1.csv          # Predictions from Scratch U-Net
│   ├── submission_test_2_model-2.csv          # Predictions from Pretrained ResNet-34 U-Net
│   ├── submission_test_2_model-3.csv          # Predictions from DeepLabV3+
│   └── submission_test_2_ensemble.csv         # Final submission exceeding 0.65
└── DG_DL_GenAI_Project_Guidelines_Useful_info.md
```

---

## 5. Weights & Biases (W&B) Tracking

All three models have registered runs logged to the project `24f2004655-t32026`:
- `model_1_scratch_unet`
- `model_2_resnet34_unet`
- `model_3_deeplabv3p_effnet`

Tracked metrics include Train Loss, Validation Loss, Foreground Dice, Empty Accuracy, and Weighted Competition Score across all 10 epochs per run.
