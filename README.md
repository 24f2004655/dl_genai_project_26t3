# SurfaceGuard AI: Industrial Surface Anomaly Segmentation

**BSDA2001P: Deep Learning & Generative AI Project (Term 3, 2026)**  
*Diploma Level of BS in Data Science and Applications, IIT Madras*

- **Student:** Vaikunthavaasan R (`24f2004655`)
- **Kaggle Competition:** [Industrial Surface Defect Detection](https://www.kaggle.com/competitions/industrial-surface-defect-detection)
- **Final Public Leaderboard Submissions:** **`0.70910`** (Top-4 Ensemble) & **`0.68769`** (`M1+M2+M3` End-to-End) *(Academic Passing Cutoff: `0.65` | Empty Baseline: `0.30000`)*
- **Kaggle Notebook:** `DL-24f2004655-notebook-t32026`
- **Live Streamlit Demo:** [dlgenai-surfaceguard-ai-24f2004655.streamlit.app](https://dlgenai-surfaceguard-ai-24f2004655.streamlit.app/)
- **Weights & Biases Project:** [24f2004655-t32026](https://forge.coreweave.com/wandb/vaikunth-indian-institute-of-technology-madras/24f2004655-t32026) (`18` finished runs: `15` training runs across `M1–M7` + `3` ensemble summaries)
- **GitHub Repository:** [24f2004655/dl_genai_project_26t3](https://github.com/24f2004655/dl_genai_project_26t3)

---

## 1. Project Overview & Evaluation Metric

The task is pixel-level semantic segmentation of surface defects across `128 × 800` monochrome steel strips for four classes (`defect_a` pits, `defect_b` hairline cracks, `defect_c` abrasions, `defect_d` roll marks).  
Across `11,393` training images (`45,572` image-class pairs), `48.42%` (`5,516`) are defect-free, `96.9%` of pixels are background, `0` pixels overlap across defect classes, and `defect_b` appears in only `313` strips (`2.75%`). Test inference predicts `12,000` column-major RLE masks across `3,000` strips (`" "` for empty).

$$\text{Score} = 0.70 \times \text{ForegroundDice} + 0.20 \times \text{FalsePositiveScore} + 0.10 \times \text{EmptyAccuracy}$$

Because `7,201` pairs are positive and `38,371` are empty, each defective pair carries roughly `12.4×` the score weight of an empty pair, motivating low pixel thresholds paired with higher image-level confidence gates.

---

## 2. Models Benchmarked (`M1–M7`)

All final models operate on native `128 × 800` 1-channel grayscale strips using the same `85/15` label-combination stratified split (`random_state=42`: `9,684` train / `1,709` validation) and per-channel `BCEDiceLoss` (`0.5 BCE + 0.5 SoftDice`) for `30` epochs:

| ID | Architecture & Encoder | Family | Params | Val (`0.50`) | Val (`4-Pass TTA`) | Role in Final System |
| :---: | :--- | :--- | :---: | :---: | :---: | :--- |
| **M1** | `HybridScratchUNet` (Res-SE + Mini-ASPP) | Custom Scratch CNN | `3.70M` | `0.64875` | `0.66368` | Mandatory scratch baseline; used in `0.68769` sub |
| **M2** | `smp.Unet` (`resnet34`) | Residual CNN | `24.43M` | `0.67146` | `0.68920` | Pretrained CNN anchor; used in `0.68769` sub |
| **M3** | `smp.DeepLabV3Plus` (`efficientnet-b2`) | Dilated ASPP CNN | `8.64M` | `0.70226` | `0.71798` | **Core Top-4** (`a/c` specialist) + both subs |
| **M4** | `smp.FPN` (`mit_b2`) | Vision Transformer | `26.08M` | `0.68886` | — | Intermediate ViT (`0.66693` LB; `0.69376` Kaggle test run in W&B); replaced by `M5` |
| **M5** | `smp.FPN` (`mit_b4`) | Vision Transformer | `62.72M` | `0.69642` | `0.70543` | **Core Top-4** (`c/d` 800 px context & clean accuracy) |
| **M6** | `smp.Unet` (`densenet121`) | Dense CNN | `13.60M` | `0.69416` | `0.70999` | **Core Top-4** (`defect_b` thin crack detail; also in live app) |
| **M7** | `smp.Unet` (`se_resnext50_32x4d`) | Grouped SE CNN | `34.52M` | **`0.70623`** | **`0.72290`** | **Core Top-4** & strongest single model |

- **Top-4 Ensemble (`M3 + M5 + M6 + M7`, `119.5M` params):** `0.74255` validation (`0.70776` LB) before post-processing tuning $\rightarrow$ **`0.74979` validation (`0.70910` LB)** after per-class grid tuning (`threshold`, `gate`, `argmax` resolver, `3×3` / `7×1` `MORPH_CLOSE`, `min_pixels`).
- **3-Model End-to-End Submission (`M1 + M2 + M3`):** `0.72588` validation $\rightarrow$ **`0.68769` LB** (`Save & Run All` reproducible training + inference notebook).

---

## 3. Leaderboard Progression

| Stage / Experiment | Key Change | Public LB |
| :--- | :--- | :---: |
| Empty baseline | All empty RLE masks (`" "`) | `0.30000` |
| `test_run_1` (M1, 10 ep) | Custom scratch U-Net, 3-ch RGB | `0.54378` |
| `test_run_1` (M2+M3, 10 ep) | Pretrained ResNet-34 + DeepLabV3+ blend (3-ch, batch 8) | `0.66764` |
| `test_run_2` (1-ch gray, 10 ep) | Identical RGB confirmed $\rightarrow$ 1-channel input, batch 16 | `0.66663` |
| **`0.68769` Final Submission** | End-to-end 30-epoch `M1 (HybridScratchUNet) + M2 + M3`, 4-pass TTA | **`0.68769`** |
| `test_run_3` (30 ep + TTA) | Full 30-epoch cosine schedule + 2-pass TTA + per-class thresholds | `0.69369` |
| Cross-seed + `MiT-B1` specialist | Multi-seed CNN blend (`0.69983`) $\rightarrow$ class-specialist CNN+ViT (`0.70445`) | `0.70445` |
| Top-4 pre-retune | Pruned `M1/M2` & `MiT-B2`; 4-family ensemble (`M3+M5+M6+M7`) + morphology | `0.70776` |
| **`0.70910` Final Submission** | Per-class validation grid-tuned thresholds, gates & min areas | **`0.70910`** |

---

## 4. Repository Structure

```text
dl_genai_project_26t3/
├── notebooks/
│   ├── dl-24f2004655-notebook-t32026_submission_0.70910_v2.ipynb   # Final Top-4 ensemble submission (0.70910)
│   ├── dl-24f2004655-notebook-t32026_submission_0.68769_v2.ipynb   # Final M1+M2+M3 end-to-end submission (0.68769)
│   └── notebookb1847098b5_annotated.ipynb                          # Kaggle M4 (SegFormer MiT-B2) training log & note
│
├── report/
│   └── 24f2004655_DG_T32026.pdf                                    # Final Technical Report
│
├── src/                                                            # Reusable PyTorch pipeline modules
│   ├── dataset.py                                                  # Stratified split, Albumentations, Dataset classes
│   ├── models.py                                                   # ScratchUNet, smp factories, per-channel BCEDiceLoss
│   ├── train.py                                                    # AMP train/eval loops & streaming metric accumulator
│   ├── inference.py                                                # Single-model & blended RLE inference helpers
│   └── utils.py                                                    # Seeding, Fortran-order RLE encode/decode, batch metric
│
├── scripts/                                                        # Local RTX 3060 training, tuning & W&B sync scripts
│   ├── train_local_mitb4.py                                        # Local 30-epoch training for M5 (FPN MiT-B4)
│   ├── train_local_densenet.py                                     # Local 30-epoch training for M6 (U-Net DenseNet-121)
│   ├── train_local_resnext.py                                      # Local 30-epoch training for M7 (U-Net SE-ResNeXt-50)
│   ├── retune_postprocess.py                                       # Val prediction caching, grid search & tuned submission
│   ├── log_csv_to_wandb.py                                         # Imports M4 Kaggle CSV log cleanly to W&B
│   ├── sync_wandb_top4.py                                          # Syncs M5–M7 logs & Top-4 ensemble summary to W&B
│   ├── sync_wandb_test_run_4.py                                    # Syncs v8/test_run_4 M1–M3 logs to W&B
│   └── sync_wandb_test_run_3.py                                    # Syncs test_run_3 30-epoch logs to W&B
│
├── experiments/                                                    # Milestone & baseline runs (branches: milestone-1..3)
│   ├── test_run_1/
│   ├── test_run_2/
│   └── test_run_3/
│
├── requirements.txt                                                # Core Python dependencies
├── .gitignore
└── README.md
```

---

## 5. Experiment Tracking & Deployment

- **Weights & Biases (`24f2004655-t32026`):** Contains `18` finished runs (`15` training runs covering `M1–M7` plus `3` ensemble summary runs), hosted on IITM CoreWeave Forge W&B (`https://api.forge.coreweave.com`).
- **Live Web App:** Deployed on Streamlit Community Cloud at [https://dlgenai-surfaceguard-ai-24f2004655.streamlit.app/](https://dlgenai-surfaceguard-ai-24f2004655.streamlit.app/) (repository: [24f2004655/dlgenai_surfaceguard_ai_demo](https://github.com/24f2004655/dlgenai_surfaceguard_ai_demo)) using a CPU-friendly class-weighted `M3 + M6` blend, held-out validation demos with ground-truth comparison, custom image uploads, adjustable thresholds, dark/light mode, and Kaggle RLE export.
