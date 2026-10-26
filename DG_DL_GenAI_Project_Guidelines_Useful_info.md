# D&G Project - DL & Generative AI
## Essential Project Guidelines (September 2026)

> Source: *DL Genai Project Guideline Document - Sept 2026*  
> This file keeps the practical requirements, deadlines, milestones, and evaluation criteria. Links shown as placeholders in the source document are noted as unavailable here.

## 1. Project overview

- **Project:** Deep Learning & Generative AI (D&G Project)
- **Programme:** Diploma Level of BS in Data Science and Applications
- **Expected duration:** Around 8 weeks
- **Project type:** Individual
- **Workflow:** Dataset handling, model training, evaluation, deployment, and reporting
- **Platforms:** Kaggle, GitHub, Weights & Biases (W&B)
- **Optional deployment:** Hugging Face Spaces, Streamlit, or Flask API

## 2. Core setup requirements

### Kaggle
- Join the project competition.
- Create a notebook in the competition's **Code** tab.
- Use the notebook naming format: `DL-YourRollNo-notebook-t32026`
  - Example: `DL-21f1001234-notebook-t32026`
- Share the notebook privately with competition admin `dlgenaiproject`; **View** access is sufficient.
- Make at least one baseline submission. The source says a dummy model is acceptable for this setup step.
- Training may be done separately in Kaggle or Colab; trained models may then be uploaded to Kaggle Hub and imported into the inference notebook.

### GitHub
- Create a **private** repository and provide instructor access.
- Add a `README.md` with:
  - Tentative project title
  - Name and student ID
  - Initial folder structure, for example `/scripts`, `/notebooks`, `/data`
- Add actual scripts, notebooks, and reports as the milestones progress.

### Weights & Biases (W&B)
- Create a W&B project named `YourRollNo-t32026`.

### Registration
Submit **Form 1 (Registration Form)** with:
- Kaggle username
- GitHub repository link
- W&B project URL

The document says that completing all three setups (Kaggle, GitHub, W&B), submitting at least two milestones, and submitting Form 1 are required for evaluation/viva eligibility.

## 3. Deadlines and evaluation dates

| Item | Deadline / date |
|---|---|
| Project statement released | 3 October 2026 |
| Form 1 - Registration Form | 20 October 2026 |
| Milestone 0 - Orientation & Setup | 20 October 2026 |
| Milestone 1 - Data Understanding, Defect Exploration & Metrics | 21 October 2026 |
| Milestone 2 - Segmentation Pipeline & First Submission | 28 October 2026 |
| Milestone 3 - Transfer Learning & Stronger Segmentation Models | 4 November 2026 |
| Milestone 5 - Post-processing & Ensembling | 18 November 2026 |
| Last submission / final submission and presentation | 18 November 2026 |
| Form 2 - Report Submission Form | 30 November 2026 |
| Form 3 - Deployment Link | 30 November 2026 |

### Viva and theory-course registration windows

| DG course theory registration term | Deadline to cross cutoff | Deadline to complete both vivas |
|---|---|---|
| January 2026 and earlier | 30 October 2026 | 15 November 2026 |
| May 2026 and September 2026 | 15 November 2026 | 30 November 2026 |

- Tentative viva window: **1-30 November 2026**; specific slots to be announced.
- The document lists a cutoff score of **0.65** for T3-2026.
- It states that the final Kaggle score used for eligibility must come from a **trained model**, not merely a dummy/baseline model.

> **Source note:** The milestone table in the PDF skips a visible Milestone 4 entry. This Markdown preserves the milestone numbers shown in the source rather than inventing a missing milestone.

## 4. Grading

**Total score: 100 marks**, calculated as:

`Final marks = KP + C + R + V + M`

| Component | Marks | What is assessed |
|---|---:|---|
| Kaggle Performance (KP) | 30 | Relative best performance on the Kaggle leaderboard; T3-2026 cutoff shown as 0.65 |
| Notebook & Code Quality (C) | 5 | Readability, modularity, documentation, reproducibility, and dependency/environment files such as `requirements.txt` or `environment.yaml` |
| Report (R) | 15 | Concise technical report, maximum 5-6 pages |
| Viva (V) | 40 | Understanding of model design, DL/GenAI concepts, choices, and ability to extend or critique the solution |
| Milestones (M) | 10 | Setup/registration, training and fine-tuning code, improved Kaggle inference notebook(s), report, and final submission |
| Optional deployment bonus | +5 | Usability and stability of a deployment such as Hugging Face Spaces, Streamlit, or Flask API |

### Minimum passing requirements
- Final Kaggle submission score must meet the **0.65 cutoff** specified in the document and must be produced by a trained model.
- Level 2 viva score: **at least 20/40**.
- Total project score: **at least 50/100**.
- The document says projects failing the stated requirements will not be considered for evaluation.

## 5. Mandatory model and experiment requirements

You must present **at least three unique models**:
1. One model built from scratch.
2. One pretrained model.
3. One additional model of your choice.

Experiment tracking:
- All models must have valid W&B runs.
- Compare at least **three runs** using common metrics, for example accuracy and F1 score.

Development history:
- GitHub commit history must show consistent progress over **more than three weeks**.
- Last-minute uploads without meaningful commit history will not be accepted.

## 6. Milestone plan

### Milestone 0 - Orientation & Setup
**Deadline: 20 October 2026**
- Attend orientation.
- Create Kaggle, GitHub, and W&B accounts/projects.
- Verify environment setup and tool access.

### Milestone 1 - Data Understanding, Defect Exploration & Metrics
**Deadline: 21 October 2026**
- Load and normalize images.
- Explore industrial defect categories.
- Decode run-length-encoded (RLE) masks into pixel-level regions and visualize them.
- Analyze defect co-occurrence and verify spatial overlap between classes.
- Understand image aspect-ratio distortion.
- Distinguish intensity defects from texture defects.
- Compare a naive Dice score with the official competition metric.
- Understand minimum-area noise filtering.
- Create a stratified train/validation split.
- Train a starter baseline model and examine the effect of decision thresholds.

### Milestone 2 - Segmentation Pipeline & First Submission
**Deadline: 28 October 2026**
- Build a clean PyTorch `Dataset` and `DataLoader` for industrial strip images.
- Set up W&B experiment tracking.
- Apply image and mask augmentations such as flips, contrast, and brightness.
- Create a validation split that accounts for rare defect categories.
- Train a baseline segmentation model such as U-Net.
- Convert predictions into the required RLE format.
- Generate the first Kaggle submission.

### Milestone 3 - Transfer Learning & Stronger Segmentation Models
**Deadline: 4 November 2026**
- Understand encoder-decoder segmentation architectures.
- Try pretrained backbones such as ResNet or EfficientNet.
- Adapt models for single-channel grayscale input.
- Explore output heads: multi-label sigmoid versus multi-class softmax.
- Experiment with Binary Cross-Entropy, Dice Loss, and combinations.
- Address severe class imbalance between clean images and rare defect types.
- Use learning-rate schedulers and early stopping.
- Use mixed precision (AMP) and suitable batch sizes for GPU memory.
- Monitor validation Dice scores and overfitting.
- Analyze errors, including missed defects and noisy boundaries.

### Milestone 5 - Post-processing & Ensembling
**Deadline: 18 November 2026**
- Convert probability maps into binary masks using tuned thresholds.
- Use connected-component area filtering to remove small false positives.
- Try test-time augmentation (TTA), such as horizontal and vertical flips.
- Combine predictions from multiple models or checkpoints.
- Optimize the final inference notebook for Kaggle time and memory limits.

### Final submission and presentation
**Deadline: 18 November 2026**
- Make the final Kaggle submission.
- Prepare the report and present results/analysis, including Macro F1, error analysis, and insights.
- Optional: deploy with Streamlit or Gradio.

## 7. L1 viva checklist (all seven are mandatory)

1. **Model completion:** Show three unique models - one from scratch, one pretrained, and one of your choice.
2. **W&B tracking:** Show valid runs for all models and compare at least three runs using metrics such as F1 and accuracy.
3. **GitHub/notebook authenticity:** Show meaningful commit history spanning more than three weeks.
4. **Live coding:** Write a small function or code snippet during the viva.
5. **Code walkthrough:** Explain preprocessing, model setup, training logic, and evaluation.
6. **Report understanding:** Explain the methodology, observations, and results in your report.
7. **Authenticity:** Demonstrate that the work is your own and answer questions about your code/report.

## 8. Report requirements

The report must be concise (**maximum 5-6 pages**) and cover:
- Problem statement
- Methodology and overall pipeline
- Model architecture
- Training details
- Hyperparameter tuning, with logs or trial results
- Evaluation metrics relevant to the task, supported by tables or plots
- Error analysis with examples of model failures
- Insights drawn from the analysis

## 9. Level 2 viva

The Level 2 viva is conducted by industry professionals. It focuses on:
- Depth of understanding
- Quality of technical decisions
- Ability to explain and defend the work
- Technical clarity, reasoning, and end-to-end thinking

## 10. Useful FAQs from the document

- **Must the DL/GenAI theory course be taken in the same term?** No. The document says the theory course can be completed first and the project later, and recommends doing the project after completing the theory course.
- **Can the viva be taken before the deadline?** Yes. The Kaggle score component is computed after the deadline.
- **What if the score cannot be improved?** The document recommends focusing on the report, multiple models, and a clean repository because marks come from all components.
- **What if deployment fails?** The document says passing is still possible, but the 5 deployment bonus marks will be lost.
- **Which leaderboard score is used?** Public leaderboard scores are generally considered; the course team reserves the right to use private test cases for final grading.

## 11. Links and details not captured in the PDF text

The source document contains clickable links/placeholders for the competition, registration form, orientation recordings, sample repository, report format, and viva timeline. Their actual destination URLs were not available in the extracted text, so they are not reproduced here.
