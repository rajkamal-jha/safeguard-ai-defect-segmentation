# SurfaceGuard AI: Industrial Surface Anomaly Segmentation

**Course:** BSDA2001P | Introduction to DL and GenAI Project
**Status:** In Progress

## Overview

SurfaceGuard AI is a deep learning project focused on industrial surface inspection using computer vision. The objective is to detect surface anomalies, identify their categories, and segment their exact locations at the pixel level.

The project explores segmentation architectures, training strategies, and evaluation techniques to develop a reliable anomaly inspection system.

## Objectives

* Explore and analyse the industrial inspection dataset.
* Implement and evaluate baseline segmentation models.
* Experiment with CNN-based architectures and transfer learning.
* Investigate loss functions, data augmentation, and optimization strategies.
* Analyse segmentation performance and false-positive predictions.
* Develop an inference pipeline and generate valid Kaggle submissions.
* Maintain reproducible experiments and milestone-wise documentation.

## Evaluation

The competition uses a weighted metric comprising:

| Metric                    | Weight |
| ------------------------- | -----: |
| Foreground Dice Score     |    70% |
| False Positive Score      |    20% |
| Empty Prediction Accuracy |    10% |

The model must predict segmentation masks for four anomaly categories. Predictions are encoded using Run Length Encoding (RLE) and submitted in the prescribed CSV format.

## Repository Structure

```text
dl-genai-project/
├── notebooks/      # Experimentation and milestone notebooks
├── src/            # Training, inference, and utility scripts
├── reports/        # Milestone and final reports
├── models/         # Model-related files, if required
├── requirements.txt
├── .gitignore
└── README.md
```

The structure will evolve as the project progresses. Large datasets and model checkpoints will be managed separately where appropriate.

## Tools and Technologies

* Python
* PyTorch
* NumPy, Pandas, Matplotlib
* OpenCV and Pillow
* Kaggle
* Weights & Biases (W&B)
* Git and GitHub
* Hugging Face

## Milestones

Milestones will follow the course requirements.

| Milestone | Focus                                        | Status  |
| --------- | -------------------------------------------- | ------- |
| 1         | Dataset exploration and baseline preparation | Planned |
| 2         | Baseline model and validation                | Planned |
| 3         | Model improvements and experiments           | Planned |
| 4         | Error analysis and inference optimization    | Planned |
| 5         | Final evaluation and reporting               | Planned |

## Git Workflow

This repository follows the mandatory branching guidelines for BSDA2001P.

* **`main`:** Contains the latest stable version of the project.
* **`milestone-1`, `milestone-2`, etc.:** Used for milestone-specific development.

Example workflow:

```bash
git checkout main
git pull origin main
git checkout -b milestone-1

# Work on the milestone
git add .
git commit -m "Milestone 1: Dataset exploration"

git push -u origin milestone-1
```

After completing a milestone, merge its branch into `main` and push the updated branch.

**Important:** Never develop milestone work directly on `main` or delete milestone branches after merging.

## Current Progress

* [ ] GitHub repository setup
* [ ] Kaggle dummy submission
* [ ] W&B experiment tracking setup
* [ ] Hugging Face account setup
* [ ] Dataset exploration and validation
* [ ] Baseline segmentation model

## Academic Approach

The project emphasizes understanding the underlying concepts, conducting controlled experiments, analysing model behaviour, and maintaining reproducible implementations rather than relying solely on leaderboard performance.
