# SurfaceGuard AI: Industrial Surface Anomaly Segmentation

A deep learning project for detecting, classifying, and precisely segmenting industrial surface defects using computer vision.

## Overview

SurfaceGuard AI aims to develop an automated visual inspection system that identifies surface anomalies in industrial images and localizes them at the pixel level.

Unlike conventional image classification, which predicts whether an image contains a defect, this project focuses on **pixel-level segmentation across four anomaly categories**, enabling precise localization of defective regions.

## Objectives

* Detect and localize surface anomalies in industrial images.
* Generate pixel-level segmentation masks for four defect categories.
* Minimize false-positive predictions on defect-free regions.
* Explore and compare deep learning segmentation architectures.
* Investigate training strategies, loss functions, and data augmentation.
* Develop a reliable inference pipeline for unseen images.

## Evaluation

The competition uses a weighted evaluation metric:

| Component                 | Weight |
| ------------------------- | -----: |
| Foreground Dice Score     |    70% |
| False Positive Score      |    20% |
| Empty Prediction Accuracy |    10% |

The final score ranges from 0 to 1, with higher scores indicating better performance.

Predictions must include one mask for every image-category combination. Segmentation masks are submitted using Run Length Encoding (RLE).

## Methodology

The project will follow an iterative experimental approach:

1. **Data Analysis:** Explore image characteristics, annotation distributions, and defect patterns.
2. **Baseline Development:** Establish an initial segmentation model and validation benchmark.
3. **Model Development:** Investigate CNN-based segmentation architectures and transfer learning.
4. **Experimentation:** Evaluate loss functions, augmentation strategies, and optimization techniques.
5. **Error Analysis:** Investigate missed defects, false positives, and performance across categories.
6. **Inference:** Generate segmentation masks and prepare the final competition submission.

Model choices and subsequent improvements will be guided by experimental results.

## Technology Stack

* **Language:** Python
* **Deep Learning:** PyTorch
* **Data Processing:** NumPy, Pandas, OpenCV, Pillow
* **Visualization:** Matplotlib
* **Experiment Tracking:** Weights & Biases
* **Model and Artifact Hosting:** Hugging Face
* **Competition Platform:** Kaggle

## Project Status

Currently in the initial setup and dataset exploration phase. Model development and experiments will be documented as the project progresses.

## Goal

Build a reliable industrial anomaly segmentation system while developing a deeper understanding of deep learning architectures, optimization, and experimental evaluation.

---
