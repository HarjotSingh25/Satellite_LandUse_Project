# 🛰️ Satellite Land Use Classification and Change Detection using Deep Learning

## Overview

This project presents an end-to-end deep learning framework for **satellite land use classification** and **change detection** using high-resolution remote sensing imagery. The system employs a **Baseline CNN** and a **Transfer Learning-based ResNet18** model to classify land use categories from satellite images. It further extends the classification pipeline by incorporating an **embedding-based change detection module** that compares two satellite images using cosine similarity.

To improve model transparency, **Grad-CAM** is integrated for visual explainability. A professional **Streamlit dashboard** provides an interactive interface for land use classification, change detection, performance visualization, and report generation.

---

# Features

### Land Use Classification

* Baseline CNN implementation
* ResNet18 Transfer Learning
* 10 EuroSAT land-use classes
* Top-5 prediction probabilities
* Confidence score
* Real-time inference
* Automatic prediction reports
* Automatic image saving

### Explainable AI

* Grad-CAM visualization
* Feature importance heatmaps
* Downloadable Grad-CAM images

### Change Detection

* Deep feature embedding extraction
* Cosine similarity comparison
* Automatic threshold optimization
* Change / No Change prediction
* Similarity score visualization
* JSON report generation

### Cross-Dataset Evaluation

* EuroSAT Evaluation
* UC Merced Holdout Evaluation
* Generalization analysis

### Model Evaluation

* Accuracy
* Precision
* Recall
* F1 Score
* Confusion Matrices
* Training Curves
* Error Analysis

### Dashboard

* Home Page
* Land Use Classification
* Change Detection
* Model Performance Dashboard

---

# Project Structure

```text
Satellite_LandUse_Project/

├── dashboard/
│   ├── app.py
│   ├── utils.py
│   ├── style.css
│   ├── assets/
│   └── pages/
│       ├── 1_Land_Use_Classification.py
│       ├── 2_Change_Detection.py
│       └── 3_Model_Performance.py
│
├── dataset/
│   ├── eurosat/
│   └── UCMerced/
│
├── outputs/
│   ├── dashboard_outputs/
│   ├── error_analysis/
│   ├── figures/
│   ├── models/
│   └── reports/
│
├── scripts/
│
├── src/
│   ├── change_detection/
│   ├── models/
│   ├── training/
│   ├── evaluation/
│   └── visualization/
│
├── requirements.txt
├── README.md
└── .gitignore
```

---

# Dataset

## EuroSAT Dataset

* Number of Classes: **10**
* Image Size: **64 × 64 RGB**
* Total Images: **27,000**
* Source: Sentinel-2 Satellite Images

### Classes

* AnnualCrop
* Forest
* HerbaceousVegetation
* Highway
* Industrial
* Pasture
* PermanentCrop
* Residential
* River
* SeaLake

---

## UC Merced Land Use Dataset

* Number of Classes: **21**
* Used as an unseen dataset for generalization testing
* Image Size: **256 × 256**

For evaluation, semantically related classes were mapped to EuroSAT categories to assess model transferability.

---

# Deep Learning Models

## Baseline CNN

Architecture

* Convolution Layers
* Batch Normalization
* Max Pooling
* Fully Connected Layers
* Softmax Output

---

## ResNet18 Transfer Learning

* ImageNet Pretrained Weights
* Fine-tuned on EuroSAT Dataset
* Last Fully Connected Layer Modified
* Transfer Learning
* Feature Extraction

---

# Change Detection Pipeline

```text
Satellite Image A
        │
        ▼
Embedding Extraction
        │
        ▼
Satellite Image B
        │
        ▼
Embedding Extraction
        │
        ▼
Cosine Similarity
        │
        ▼
Threshold (0.64)
        │
        ▼
Changed / No Change
```

---

# Explainable AI

Grad-CAM is used to visualize the regions of satellite images that contribute most to the model's prediction.

Features

* Class Activation Maps
* Heatmap Overlay
* Downloadable Visualizations

---

# Performance Metrics

The trained ResNet18 model achieved the following performance on the EuroSAT test set.

| Metric    | Value      |
| --------- | ---------- |
| Accuracy  | **97.09%** |
| Precision | **97.07%** |
| Recall    | **96.94%** |
| F1 Score  | **97.00%** |

---

# Evaluation

### EuroSAT

* Classification Report
* Confusion Matrix
* Accuracy Curve
* Loss Curve
* F1 Curve

---

### UC Merced Holdout

* Cross-dataset evaluation
* Holdout confusion matrix
* Classification report
* Generalization analysis

---

# Threshold Optimization

Cosine similarity threshold was optimized using validation embeddings.

| Parameter      | Value      |
| -------------- | ---------- |
| Best Threshold | **0.64**   |
| Best F1 Score  | **0.9282** |

---

## Spatial Data Leakage Discussion

Satellite image classification presents a unique challenge known as **spatial data leakage**. In remote sensing datasets, neighboring image patches are often captured from the same geographic region and therefore exhibit highly similar visual characteristics. If a conventional random train-test split is used, adjacent or overlapping image patches may be distributed across both the training and testing sets. As a result, the model may be evaluated on samples that are geographically similar to those it has already seen during training, leading to overly optimistic performance estimates.

In this project, the EuroSAT dataset was evaluated using a random train-test split. While the trained ResNet18 model achieved high classification performance (Accuracy: **97.09%**, Precision: **97.07%**, Recall: **96.94%**, and F1 Score: **97.00%**), these results should be interpreted with the understanding that random splitting may not fully represent real-world deployment scenarios.

A more rigorous evaluation strategy is **spatial block splitting**, in which geographically neighboring image patches are grouped into spatial blocks, and entire blocks are assigned exclusively to either the training or testing set. This approach prevents geographic information leakage and provides a more realistic assessment of a model's ability to generalize to previously unseen regions.

Due to the lack of explicit geographic coordinates and predefined spatial partitions within the available dataset, a complete spatial block-splitting experiment was not performed in this implementation. However, this limitation has been acknowledged, and spatially aware evaluation has been identified as an important direction for future work. Incorporating spatial block splitting would provide a stronger estimate of real-world performance for large-scale satellite image classification and land monitoring applications.


# Dashboard

## Home

* Project Overview
* Navigation
* Feature Summary

---

## Land Use Classification

* Upload satellite image
* Land use prediction
* Top-5 predictions
* Confidence score
* Grad-CAM visualization
* Download prediction report
* Download Grad-CAM

---

## Change Detection

* Upload before image
* Upload after image
* Similarity score
* Threshold display
* Change / No Change detection
* JSON report generation
* Report download

---

## Model Performance

* KPI Dashboard
* Training Curves
* EuroSAT Evaluation
* UC Merced Evaluation
* Baseline vs ResNet18 Comparison
* Error Analysis
* Download Reports

---

# Output Files

## Models

```text
outputs/models/

baseline_best.pt
resnet18_best.pt
```

---

## Reports

```text
outputs/reports/

baseline_metrics.csv
resnet18_metrics.csv
baseline_classification_report.csv
resnet18_classification_report.csv
ucmerced_holdout_report.csv
error_analysis.csv
threshold_search.csv
cosine_similarity_scores.csv
```

---

## Figures

```text
outputs/figures/

accuracy_curve.png
loss_curve.png
f1_curve.png
baseline_confusion_matrix.png
resnet18_confusion_matrix.png
ucmerced_holdout_confusion_matrix.png
gradcam.png
change_heatmap.png
```

---

# Installation

Clone the repository

```bash
git clone <repository-url>
cd Satellite_LandUse_Project
```

Create a virtual environment

```bash
python -m venv venv
```

Activate the environment

### macOS / Linux

```bash
source venv/bin/activate
```

### Windows

```bash
venv\Scripts\activate
```

Install dependencies

```bash
pip install -r requirements.txt
```

---

# Running the Dashboard

```bash
streamlit run dashboard/app.py
```

---

# Technologies Used

* Python
* PyTorch
* Torchvision
* Streamlit
* Plotly
* OpenCV
* NumPy
* Pandas
* Scikit-learn
* Pillow
* Grad-CAM
* Matplotlib

---

# Future Work

* Vision Transformer (ViT) implementation
* Semantic segmentation for precise change localization
* Multi-temporal satellite image analysis
* Cloud detection and removal
* Support for Sentinel-1 SAR imagery
* ONNX/TorchScript deployment
* REST API deployment using FastAPI
* Docker containerization
* Cloud deployment on AWS/Azure/GCP

---

# References

1. EuroSAT: A Novel Dataset and Deep Learning Benchmark for Land Use and Land Cover Classification.
2. UC Merced Land Use Dataset.
3. He, K., Zhang, X., Ren, S., & Sun, J. Deep Residual Learning for Image Recognition.
4. Selvaraju, R. R., et al. Grad-CAM: Visual Explanations from Deep Networks.
5. PyTorch Documentation.
6. Streamlit Documentation.
