# Face Mask Detection & Classification: A Convolutional Neural Network (CNN) Approach

[![Kaggle Dataset](https://img.shields.io/badge/Kaggle-Face%20Mask%20Dataset-20BEFF.svg?logo=kaggle&logoColor=white)](https://www.kaggle.com/datasets/omkargurav/face-mask-dataset)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.15%2B-orange.svg)](https://www.tensorflow.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.30%2B-red.svg)](https://streamlit.io/)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.2%2B-yellow.svg)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)

An end-to-end Computer Vision and Deep Learning system designed to automatically detect and classify whether individuals in facial imagery are wearing protective face masks. The pipeline encompasses image preprocessing and normalization, custom Convolutional Neural Network (CNN) architecture training with TensorFlow/Keras, quantitative performance validation, and an interactive Streamlit web application for real-time inference.

---

## Kaggle Dataset Origin & Citation

The primary visual benchmark dataset is sourced from Kaggle:
- **Dataset Reference**: [**Face Mask Dataset on Kaggle (by Omkar Gurav)**](https://www.kaggle.com/datasets/omkargurav/face-mask-dataset)
- **Dataset Composition**: 7,553 total high-resolution facial images
  - `with_mask`: 3,725 images (Class Label: `1`)
  - `without_mask`: 3,828 images (Class Label: `0`)
- **Balance**: Highly balanced binary distribution (~49.3% with mask, ~50.7% without mask), eliminating the need for synthetic class rebalancing techniques.

---

## Executive Summary

Automated facial mask detection plays a crucial role in public health monitoring, sterile medical environments, and automated access control systems. Traditional heuristic computer vision methods often struggle with variations in facial angles, lighting conditions, skin tones, and diverse mask types.

This project implements a multi-layer **Convolutional Neural Network (CNN)** optimized for spatial feature extraction and real-time inference:
- **Image Preprocessing**: Spatial resizing to $128 \times 128 \times 3$ RGB tensors with $[0, 1]$ min-max channel scaling.
- **Deep Feature Extraction**: Stacked convolutional layers with max pooling to extract hierarchical features (edges, textures, and facial occlusion boundaries).
- **Overfitting Mitigation**: Dual dropout regularization layers ($p = 0.5$) before classification.
- **High Generalization**: Achieves **92.79% test accuracy**, **93.70% precision**, and **92.77% F1-score** on unseen holdout test partitions.
- **Production Deployment**: Packaged with a modern, responsive Streamlit dashboard supporting single-image analysis and confidence scoring.

---

## Model Architecture & Layer Specifications

The deep convolutional network is built using the TensorFlow/Keras Sequential API:

```mermaid
flowchart TD
    A["Input Image: (128, 128, 3)"] --> B["Conv2D: 32 Filters (3x3), ReLU"]
    B --> C["MaxPooling2D: (2x2) Pool"]
    C --> D["Conv2D: 64 Filters (3x3), ReLU"]
    D --> E["MaxPooling2D: (2x2) Pool"]
    E --> F["Flatten Layer"]
    F --> G["Dense Layer: 128 Units, ReLU"]
    G --> H["Dropout: 0.5"]
    H --> I["Dense Layer: 64 Units, ReLU"]
    I --> J["Dropout: 0.5"]
    J --> K["Output Dense: 2 Units, Sigmoid"]
```

| Layer Index | Layer Type | Output Dimension | Hyperparameters / Activation | Functional Role |
| :---: | :--- | :---: | :--- | :--- |
| 1 | **Input** | `(128, 128, 3)` | RGB Normalization $[0, 1]$ | Standardized image dimension |
| 2 | **Conv2D** | `(126, 126, 32)` | 32 filters, $(3 \times 3)$ kernel, ReLU | Low-level edge & texture extraction |
| 3 | **MaxPooling2D** | `(63, 63, 32)` | $(2 \times 2)$ pool size | Spatial dimensionality reduction |
| 4 | **Conv2D** | `(61, 61, 64)` | 64 filters, $(3 \times 3)$ kernel, ReLU | High-level facial contour & mask features |
| 5 | **MaxPooling2D** | `(30, 30, 64)` | $(2 \times 2)$ pool size | Feature compression & translation invariance |
| 6 | **Flatten** | `(57600)` | - | Converts 2D spatial maps into 1D vector |
| 7 | **Dense** | `(128)` | 128 units, ReLU activation | Dense feature combination |
| 8 | **Dropout** | `(128)` | Drop probability $p = 0.5$ | Regularization to prevent co-adaptation |
| 9 | **Dense** | `(64)` | 64 units, ReLU activation | Dense representation |
| 10 | **Dropout** | `(64)` | Drop probability $p = 0.5$ | Additional regularization |
| 11 | **Dense (Output)**| `(2)` | 2 units, Sigmoid activation | Binary class probability distribution |

---

## Training Protocol & Compilation

- **Loss Function**: `sparse_categorical_crossentropy`
- **Optimization Algorithm**: `Adam` (Adaptive Moment Estimation)
- **Batch Size**: 32
- **Data Splitting**: Stratified 80/20 Train-Test split ($N_{\text{train}} = 6,042$, $N_{\text{test}} = 1,511$)
- **Hardware Acceleration**: CPU / GPU compatible

---

## Quantitative Performance Metrics

Evaluated on the independent 20% holdout test partition ($N = 1,511$ images):

| Metric | Score | Clinical / Operational Interpretation |
| :--- | :---: | :--- |
| **Test Accuracy** | **92.79%** | Overall correct classification rate across test images |
| **Weighted Precision** | **93.70%** | Minimizes false positive mask detections |
| **Weighted Recall** | **91.85%** | High sensitivity in catching unmasked individuals |
| **Weighted F1-Score** | **92.77%** | Balanced harmonic mean between precision and recall |

---

## Training & Validation Convergence

The training and validation curves illustrate rapid convergence and stable loss reduction across training epochs:

![Training and Validation Metrics](images/training_validation_plot.png)

- **Accuracy Trajectory (Left)**: Continuous upward trajectory on training and validation curves.
- **Loss Trajectory (Right)**: Monotonically decreasing loss with bounded generalization gap.

---

## Qualitative Inference Samples

| Input Test Sample | Ground Truth | Model Prediction | Confidence Status |
| :---: | :---: | :---: | :---: |
| ![Sample 1](images/sample1.jpg) | `With Mask` | **1 - With Mask** | Verified Correct |
| ![Sample 2](images/sample2.jpg) | `Without Mask` | **0 - Without Mask** | Verified Correct |

> **Classification Labels**:
> - `1`: With Mask (Compliant)
> - `0`: Without Mask (Non-Compliant)

---

## Interactive Streamlit Web Application

A dedicated Streamlit web application (`streamlit_app.py`) is provided for local deployment and interactive inference:

### Application Features:
- **Instant Image Upload**: Supports `.jpg`, `.jpeg`, and `.png` file uploads.
- **Automated Resizing & Normalization**: Automatically processes arbitrary input dimensions into $(128, 128, 3)$ tensors.
- **Visual Status Badges**: Clear visual feedback indicating compliance (`Mask detected` / `Mask not detected`).
- **Confidence Scoring**: Displays exact predicted class probabilities.

To launch the web interface:
```bash
streamlit run streamlit_app.py
```

---

## Repository File Structure

```text
Face_Mask_Detection_and_Classification_CNN/
│
├── 01_Face_Mask_Detection_CNN_Training.ipynb   # Model training & evaluation notebook
├── streamlit_app.py                           # Interactive Streamlit web application
├── requirements.txt                           # Environment dependencies
├── README.md                                  # Project documentation & benchmark report
│
├── model/
│   └── model.h5                               # Trained TensorFlow/Keras CNN model weights
│
├── images/
│   ├── training_validation_plot.png           # Accuracy and loss training curve plot
│   ├── sample1.jpg                            # Qualitative test sample (With Mask)
│   └── sample2.jpg                            # Qualitative test sample (Without Mask)
│
└── sample_images/                             # Directory for local user test images
    ├── with_mask/
    └── without_mask/
```

---

## How to Run Locally

### 1. Clone Repository & Navigate
```bash
git clone https://github.com/Ramyasripalle/Face_Mask_Detection_and_Classification_CNN.git
cd Face_Mask_Detection_and_Classification_CNN
```

### 2. Create and Activate Virtual Environment
```bash
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Run the Training Notebook (Optional)
```bash
jupyter notebook 01_Face_Mask_Detection_CNN_Training.ipynb
```

### 4. Launch the Interactive Web Application
```bash
streamlit run streamlit_app.py
```

---

## License & Citation
This project is licensed under the [MIT License](LICENSE). Visual dataset credited to [Omkar Gurav on Kaggle](https://www.kaggle.com/datasets/omkargurav/face-mask-dataset).
