# 🛣️ Adaptive Lane Segmentation Research

> Comparative benchmarking and architectural enhancement of deep learning segmentation models for lane detection across multiple autonomous driving datasets.

![Python](https://img.shields.io/badge/Python-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-orange)
![Keras](https://img.shields.io/badge/Keras-red)
![OpenCV](https://img.shields.io/badge/OpenCV-green)
---

## 📌 Overview

Lane detection is a fundamental component of Advanced Driver Assistance Systems (ADAS) and autonomous driving pipelines. This project investigates the effectiveness of semantic segmentation architectures for lane detection and explores research-driven architectural enhancements designed to improve performance on challenging road scenes.

The study was conducted in two phases:

### Phase I — Architecture Benchmarking
Comprehensive comparison of six semantic segmentation architectures across four public lane detection datasets.

### Phase II — Architectural Enhancement & Ablation Study
Investigation of deformable convolutions and probabilistic mask attention mechanisms on the strongest-performing baseline architecture.

Overall, the project comprises **30 deep learning experiments** involving model benchmarking, architectural modification, and comparative performance analysis.

---

## 🎯 Research Objectives

- Benchmark popular semantic segmentation architectures for lane detection.
- Identify the most robust architecture across diverse driving datasets.
- Investigate adaptive receptive field learning using deformable convolutions.
- Evaluate probabilistic attention mechanisms for spatial feature refinement.
- Analyze the relationship between dataset complexity and architectural effectiveness.

---

## 🗂️ Datasets

Experiments were conducted on four publicly available autonomous driving datasets:

| Dataset | Characteristics |
|----------|---------------|
| TuSimple | Highway lane detection with structured road scenes |
| BDD100K | Diverse urban environments with varying weather and illumination |
| KITTI | Autonomous driving benchmark dataset |
| CULane | Challenging scenarios involving shadows, occlusions, crowded roads, and curved lanes |

These datasets collectively provide a broad spectrum of lane detection difficulty levels ranging from well-structured highways to highly complex urban environments.

---

## 🏗️ Phase I — Architecture Benchmarking

The following segmentation architectures were implemented and evaluated under a unified experimental pipeline:

- VGG16 + UNet
- VGG16 + UNet++
- VGG19 + UNet
- VGG19 + UNet++
- SegNet
- FCN-8

### Experimental Scale

- 6 Architectures
- 4 Datasets
- 24 Independent Experiments

### Evaluation Metrics

- Intersection over Union (IoU)
- Dice Coefficient
- Precision
- Recall
- Accuracy
- F1 Score

### Major Findings

- VGG16 + UNet++ emerged as the most consistent architecture across datasets.
- UNet++ consistently outperformed its standard UNet counterpart.
- Encoder-decoder architectures demonstrated superior lane boundary reconstruction.
- FCN-8 exhibited significantly lower segmentation quality compared to modern architectures.
- Dataset diversity and complexity had a substantial impact on model generalization.

---

## 🔬 Phase II — Architectural Enhancement & Ablation Study

Based on benchmarking results, **VGG16 + UNet++** was selected as the baseline architecture for further investigation.

Three architectural variants were developed and evaluated:

### 1. Deformable Convolution Encoder

Introduced adaptive receptive fields within the encoder to improve feature extraction for curved, occluded, and irregular lane structures.

### 2. Probabilistic Mask Attention Decoder

Integrated attention-driven feature refinement mechanisms to enhance spatial representation learning during mask generation.

### 3. Combined Architecture

Evaluated the joint effect of deformable convolutions and probabilistic attention within a single segmentation framework.

### Experimental Scope

Datasets:
- TuSimple
- CULane

Variants:
- Baseline VGG16 + UNet++
- Deformable Convolution Encoder
- Probabilistic Mask Attention Decoder
- Combined Architecture

Total Ablation Experiments: **6**

---

## 💡 Key Research Insight

Experimental observations suggest that architectural enhancements do not provide uniform benefits across datasets.

Adaptive receptive field learning through deformable convolutions appears most beneficial on challenging datasets containing:

- Curved lane structures
- Heavy shadows
- Partial lane occlusions
- Dense traffic environments

Conversely, improvements are limited on simpler highway datasets where baseline segmentation performance is already high.

This indicates that the effectiveness of advanced architectural modules is strongly dependent on dataset complexity and scene characteristics.

---

## 📁 Repository Structure

```text
Experiments/
├── Benchmarking/
│   ├── TuSimple/
│   ├── BDD100K/
│   ├── KITTI/
│   └── CULane/
│
└── Ablation-Study/
    ├── TuSimple/
    └── CULane/

Docs/
└── benchmarking_report.pdf

Results/
└── (under development)
```

---

## 🛠️ Technologies Used

- Python
- TensorFlow
- Keras
- OpenCV
- NumPy
- Matplotlib
- Jupyter Notebook

---

## 🚀 Future Work

- Multi-seed experimental validation for improved statistical reliability.
- Investigation of transformer-based segmentation architectures.
- Computational efficiency analysis including parameters, FLOPs, and inference speed.
- Cross-dataset generalization and domain adaptation studies.
- Real-time deployment optimization for autonomous driving applications.

---

## 👩‍💻 Author

**Kavya Tantuvay**

B.Tech, Computer Science Engineering

**Areas of Interest**
- Deep Learning
- Computer Vision
- Semantic Segmentation
- Autonomous Driving
- Machine Learning Research
