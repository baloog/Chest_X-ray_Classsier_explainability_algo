# Chest X-Ray Disease Classification

A PyTorch project for classifying chest X-ray images into four categories — COVID-19, Normal, Lung Opacity, and Viral Pneumonia — using a fine-tuned ResNet18 with lung-mask preprocessing and Grad-CAM explainability.

---

## Table of Contents

- [Overview](#overview)
- [Dataset](#dataset)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
  - [Train](#train)
  - [Evaluate](#evaluate)
  - [Inference (arbitrary image)](#inference-arbitrary-image)
  - [Inference with real mask (dataset images)](#inference-with-real-mask-dataset-images)
  - [Inference with real mask + Grad-CAM](#inference-with-real-mask--grad-cam)
- [Model Architecture](#model-architecture)
- [Preprocessing Pipeline](#preprocessing-pipeline)
- [Explainability: Grad-CAM](#explainability-grad-cam)
- [Citation](#citation)

---

## Overview

This project trains a convolutional neural network to screen chest X-rays for pulmonary disease. The key design decisions are:

- **Lung-mask masking** — each training image is multiplied by its segmentation mask before being fed to the network, forcing the model to focus on the lung region and ignore irrelevant anatomy.
- **Transfer learning** — ResNet18 pretrained on ImageNet, with the final fully-connected layer replaced for 4-class output.
- **Grad-CAM visualization** — gradient-weighted class activation maps highlight the spatial regions that drove each prediction, with an optional bounding box drawn around the hottest activation region.

---

## Dataset

**COVID-19 Radiography Database** — assembled by researchers from Qatar University, the University of Dhaka, and collaborators from Pakistan and Malaysia.

| Class | Images |
|---|---|
| COVID-19 | 3,616 |
| Normal | 10,192 |
| Lung Opacity (non-COVID infection) | 6,012 |
| Viral Pneumonia | 1,345 |

Each class directory contains an `images/` folder and a `masks/` folder with matching lung segmentation masks. All images are 299 × 299 PNG files.

The dataset is available on [Kaggle](https://www.kaggle.com/datasets/tawsifurrahman/covid19-radiography-database).

---

## Project Structure

```
Chest_X-Ray/
├── data/
│   ├── COVID/
│   │   ├── images/
│   │   └── masks/
│   ├── Normal/
│   │   ├── images/
│   │   └── masks/
│   ├── Lung_Opacity/
│   │   ├── images/
│   │   └── masks/
│   └── Viral Pneumonia/
│       ├── images/
│       └── masks/
├── src/
│   ├── dataset.py              # ChestXrayDataset + DataLoader factory
│   ├── model.py                # ResNet18 model factory
│   ├── train.py                # Training loop
│   ├── evaluate.py             # Validation metrics
│   ├── gradcam.py              # Grad-CAM implementation
│   ├── inference.py            # Inference on arbitrary images
│   ├── inference_masked.py     # Inference on dataset images (real mask, no CAM)
│   └── inference_masked_cam.py # Inference on dataset images (real mask + Grad-CAM)
├── utils/
│   └── helpers.py              # Shared paths, device selection, CLASS_NAMES
├── outputs/
│   ├── saved_models/           # best_model.pth saved here after training
│   └── predictions/            # Grad-CAM overlay images saved here
├── requirements.txt
└── README.md
```

---

## Installation

Python 3.10+ is recommended. A virtual environment is strongly advised.

```bash
# Create and activate a virtual environment
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # macOS / Linux

# Install dependencies
pip install -r requirements.txt
```

`requirements.txt` includes: `torch`, `torchvision`, `numpy`, `Pillow`, `scikit-learn`, `matplotlib`, `opencv-python`, `tqdm`.

---

## Usage

All scripts are run from the **project root** (`Chest_X-Ray/`).

### Train

```bash
python -m src.train
```

Trains ResNet18 for 15 epochs (batch size 16, lr 1e-4, Adam optimizer). The best checkpoint by validation accuracy is saved to `outputs/saved_models/best_model.pth`.

### Evaluate

```bash
python -m src.evaluate
```

Loads `best_model.pth` and runs it on the validation split. Prints a per-class classification report (precision, recall, F1) and a confusion matrix.

### Inference (arbitrary image)

Use this script for X-ray images that are **not** part of the training dataset. A dummy all-ones mask is applied (equivalent to using the full image as the lung region).

```bash
python -m src.inference --image path/to/xray.png
```

Optional flags:

| Flag | Default | Description |
|---|---|---|
| `--cam-threshold` | `0.3` | Grad-CAM heatmap threshold for bounding box |
| `--overlay-alpha` | `0.4` | Blend weight of the heatmap overlay |

The annotated result image is saved to `outputs/predictions/`.

### Inference with real mask (dataset images)

Use this script for images that **exist** in `data/<ClassName>/images/`. The matching lung mask is loaded automatically and applied exactly as in training.

```bash
# Direct path inside the dataset
python -m src.inference_masked --image "data/Normal/images/Normal-98.png"

# Or pass just the filename — the class folder is resolved automatically
python -m src.inference_masked --image "test/Normal-98.png"
```

### Inference with real mask + Grad-CAM

Same as above but also generates a Grad-CAM heatmap overlay and saves it to `outputs/predictions/`.

```bash
python -m src.inference_masked_cam --image "data/COVID/images/COVID-1.png"
python -m src.inference_masked_cam --image "data/COVID/images/COVID-1.png" --cam-threshold 0.2 --overlay-alpha 0.5
```

---

## Model Architecture

- **Backbone:** ResNet18 (ImageNet pretrained weights)
- **Head:** Linear layer replacing the final FC → 4 output classes
- **Classes:** `COVID`, `Normal`, `Lung_Opacity`, `Viral Pneumonia`
- **Loss:** CrossEntropyLoss
- **Optimizer:** Adam (lr = 1e-4)
- **Epochs:** 15 | **Batch size:** 16 | **Input size:** 256 × 256

The backbone can be frozen during training by setting `freeze_backbone=True` in `get_model()` (useful for quick feature-extraction runs).

---

## Preprocessing Pipeline

Every image goes through the following steps, identical at train and inference time:

1. **Load** image as RGB, mask as grayscale.
2. **Augment** (train only): random horizontal flip (p = 0.5), random rotation +/-5 degrees. The same transform is applied to both image and mask.
3. **Resize** to 256 x 256.
4. **Convert** to tensor ([0, 1] range).
5. **Binarize** mask (threshold 0.5 → {0, 1}).
6. **Apply mask:** `image_masked = image × mask` — pixels outside the lung region become zero.
7. **Normalize:** mean = [0.5, 0.5, 0.5], std = [0.5, 0.5, 0.5].

---

## Explainability: Grad-CAM

[src/gradcam.py](src/gradcam.py) implements Grad-CAM targeting ResNet18's `layer4` (the final convolutional block). For each inference:

1. A forward pass computes class logits; gradients of the target class score flow back to `layer4`.
2. The global-average-pooled gradients weight each channel's feature map.
3. The weighted sum is ReLU-clipped and normalized to [0, 1].
4. The resulting heatmap is upsampled to the original image resolution and rendered as a JET colormap overlay.
5. A red bounding box is drawn around the contiguous region above `--cam-threshold`.

---

## Citation

If you use the dataset, please cite the following papers:

> M. E. H. Chowdhury, T. Rahman, A. Khandakar et al., "Can AI help in screening Viral and COVID-19 pneumonia?" *IEEE Access*, Vol. 8, 2020, pp. 132665-132676.

> T. Rahman, A. Khandakar, Y. Qiblawey et al., "Exploring the Effect of Image Enhancement Techniques on COVID-19 Detection using Chest X-ray Images." *arXiv preprint arXiv:2012.02238*, 2020.
