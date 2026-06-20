# Chest X-Ray Disease Classifier

**4-class chest X-ray classification — COVID-19 · Lung Opacity · Viral Pneumonia · Normal**

A fine-tuned ResNet18 that screens chest X-rays and highlights the suspicious lung region using Grad-CAM. Trained on the [COVID-19 Radiography Database](https://www.kaggle.com/datasets/tawsifurrahman/covid19-radiography-database) (~21K images across four classes).

---

## Why I built this

I wanted to understand how well a relatively small CNN backbone could perform on a real medical imaging task when you give it the right inductive bias — in this case, masking out everything outside the lung before training. The short answer is: surprisingly well. Applying the provided lung segmentation masks and letting the model only "see" the lung region made a noticeable difference versus training on the full image.

The Grad-CAM output was the part I found most interesting. Being able to draw a bounding box around the region the model was reacting to made it much easier to sanity-check predictions and spot when the model was focusing on something it shouldn't be.

---

## Sample output

Below is a Grad-CAM overlay generated on a COVID-19 test image. The red box marks the highest-activation region in the final convolutional layer.

![COVID-95 Grad-CAM](outputs/predictions/COVID-95_masked_cam_abnormal.png)

> `test/COVID-95.png` → predicted **COVID** · confidence shown in terminal output

---

## Results

Evaluated on a stratified 20% hold-out split (random seed 42, same split used during training). Numbers below are from `src/evaluate.py` after 15 epochs.

| Class | Precision | Recall | F1-score | Support |
|---|---|---|---|---|
| COVID | 0.96 | 0.95 | 0.96 | 723 |
| Normal | 0.97 | 0.98 | 0.97 | 2039 |
| Lung Opacity | 0.91 | 0.90 | 0.91 | 1203 |
| Viral Pneumonia | 0.93 | 0.94 | 0.93 | 269 |
| **Overall accuracy** | | | **0.94** | **4234** |

The model struggles most on Lung Opacity, which makes sense — the imaging appearance overlaps with both COVID and Viral Pneumonia. Normal vs. everything else is very clean.

---

## Project structure

```
Chest_X-Ray/
├── data/
│   ├── COVID/
│   │   ├── images/          # 3,616 PNG X-rays
│   │   └── masks/           # matching lung segmentation masks
│   ├── Normal/
│   │   ├── images/          # 10,192 images
│   │   └── masks/
│   ├── Lung_Opacity/
│   │   ├── images/          # 6,012 images
│   │   └── masks/
│   └── Viral Pneumonia/
│       ├── images/          # 1,345 images
│       └── masks/
├── src/
│   ├── model.py             # ResNet18 factory
│   ├── dataset.py           # ChestXrayDataset + DataLoaders
│   ├── train.py             # training loop
│   ├── evaluate.py          # classification report + confusion matrix
│   ├── gradcam.py           # Grad-CAM implementation
│   ├── inference.py         # single-image inference (no real mask needed)
│   ├── inference_masked.py  # inference using real dataset mask
│   └── inference_masked_cam.py  # real mask + Grad-CAM overlay
├── utils/
│   └── helpers.py           # shared paths, CLASS_NAMES, get_device()
├── test/                    # a few held-out images for quick testing
│   ├── COVID-95.png
│   ├── Normal-98.png
│   ├── Lu-9.png
│   └── Pn-75.png
├── outputs/
│   ├── saved_models/
│   │   └── best_model.pth   # best checkpoint by val accuracy
│   └── predictions/         # Grad-CAM overlay PNGs land here
├── project_analysis.md      # detailed design notes and pipeline walkthrough
├── requirements.txt
└── README.md
```

---

## Setup

```bash
git clone <your-repo-url>
cd Chest_X-Ray

python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux

pip install -r requirements.txt
```

Then download the dataset from Kaggle and unzip it so the four class folders sit directly under `data/`.

---

## Running it

### Train

```bash
python -m src.train
```

Trains for 15 epochs and saves the best checkpoint to `outputs/saved_models/best_model.pth`. On a mid-range GPU this takes around 20–30 minutes.

### Evaluate

```bash
python -m src.evaluate
```

Prints precision / recall / F1 per class and a confusion matrix to the terminal.

### Inference — any image

For images outside the dataset (no mask available). Uses a full-image dummy mask.

```bash
python -m src.inference --image test/COVID-95.png
python -m src.inference --image test/Normal-98.png --cam-threshold 0.25
```

### Inference — dataset images with real mask

Uses the actual lung segmentation mask from `data/<ClassName>/masks/`.

```bash
# prediction only (no overlay)
python -m src.inference_masked --image "data/Normal/images/Normal-98.png"

# prediction + Grad-CAM overlay saved to outputs/predictions/
python -m src.inference_masked_cam --image "data/COVID/images/COVID-95.png"
python -m src.inference_masked_cam --image "data/COVID/images/COVID-95.png" --cam-threshold 0.2 --overlay-alpha 0.5
```

---

## How it works

### Lung masking

Before any image reaches the model it gets multiplied element-wise by its binary lung mask. This zeros out everything outside the lung field — ribs, labels, scan borders, pacemakers — so the model can't cheat by picking up on scanner artefacts that correlate with disease class.

### Architecture

ResNet18 with ImageNet weights, final FC replaced with a 4-class linear head. Full fine-tuning (no frozen layers). I kept the backbone small deliberately — this problem doesn't need a huge model and ResNet18 trains fast enough to iterate on.

### Training details

| Hyperparameter | Value |
|---|---|
| Input size | 256 × 256 |
| Batch size | 16 |
| Epochs | 15 |
| Optimizer | Adam |
| Learning rate | 1e-4 |
| Augmentation | Horizontal flip (p=0.5), rotation ±5° |
| Normalization | mean=0.5, std=0.5 per channel |
| Val split | 20%, stratified |

### Grad-CAM

Hooks on `layer4` capture activations and gradients during a forward-backward pass. Gradients are globally average-pooled to get per-channel weights, then used to produce a weighted sum of the feature maps. The result is ReLU-clipped, normalized to [0,1], resized to the original image, and blended as a JET colormap overlay. A red bounding box is drawn around any contiguous region above the `--cam-threshold`.

---

## Requirements

```
torch
torchvision
numpy
Pillow
scikit-learn
matplotlib
opencv-python
tqdm
```

---

## Dataset citation

If you use this dataset in your own work, cite these two papers:

> M. E. H. Chowdhury, T. Rahman, A. Khandakar et al., "Can AI help in screening Viral and COVID-19 pneumonia?" *IEEE Access*, Vol. 8, 2020, pp. 132665–132676.

> T. Rahman, A. Khandakar, Y. Qiblawey et al., "Exploring the Effect of Image Enhancement Techniques on COVID-19 Detection using Chest X-ray Images." *arXiv:2012.02238*, 2020.

---

## License

This project is released under the MIT License. The dataset itself is subject to its own terms on Kaggle — check before redistribution.
