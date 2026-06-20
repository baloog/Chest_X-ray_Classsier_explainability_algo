"""
src/dataset.py

Defines the ChestXrayDataset and helper functions to build
train/validation splits using images + masks.

This dataset:
- Loads X-ray images and their corresponding lung masks.
- Applies optional data augmentation.
- Applies lung mask to the image so the model focuses on lungs.
"""

import os
import random
from glob import glob
from typing import List, Tuple

import numpy as np
from PIL import Image

import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms.functional as F
import torchvision.transforms as T
from sklearn.model_selection import train_test_split

from utils.helpers import DATA_ROOT, CLASS_NAMES


Sample = Tuple[str, str, int]  # (image_path, mask_path, label_index)


def build_samples() -> Tuple[List[Sample], List[str]]:
    """
    Scan the data/ folder and create a list of (image_path, mask_path, label_index).

    Expected structure:
        data/
            COVID/
                images/
                masks/
            Normal/
                images/
                masks/
            Lung_Opacity/
                images/
                masks/
            Viral Pneumonia/
                images/
                masks/
    """
    samples: List[Sample] = []
    class_to_label = {name: idx for idx, name in enumerate(CLASS_NAMES)}

    for cls in CLASS_NAMES:
        class_dir = DATA_ROOT / cls
        img_dir = class_dir / "images"
        mask_dir = class_dir / "masks"

        # Support PNG/JPG/JPEG
        image_files = (
            glob(str(img_dir / "*.png"))
            + glob(str(img_dir / "*.jpg"))
            + glob(str(img_dir / "*.jpeg"))
        )

        for img_path in image_files:
            filename = os.path.basename(img_path)
            mask_path = mask_dir / filename

            if not mask_path.exists():
                # If there is no matching mask, skip this sample
                continue

            label = class_to_label[cls]
            samples.append((img_path, str(mask_path), label))

    return samples, CLASS_NAMES


class ChestXrayDataset(Dataset):
    """
    PyTorch Dataset for chest X-ray classification with masks.

    Returns:
        image_masked: Tensor, shape [3, H, W] - lung area only
        label:        int class index
        mask_tensor:  Tensor, shape [1, H, W] - binary lung mask
    """

    def __init__(
        self,
        samples: List[Sample],
        image_size: int = 256,
        train: bool = True,
    ):
        self.samples = samples
        self.train = train
        self.image_size = image_size

        # Resize and convert to tensor
        self.to_tensor = T.Compose(
            [T.Resize((image_size, image_size)), T.ToTensor()]
        )

        # Normalization for images (simple 0.5 mean/std per channel)
        self.normalize = T.Normalize(mean=[0.5, 0.5, 0.5],
                                     std=[0.5, 0.5, 0.5])

    def __len__(self) -> int:
        return len(self.samples)

    def _augment(self, img: Image.Image, mask: Image.Image):
        """
        Apply simple, consistent data augmentation to both image and mask.
        Operations:
            - Random horizontal flip
            - Random small rotation
        """
        # Random horizontal flip
        if self.train and random.random() < 0.5:
            img = F.hflip(img)
            mask = F.hflip(mask)

        # Random rotation between -5 and 5 degrees
        if self.train:
            angle = random.uniform(-5, 5)
            img = F.rotate(img, angle)
            mask = F.rotate(mask, angle)

        return img, mask

    def __getitem__(self, idx: int):
        img_path, mask_path, label = self.samples[idx]

        # Load PIL images
        img = Image.open(img_path).convert("RGB")
        mask = Image.open(mask_path).convert("L")  # single channel

        # Apply same augmentations to both
        img, mask = self._augment(img, mask)

        # Resize + to tensor
        img = self.to_tensor(img)     # [3, H, W], values in [0, 1]
        mask = self.to_tensor(mask)   # [1, H, W], grayscale [0, 1]

        # Binarize mask to {0,1}
        mask = (mask > 0.5).float()

        # Apply mask to image: keep only lung area
        img_masked = img * mask  # broadcast mask [1,H,W] over [3,H,W]

        # Normalize image
        img_masked = self.normalize(img_masked)

        label_tensor = torch.tensor(label, dtype=torch.long)

        return img_masked, label_tensor, mask


def create_dataloaders(
    batch_size: int = 16,
    image_size: int = 256,
    val_ratio: float = 0.2,
    num_workers: int = 2,
):
    """
    Build train and validation DataLoaders.

    Args:
        batch_size:  number of images per batch.
        image_size:  resize dimension (H=W=image_size).
        val_ratio:   fraction of data reserved for validation.
        num_workers: PyTorch DataLoader workers.

    Returns:
        train_loader, val_loader
    """
    all_samples, _ = build_samples()
    labels = [s[2] for s in all_samples]

    train_samples, val_samples = train_test_split(
        all_samples,
        test_size=val_ratio,
        random_state=42,
        stratify=labels,
    )

    train_dataset = ChestXrayDataset(
        train_samples, image_size=image_size, train=True
    )
    val_dataset = ChestXrayDataset(
        val_samples, image_size=image_size, train=False
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    return train_loader, val_loader
