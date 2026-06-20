"""
src/model.py

Defines the classification model used for chest X-ray analysis.
We use ResNet18 with the final layer adapted to 4 classes.

This module exposes:
    get_model(num_classes=4, pretrained=True, freeze_backbone=False)
"""

import torch.nn as nn
from torchvision import models


def get_model(
    num_classes: int = 4,
    pretrained: bool = True,
    freeze_backbone: bool = False,
) -> nn.Module:
    """
    Create a ResNet18 model adapted for our classification task.

    Args:
        num_classes:     number of output classes (4 in this project).
        pretrained:      whether to load ImageNet pretrained weights.
        freeze_backbone: if True, only the final layer is trainable.

    Returns:
        A PyTorch nn.Module ready for training/inference.
    """
    model = models.resnet18(pretrained=pretrained)

    # Optionally freeze all layers before the final FC
    if freeze_backbone:
        for param in model.parameters():
            param.requires_grad = False

    # Replace final classification layer
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)

    return model
