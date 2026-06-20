"""
src/gradcam.py

Implements a simple Grad-CAM for ResNet18 to localize disease regions.

Usage:
    gradcam = GradCAM(model, target_layer_name="layer4")
    heatmap = gradcam.generate(input_tensor, class_idx)
"""

from typing import Optional

import cv2
import numpy as np
import torch
import torch.nn as nn


class GradCAM:
    """
    Simple Grad-CAM implementation for CNN models.

    For ResNet18, using target_layer_name = "layer4" works well.
    """

    def __init__(self, model: nn.Module, target_layer_name: str = "layer4"):
        self.model = model
        self.model.eval()

        # target_layer is something like model.layer4 for ResNet18
        self.target_layer = getattr(self.model, target_layer_name)

        self.activations = None   # will store conv feature maps
        self.gradients = None     # will store gradients wrt conv feature maps

        # Register hooks to capture activations and gradients
        def forward_hook(module, input, output):
            # output shape: [B, C, H, W]
            self.activations = output.detach()

        def backward_hook(module, grad_in, grad_out):
            # grad_out[0] shape: [B, C, H, W]
            self.gradients = grad_out[0].detach()

        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_backward_hook(backward_hook)  # ok for now

    def generate(self, input_tensor: torch.Tensor, class_idx: Optional[int] = None):
        """
        Generate a Grad-CAM heatmap for a single image.

        Args:
            input_tensor: tensor of shape [1, 3, H, W].
            class_idx:    target class index. If None, use the predicted class.

        Returns:
            heatmap: numpy array of shape [H', W'] with values in [0, 1],
                     where H' and W' are the spatial dims of the target layer.
        """
        device = next(self.model.parameters()).device
        input_tensor = input_tensor.to(device)

        # Forward pass
        output = self.model(input_tensor)  # [1, num_classes]
        if class_idx is None:
            class_idx = output.argmax(dim=1).item()

        # Zero gradients, backward on the chosen class score
        self.model.zero_grad()
        target_score = output[0, class_idx]
        target_score.backward()

        # Get gradients and activations from hooks
        # Shapes: [B, C, H', W']
        gradients = self.gradients
        activations = self.activations

        if gradients is None or activations is None:
            raise RuntimeError("Gradients or activations not captured by hooks.")

        # We assume batch size = 1, so take index 0
        gradients = gradients[0]   # [C, H', W']
        activations = activations[0]  # [C, H', W']

        # Global average pooling over spatial dimensions to get weights: [C]
        weights = gradients.mean(dim=(1, 2))  # [C]

        # Weighted sum of activations: sum_i (w_i * A_i)
        cam = torch.zeros(activations.shape[1:], dtype=torch.float32, device=device)  # [H', W']
        for i, w in enumerate(weights):
            cam += w * activations[i, :, :]

        # ReLU: only positive contributions
        cam = torch.relu(cam)

        # Normalize cam to [0,1]
        cam_min = cam.min()
        cam = cam - cam_min
        cam_max = cam.max()
        if cam_max > 0:
            cam = cam / cam_max

        # Move to CPU and convert to numpy 2D array
        heatmap = cam.detach().cpu().numpy()  # [H', W']

        return heatmap

    @staticmethod
    def heatmap_to_bounding_box(
        heatmap: np.ndarray,
        orig_image: np.ndarray,
        threshold: float = 0.5,
    ):
        """
        Convert a Grad-CAM heatmap into a bounding box drawn on the image.

        Args:
            heatmap:    numpy array [H, W] with values in [0,1].
            orig_image: original image as BGR numpy array (OpenCV format).
            threshold:  fraction of max heat value to keep as "hot" region.

        Returns:
            image_with_box: image with red rectangle drawn (if any region detected).
        """
        h, w = orig_image.shape[:2]

        # Resize heatmap to original image size
        heatmap_resized = cv2.resize(heatmap, (w, h))

        # Threshold to get binary mask of strongest regions
        mask = heatmap_resized >= threshold

        if not np.any(mask):
            # No strong activation found; return original image
            return orig_image

        # Find bounding box around non-zero region
        ys, xs = np.where(mask)
        x_min, x_max = xs.min(), xs.max()
        y_min, y_max = ys.min(), ys.max()

        # Draw red rectangle
        image_with_box = orig_image.copy()
        cv2.rectangle(
            image_with_box,
            (x_min, y_min),
            (x_max, y_max),
            color=(0, 0, 255),  # Red in BGR
            thickness=2,
        )

        return image_with_box
