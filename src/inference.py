"""
src/inference.py

Run inference on a single X-ray image:
- Loads trained model (best_model.pth) like evaluate.py
- Predicts Normal / Abnormal + disease class + confidence
- Generates Grad-CAM heatmap and draws a red bounding box
- Saves result image to outputs/predictions/
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

import torch
import torchvision.transforms as T

# -------------------------------------------------------------------------
# Make "src" and "utils" importable when running as a script
# -------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from src.model import get_model
from src.gradcam import GradCAM
from utils.helpers import (
    get_device,
    ensure_dirs,
    MODEL_DIR,
    PREDICTION_DIR,
    CLASS_NAMES,
)

# Match dataset default image_size
IMG_SIZE = 256


# -------------------------------------------------------------------------
# Argument parsing
# -------------------------------------------------------------------------
def parse_args():
    parser = argparse.ArgumentParser(description="Chest X-Ray Inference")
    parser.add_argument(
        "--image",
        type=str,
        required=True,
        help="Path to the input X-ray image",
    )
    parser.add_argument(
        "--cam-threshold",
        type=float,
        default=0.3,
        help="Threshold on Grad-CAM heatmap for drawing bounding box",
    )
    parser.add_argument(
        "--overlay-alpha",
        type=float,
        default=0.4,
        help="Blend factor between original image and heatmap overlay",
    )
    return parser.parse_args()


# -------------------------------------------------------------------------
# Preprocessing – match ChestXrayDataset as closely as possible
# -------------------------------------------------------------------------
def preprocess_image(img_path: str, device: torch.device, image_size: int = IMG_SIZE):
    """
    Match the dataset pipeline:

    ChestXrayDataset does:
        to_tensor = Resize(image_size) + ToTensor()
        mask_tensor = same, then (mask > 0.5)
        img_masked = img * mask
        normalize(mean=[0.5,0.5,0.5], std=[0.5,0.5,0.5])

    For arbitrary test images we don't have lung masks,
    so we use an all-ones mask (equivalent to "full image is lung").
    """
    img_path = Path(img_path)
    orig_img = Image.open(img_path).convert("RGB")

    # Same as ChestXrayDataset.to_tensor
    to_tensor = T.Compose([
        T.Resize((image_size, image_size)),
        T.ToTensor(),
    ])

    img_tensor = to_tensor(orig_img)         # [3, H, W] in [0,1]

    # Dummy mask = ones everywhere, shape [1, H, W]
    mask = torch.ones(1, image_size, image_size)

    # Apply mask like in dataset: img * mask
    img_masked = img_tensor * mask          # broadcast mask over channels

    # Same normalization as dataset.normalize
    normalize = T.Normalize(
        mean=[0.5, 0.5, 0.5],
        std=[0.5, 0.5, 0.5],
    )
    img_masked = normalize(img_masked)

    # Add batch dimension
    tensor = img_masked.unsqueeze(0).to(device)  # [1, 3, H, W]

    return orig_img, tensor


# -------------------------------------------------------------------------
# Model loading – match evaluate.py logic
# -------------------------------------------------------------------------
def load_trained_model(device: torch.device):
    """
    Builds the model and loads weights from MODEL_DIR / 'best_model.pth',
    exactly like evaluate.py does.
    """
    num_classes = len(CLASS_NAMES)

    # Same as evaluate.py: pretrained=False
    model = get_model(num_classes=num_classes, pretrained=False)

    ckpt_path = MODEL_DIR / "best_model.pth"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found at {ckpt_path}")

    state_dict = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(state_dict)
    model = model.to(device)
    model.eval()

    print(f"Loaded checkpoint from: {ckpt_path}")
    return model


# -------------------------------------------------------------------------
# Prediction
# -------------------------------------------------------------------------
def predict(model: torch.nn.Module, img_tensor: torch.Tensor):
    """
    Runs the model on a single preprocessed tensor and returns:
    - predicted class name
    - confidence (softmax prob of predicted class)
    - full probability vector
    """
    with torch.no_grad():
        logits = model(img_tensor)  # [1, num_classes]
        probs = torch.softmax(logits, dim=1)[0]

    # Debug prints so we can see what's happening
    print("Raw logits:", logits.detach().cpu().numpy())
    print("Softmax probs:", probs.tolist())

    pred_idx = int(torch.argmax(probs).item())
    pred_class = CLASS_NAMES[pred_idx]
    confidence = float(probs[pred_idx].item())

    return pred_class, confidence, probs


# -------------------------------------------------------------------------
# Grad-CAM + overlay / bounding box
# -------------------------------------------------------------------------
def generate_cam_and_overlay(
    model: torch.nn.Module,
    orig_img: Image.Image,
    img_tensor: torch.Tensor,
    target_class_idx: int,
    out_path: Path,
    overlay_alpha: float = 0.4,
    cam_threshold: float = 0.3,
):
    """
    Uses Grad-CAM to generate a heatmap for the target_class_idx and overlays
    it on the original image, drawing a red bounding box around the most
    activated area (if any).
    """

    # Your GradCAM __init__ expects target_layer_name, not target_layer
    gradcam = GradCAM(model, target_layer_name="layer4")

    # Your GradCAM.generate does NOT accept target_class= keyword,
    # so we pass the class index positionally.
    heatmap = gradcam.generate(img_tensor, target_class_idx)  # could be [C,H,W] or [H,W]

    # ---- Safely convert to a 2D numpy float32 array ----
    if isinstance(heatmap, torch.Tensor):
        heatmap = heatmap.detach().cpu().numpy()

    heatmap = np.array(heatmap)

    # Handle shapes:
    # (H, W)               -> OK
    # (C, H, W) like (512, 7, 7)  -> average over channels -> (H, W)
    # (1, H, W) or (H, W, 1)      -> squeeze
    # (N, C, H, W) with N=1       -> take [0], then reduce channels
    if heatmap.ndim == 4 and heatmap.shape[0] == 1:
        # (1, C, H, W) -> (C, H, W)
        heatmap = heatmap[0]

    if heatmap.ndim == 3:
        # If it's (C, H, W) (like 512,7,7), average over channel dim 0
        # If it's (H, W, C), average over last dim
        if heatmap.shape[0] > 1 and heatmap.shape[1] == heatmap.shape[2]:
            # assume (C, H, W)
            heatmap = heatmap.mean(axis=0)
        elif heatmap.shape[-1] > 1 and heatmap.shape[0] == heatmap.shape[1]:
            # assume (H, W, C)
            heatmap = heatmap.mean(axis=-1)
        else:
            # fallback: average over first axis
            heatmap = heatmap.mean(axis=0)

    if heatmap.ndim != 2:
        raise ValueError(f"GradCAM heatmap must be 2D after processing, got shape {heatmap.shape}")

    heatmap = heatmap.astype(np.float32)
    h_min, h_max = float(heatmap.min()), float(heatmap.max())
    print(f"GradCAM heatmap stats: min={h_min:.4f}, max={h_max:.4f}")

    # Normalize to [0,1]
    if h_max > 0:
        heatmap = (heatmap - h_min) / (h_max - h_min + 1e-8)
    else:
        # All zeros: just keep zeros; we'll still make an overlay but no bbox
        heatmap = np.zeros_like(heatmap, dtype=np.float32)

    # Convert original image to numpy
    orig = np.array(orig_img.convert("RGB"))
    H, W = orig.shape[:2]

    # Resize CAM to original size
    heatmap_resized = cv2.resize(heatmap, (W, H))

    # Colorize heatmap (expects uint8 single-channel)
    heatmap_uint8 = np.uint8(255 * heatmap_resized)
    heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)

    overlay = cv2.addWeighted(heatmap_color, overlay_alpha, orig, 1 - overlay_alpha, 0)

    # ---- Bounding box from heatmap mask ----
    mask = heatmap_resized > cam_threshold
    if np.any(mask):
        ys, xs = np.where(mask)
        x_min, x_max = int(xs.min()), int(xs.max())
        y_min, y_max = int(ys.min()), int(ys.max())

        print(f"Bounding box: ({x_min}, {y_min}) -> ({x_max}, {y_max})")

        # red rectangle (BGR)
        cv2.rectangle(
            overlay,
            (x_min, y_min),
            (x_max, y_max),
            (0, 0, 255),
            thickness=2,
        )
    else:
        print("No strong activation region found above threshold; no bounding box drawn.")

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))

    return out_path


# -------------------------------------------------------------------------
# Main
# -------------------------------------------------------------------------
def main():
    args = parse_args()
    image_path = Path(args.image)
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    device = get_device()
    print(f"Using device: {device}")

    # Your helpers.ensure_dirs() sets up the directory structure
    ensure_dirs()

    # 1. Load model (same as evaluate.py)
    model = load_trained_model(device)

    # 2. Preprocess image (now matches dataset)
    orig_img, img_tensor = preprocess_image(str(image_path), device)

    # 3. Predict class
    pred_class, confidence, probs = predict(model, img_tensor)

    status = "Normal" if pred_class == "Normal" else "Abnormal"
    disease = None if status == "Normal" else pred_class

    print(f"\nPrediction for {image_path.name}:")
    print(f"Status:    {status}")
    if disease is not None:
        print(f"Disease:   {disease}")
    print(f"Confidence: {confidence:.4f}")

    # 4. Grad-CAM + bounding box
    pred_idx = CLASS_NAMES.index(pred_class)

    status_suffix = "normal" if status == "Normal" else "abnormal"
    out_name = f"{image_path.stem}_pred_{status_suffix}.png"
    out_path = PREDICTION_DIR / out_name

    out_file = generate_cam_and_overlay(
        model=model,
        orig_img=orig_img,
        img_tensor=img_tensor,
        target_class_idx=pred_idx,
        out_path=out_path,
        overlay_alpha=args.overlay_alpha,
        cam_threshold=args.cam_threshold,
    )

    print(f"\nSaved prediction image with Grad-CAM to: {out_file}")


if __name__ == "__main__":
    main()
