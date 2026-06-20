"""
src/inference_masked_cam.py

Inference WITH REAL MASKS + Grad-CAM + bounding box for dataset images.

- Uses the REAL lung mask (data/<ClassName>/masks/filename.png)
- Applies EXACTLY the same preprocessing as ChestXrayDataset:
    * Resize to 256x256
    * ToTensor
    * Apply mask: img * mask
    * Normalize mean=[0.5,0.5,0.5], std=[0.5,0.5,0.5]
- Loads best_model.pth from MODEL_DIR
- Runs Grad-CAM on the predicted class
- Overlays the heatmap on the original image
- Draws a red bounding box around the hottest region
- Saves result image to outputs/predictions/

Examples:

    # direct dataset path
    python src/inference_masked_cam.py --image "data/Normal/images/Normal-98.png"

    # or if test/Normal-98.png has the same filename as in data/Normal/images/
    python src/inference_masked_cam.py --image "test/Normal-98.png"
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from src.model import get_model
from src.gradcam import GradCAM
from utils.helpers import (
    get_device,
    MODEL_DIR,
    DATA_ROOT,
    CLASS_NAMES,
    PREDICTION_DIR,
    ensure_dirs,
)

IMG_SIZE = 256  # matches ChestXrayDataset(image_size)


# -------------------------------------------------------------------------
# Argument parsing
# -------------------------------------------------------------------------
def parse_args():
    parser = argparse.ArgumentParser(
        description="Masked Chest X-Ray Inference with Grad-CAM (dataset images)"
    )
    parser.add_argument(
        "--image",
        type=str,
        required=True,
        help=(
            "Path to an image. Can be either:\n"
            "- inside data/<ClassName>/images/, or\n"
            "- anywhere else (e.g. test/...), if the filename exists in data/<ClassName>/images/"
        ),
    )
    parser.add_argument(
        "--cam-threshold",
        type=float,
        default=0.3,
        help="Threshold on Grad-CAM heatmap (0-1) for drawing bounding box",
    )
    parser.add_argument(
        "--overlay-alpha",
        type=float,
        default=0.4,
        help="Blend factor between original image and heatmap overlay",
    )
    return parser.parse_args()


# -------------------------------------------------------------------------
# Helper: resolve image path to dataset image + class
# -------------------------------------------------------------------------
def _find_dataset_image_and_class(img_path: Path) -> tuple[Path, str]:
    """
    Resolve img_path to an actual dataset image under DATA_ROOT, and its class name.

    Cases:
      1) If img_path is already under DATA_ROOT/<ClassName>/images/, use that directly.
      2) Otherwise, search DATA_ROOT/<ClassName>/images/ for a file with the same name.
    """
    img_path = img_path.resolve()

    # Case 1: image actually lives under DATA_ROOT
    try:
        if DATA_ROOT.resolve() in img_path.parents:
            # Walk parents to find the class directory: DATA_ROOT / <ClassName> / images / file
            for parent in img_path.parents:
                # When parent.parent == DATA_ROOT, parent.name is the class name
                if parent.parent == DATA_ROOT.resolve():
                    class_name = parent.name
                    if class_name not in CLASS_NAMES:
                        break
                    return img_path, class_name
    except Exception:
        pass

    # Case 2: image is outside DATA_ROOT (e.g. test/). Search by filename.
    filename = img_path.name
    for cls in CLASS_NAMES:
        candidate = DATA_ROOT / cls / "images" / filename
        if candidate.exists():
            return candidate.resolve(), cls

    raise FileNotFoundError(
        f"Could not find a matching dataset image for filename '{img_path.name}' "
        f"under {DATA_ROOT}/<ClassName>/images/."
    )


# -------------------------------------------------------------------------
# Preprocessing with REAL mask (match ChestXrayDataset)
# -------------------------------------------------------------------------
def preprocess_with_real_mask(
    img_path: Path, device: torch.device, image_size: int = IMG_SIZE
):
    """
    Replicates ChestXrayDataset __getitem__ pipeline using the real mask.

    Steps:
      - Resolve img_path to the true dataset image + class name.
      - Load image (RGB)
      - Load mask from data/<ClassName>/masks/<filename>
      - Resize + ToTensor for both
      - Binarize mask > 0.5
      - img_masked = img * mask
      - Normalize(mean=[0.5]*3, std=[0.5]*3)
    """
    dataset_img_path, class_name = _find_dataset_image_and_class(img_path)

    if not dataset_img_path.exists():
        raise FileNotFoundError(f"Image not found in dataset: {dataset_img_path}")

    mask_path = DATA_ROOT / class_name / "masks" / dataset_img_path.name
    if not mask_path.exists():
        raise FileNotFoundError(f"Mask not found for image: {mask_path}")

    print(f"Resolved image: {dataset_img_path}")
    print(f"Class name:     {class_name}")
    print(f"Using mask:     {mask_path}")

    # Load PIL images
    img_pil = Image.open(dataset_img_path).convert("RGB")
    mask_pil = Image.open(mask_path).convert("L")  # single-channel

    # Same Resize + ToTensor as ChestXrayDataset.to_tensor
    to_tensor = T.Compose([
        T.Resize((image_size, image_size)),
        T.ToTensor(),
    ])

    img = to_tensor(img_pil)     # [3, H, W], 0-1
    mask = to_tensor(mask_pil)   # [1, H, W], 0-1

    # Binarize mask: {0,1}
    mask = (mask > 0.5).float()  # [1, H, W]

    # Apply mask to image (same as dataset: img * mask)
    img_masked = img * mask      # broadcast over channels

    # Normalize same as dataset.normalize
    normalize = T.Normalize(
        mean=[0.5, 0.5, 0.5],
        std=[0.5, 0.5, 0.5],
    )
    img_masked = normalize(img_masked)

    # Add batch dim and move to device
    tensor = img_masked.unsqueeze(0).to(device)  # [1,3,H,W]
    return img_pil, tensor, class_name


# -------------------------------------------------------------------------
# Model loading – same as evaluate.py
# -------------------------------------------------------------------------
def load_trained_model(device: torch.device):
    num_classes = len(CLASS_NAMES)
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
    with torch.no_grad():
        logits = model(img_tensor)  # [1, num_classes]
        probs = torch.softmax(logits, dim=1)[0]

    print("Raw logits:", logits.detach().cpu().numpy())
    print("Softmax probs:", probs.tolist())

    pred_idx = int(torch.argmax(probs).item())
    pred_class = CLASS_NAMES[pred_idx]
    confidence = float(probs[pred_idx].item())
    return pred_idx, pred_class, confidence, probs


# -------------------------------------------------------------------------
# Grad-CAM overlay + bounding box
# -------------------------------------------------------------------------
def generate_cam_overlay_with_box(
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
    device = next(model.parameters()).device

    # --- 1. Run Grad-CAM ---
    gradcam = GradCAM(model, target_layer_name="layer4")
    heatmap = gradcam.generate(img_tensor.to(device), target_class_idx)  # typically [H', W']

    # --- 2. Force into a clean 2D float32 numpy array ---
    if isinstance(heatmap, torch.Tensor):
        heatmap = heatmap.detach().cpu().numpy()

    heatmap = np.array(heatmap)
    print("GradCAM raw heatmap shape:", heatmap.shape, "dtype:", heatmap.dtype)

    # Handle possible shapes:
    # (H, W)               -> OK
    # (C, H, W)            -> average over channels -> (H, W)
    # (1, H, W) or (H, W,1)-> squeeze
    # (N, C, H, W), N=1    -> take [0], then reduce
    if heatmap.ndim == 4 and heatmap.shape[0] == 1:
        # (1, C, H, W) -> (C, H, W)
        heatmap = heatmap[0]

    if heatmap.ndim == 3:
        # If it's (C, H, W), average over channel dim 0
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

    # --- 3. Resize + colorize ---
    orig = np.array(orig_img.convert("RGB"))
    H, W = orig.shape[:2]

    heatmap_resized = cv2.resize(heatmap, (W, H))  # (H, W)
    heatmap_uint8 = np.uint8(255 * heatmap_resized)  # CV_8UC1
    heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)

    # Blend heatmap with original image
    overlay = cv2.addWeighted(heatmap_color, overlay_alpha, orig, 1 - overlay_alpha, 0)

    # --- 4. Bounding box from thresholded mask ---
    # You can lower threshold if box is missing, e.g. 0.2 instead of 0.3
    mask = heatmap_resized >= cam_threshold
    if np.any(mask):
        ys, xs = np.where(mask)
        x_min, x_max = int(xs.min()), int(xs.max())
        y_min, y_max = int(ys.min()), int(ys.max())
        print(f"Bounding box: ({x_min}, {y_min}) -> ({x_max}, {y_max})")

        overlay_bgr = cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR)
        cv2.rectangle(
            overlay_bgr,
            (x_min, y_min),
            (x_max, y_max),
            color=(0, 0, 255),
            thickness=2,
        )
    else:
        print("No strong activation region found above threshold; no bounding box drawn.")
        overlay_bgr = cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), overlay_bgr)

    return out_path


# -------------------------------------------------------------------------
# Main
# -------------------------------------------------------------------------
def main():
    args = parse_args()
    device = get_device()
    print(f"Using device: {device}")

    img_path = Path(args.image)

    # Make sure directories exist
    ensure_dirs()

    # Preprocess with REAL mask and same pipeline as dataset
    orig_img, img_tensor, class_name = preprocess_with_real_mask(img_path, device)

    # Load model
    model = load_trained_model(device)

    # Predict
    pred_idx, pred_class, confidence, probs = predict(model, img_tensor)

    print(f"\nImage:                  {img_path.name}")
    print(f"Resolved dataset class: {class_name}")
    print(f"Predicted class:        {pred_class}")
    print(f"Confidence:             {confidence:.4f}")

    # Generate Grad-CAM overlay with bounding box
    status_suffix = "normal" if pred_class == "Normal" else "abnormal"
    out_name = f"{Path(img_path).stem}_masked_cam_{status_suffix}.png"
    out_path = PREDICTION_DIR / out_name

    out_file = generate_cam_overlay_with_box(
        model=model,
        orig_img=orig_img,
        img_tensor=img_tensor,
        target_class_idx=pred_idx,
        out_path=out_path,
        overlay_alpha=args.overlay_alpha,
        cam_threshold=args.cam_threshold,
    )

    print(f"\nSaved Grad-CAM prediction image to: {out_file}")


if __name__ == "__main__":
    main()
