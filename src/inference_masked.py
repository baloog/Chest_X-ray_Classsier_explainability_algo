"""
src/inference_masked.py

Inference script for images INSIDE the training/validation dataset.

- Uses the REAL lung mask (data/<ClassName>/masks/filename.png)
- Applies EXACTLY the same preprocessing as ChestXrayDataset:
    * Resize to 256x256
    * ToTensor
    * Apply mask: img * mask
    * Normalize mean=[0.5,0.5,0.5], std=[0.5,0.5,0.5]
- Loads best_model.pth from MODEL_DIR
- Prints predicted class + confidence + full softmax probs

Examples:

    # direct dataset path
    python src/inference_masked.py --image "data/Normal/images/Normal-98.png"

    # or a test image with the same filename as a dataset image
    python src/inference_masked.py --image "test/Normal-98.png"
"""

import argparse
import sys
from pathlib import Path

import torch
import torchvision.transforms as T
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from src.model import get_model
from utils.helpers import (
    get_device,
    MODEL_DIR,
    DATA_ROOT,
    CLASS_NAMES,
)

IMG_SIZE = 256  # matches ChestXrayDataset(image_size)


def parse_args():
    parser = argparse.ArgumentParser(description="Masked Chest X-Ray Inference (dataset images)")
    parser.add_argument(
        "--image",
        type=str,
        required=True,
        help="Path to an image. Can be either:\n"
             "- inside data/<ClassName>/images/, or\n"
             "- anywhere else (e.g. test/...), if the filename exists in data/<ClassName>/images/",
    )
    return parser.parse_args()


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
        # Check if DATA_ROOT is an ancestor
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
        # fall through to search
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


def preprocess_with_real_mask(img_path: Path, device: torch.device, image_size: int = IMG_SIZE):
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
    # Resolve to actual dataset image and class
    dataset_img_path, class_name = _find_dataset_image_and_class(img_path)

    if not dataset_img_path.exists():
        raise FileNotFoundError(f"Image not found in dataset: {dataset_img_path}")

    # Mask path: data/<ClassName>/masks/<filename>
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


def load_trained_model(device: torch.device):
    """
    Same loading logic as evaluate.py:
    - get_model(num_classes=len(CLASS_NAMES), pretrained=False)
    - load_state_dict from MODEL_DIR / 'best_model.pth'
    """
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


def predict(model: torch.nn.Module, img_tensor: torch.Tensor):
    """
    Run forward pass and return:
      - predicted class name
      - confidence
      - softmax probabilities
    """
    with torch.no_grad():
        logits = model(img_tensor)  # [1, num_classes]
        probs = torch.softmax(logits, dim=1)[0]

    print("Raw logits:", logits.detach().cpu().numpy())
    print("Softmax probs:", probs.tolist())

    pred_idx = int(torch.argmax(probs).item())
    pred_class = CLASS_NAMES[pred_idx]
    confidence = float(probs[pred_idx].item())
    return pred_class, confidence, probs


def main():
    args = parse_args()
    device = get_device()
    print(f"Using device: {device}")

    img_path = Path(args.image)

    # Preprocess with REAL mask and same pipeline as dataset
    _, img_tensor, class_name = preprocess_with_real_mask(img_path, device)

    # Load model
    model = load_trained_model(device)

    # Predict
    pred_class, confidence, probs = predict(model, img_tensor)

    print(f"\nImage:                 {img_path.name}")
    print(f"Resolved dataset class: {class_name}")
    print(f"Predicted class:        {pred_class}")
    print(f"Confidence:             {confidence:.4f}")


if __name__ == "__main__":
    main()
