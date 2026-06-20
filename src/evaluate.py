"""
src/evaluate.py

Loads the best saved model and evaluates it on the validation set.
Prints classification report and confusion matrix.
"""

import torch
from sklearn.metrics import classification_report, confusion_matrix

from src.dataset import create_dataloaders
from src.model import get_model
from utils.helpers import get_device, MODEL_DIR, CLASS_NAMES


def main():
    device = get_device()
    print(f"Using device: {device}")

    # Rebuild loaders with same splitting as train.py
    _, val_loader = create_dataloaders()

    # Load model
    model = get_model(num_classes=4, pretrained=False)
    model.load_state_dict(
        torch.load(MODEL_DIR / "best_model.pth", map_location=device)
    )
    model = model.to(device)
    model.eval()

    all_preds = []
    all_labels = []

    with torch.no_grad():
        for images, labels, _ in val_loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            _, predicted = torch.max(outputs, 1)

            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    print("\nClassification Report:")
    print(classification_report(all_labels, all_preds, target_names=CLASS_NAMES))

    print("\nConfusion Matrix:")
    print(confusion_matrix(all_labels, all_preds))


if __name__ == "__main__":
    main()
