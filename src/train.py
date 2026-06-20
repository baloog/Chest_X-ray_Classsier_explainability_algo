"""
src/train.py

Main training script:
- Builds dataloaders (train + validation)
- Creates model (ResNet18)
- Trains for several epochs
- Saves best model based on validation accuracy
"""

import torch
import torch.nn as nn
from torch.optim import Adam
from tqdm import tqdm

from src.dataset import create_dataloaders
from src.model import get_model
from utils.helpers import get_device, ensure_dirs, MODEL_DIR


def train_one_epoch(model, loader, criterion, optimizer, device):
    """
    Train for a single epoch.

    Returns:
        epoch_loss, epoch_accuracy
    """
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    loop = tqdm(loader, desc="Training", ncols=90)

    for images, labels, _ in loop:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

        loop.set_postfix(loss=loss.item())

    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc


def validate_one_epoch(model, loader, criterion, device):
    """
    Validate for a single epoch.

    Returns:
        epoch_loss, epoch_accuracy
    """
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    loop = tqdm(loader, desc="Validating", ncols=90)

    with torch.no_grad():
        for images, labels, _ in loop:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

            loop.set_postfix(loss=loss.item())

    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc


def main():
    ensure_dirs()
    device = get_device()
    print(f"Using device: {device}")

    # Hyperparameters
    batch_size = 16
    image_size = 256
    num_epochs = 15
    learning_rate = 1e-4

    # Data
    train_loader, val_loader = create_dataloaders(
        batch_size=batch_size, image_size=image_size
    )

    # Model, loss, optimizer
    model = get_model(num_classes=4, pretrained=True, freeze_backbone=False)
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = Adam(model.parameters(), lr=learning_rate)

    best_val_acc = 0.0
    best_model_path = MODEL_DIR / "best_model.pth"

    for epoch in range(num_epochs):
        print(f"\nEpoch {epoch + 1}/{num_epochs}")

        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )
        val_loss, val_acc = validate_one_epoch(
            model, val_loader, criterion, device
        )

        print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}")
        print(f"Val   Loss: {val_loss:.4f} | Val   Acc: {val_acc:.4f}")

        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), best_model_path)
            print(f"🔥 New best model saved to {best_model_path}")

    print("\nTraining finished.")
    print(f"Best validation accuracy: {best_val_acc:.4f}")


if __name__ == "__main__":
    main()
