"""
utils/helpers.py

General helper utilities used across the project.
"""

from pathlib import Path
import torch

# Root of this project (Chest_X-Ray/)
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Data and output directories derived from project root
DATA_ROOT = PROJECT_ROOT / "data"
OUTPUT_ROOT = PROJECT_ROOT / "outputs"
MODEL_DIR = OUTPUT_ROOT / "saved_models"
PREDICTION_DIR = OUTPUT_ROOT / "predictions"

# Class names used throughout the project
CLASS_NAMES = ["COVID", "Normal", "Lung_Opacity", "Viral Pneumonia"]


def get_device() -> torch.device:
    """
    Return the best available device (GPU if available, otherwise CPU).
    """
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def ensure_dirs():
    """
    Ensure that the main output directories exist.
    Call this once in train/inference scripts.
    """
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    PREDICTION_DIR.mkdir(parents=True, exist_ok=True)
