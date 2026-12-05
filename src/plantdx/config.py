"""Central place for paths and settings, so every script agrees on them."""

from pathlib import Path

import torch

# Project root = two folders above this file (src/plantdx/config.py -> project/)
ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PV_DIR = DATA_DIR / "plantvillage"      # unzipped PlantVillage "color" images
PLANTDOC_DIR = DATA_DIR / "plantdoc"     # leaf crops cut out of real field photos
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

# Model settings
MODEL_NAME = "efficientnet_b0.ra_in1k"  # small, fast CNN pre-trained on ImageNet (from timm)
IMAGE_SIZE = 224                         # the size EfficientNet-B0 was trained at
SEED = 42


def get_device() -> torch.device:
    """Use the Apple-silicon GPU (MPS) if present, then CUDA, otherwise the CPU."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")
