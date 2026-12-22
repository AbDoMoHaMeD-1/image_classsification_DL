"""Paths and image preparation shared by training and evaluation."""

from pathlib import Path

import torch
from torchvision import transforms


PROJECT_FOLDER = Path(__file__).resolve().parents[1]
DATA_FOLDER = PROJECT_FOLDER / "dataset" / "processed"
CHECKPOINT_FOLDER = PROJECT_FOLDER / "saved_models"
RESULTS_FOLDER = PROJECT_FOLDER / "results"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NUMBER_OF_CLASSES = 6


def image_transform(model_name, training=False):
    # CNN uses 128 by 128 images. VGG16 uses 224 by 224 images.
    if model_name == "cnn":
        size = 128
        mean = (0.5, 0.5, 0.5)
        std = (0.5, 0.5, 0.5)
    else:
        size = 224
        mean = (0.485, 0.456, 0.406)
        std = (0.229, 0.224, 0.225)

    steps = [transforms.Resize((size, size))]
    if training:
        steps.append(transforms.RandomHorizontalFlip())
        steps.append(transforms.RandomRotation(8))

    steps.append(transforms.ToTensor())
    steps.append(transforms.Normalize(mean, std))
    return transforms.Compose(steps)
