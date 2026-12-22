"""Model definitions and factory for the image classifier project."""

from .cnn import CNN
from .vgg16 import build_vgg16


def build_model(model_name: str, num_classes: int, pretrained: bool = False):
    name = model_name.lower()
    if name == "cnn":
        return CNN(num_classes=num_classes)
    if name == "vgg16":
        return build_vgg16(num_classes=num_classes, pretrained=pretrained)
    raise ValueError("model_name must be 'cnn' or 'vgg16'")


__all__ = ["CNN", "build_model", "build_vgg16"]
