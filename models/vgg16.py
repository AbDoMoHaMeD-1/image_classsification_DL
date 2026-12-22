"""VGG16 transfer-learning model with a task-specific classification head."""

from torch import nn
from torchvision.models import VGG16_Weights, vgg16


def build_vgg16(num_classes: int, pretrained: bool = True) -> nn.Module:
    weights = VGG16_Weights.DEFAULT if pretrained else None
    model = vgg16(weights=weights)
    for parameter in model.parameters():
        parameter.requires_grad = False

    in_features = model.classifier[6].in_features
    model.classifier[6] = nn.Linear(in_features, num_classes)
    return model
