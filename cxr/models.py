"""ImageNet-pretrained CNNs with a new 3-output head (one logit per finding)."""
import torch.nn as nn
from torchvision import models

from .data import FINDINGS


def build(name, pretrained=True):
    if name == "resnet18":
        m = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        m.fc = nn.Linear(m.fc.in_features, len(FINDINGS))
    elif name == "densenet121":
        m = models.densenet121(weights=models.DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None)
        m.classifier = nn.Linear(m.classifier.in_features, len(FINDINGS))
    else:
        raise ValueError(name)
    return m
