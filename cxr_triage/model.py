import torch
from torch import nn
from torchvision import models


def build_model(arch: str = "densenet121", pretrained: bool = True) -> nn.Module:
    """ImageNet backbone with a single-logit head (pneumonia vs. normal).

    DenseNet-121 is the usual starting point for chest X-rays (CheXNet used it).
    ResNet-18 is here as a faster option for quick experiments.
    """
    if arch == "densenet121":
        m = models.densenet121(weights="DEFAULT" if pretrained else None)
        m.classifier = nn.Linear(m.classifier.in_features, 1)
    elif arch == "resnet18":
        m = models.resnet18(weights="DEFAULT" if pretrained else None)
        m.fc = nn.Linear(m.fc.in_features, 1)
    else:
        raise ValueError(f"unknown arch {arch}")
    return m


def cam_layer(model: nn.Module, arch: str) -> nn.Module:
    """Last convolutional block, used as the Grad-CAM target.

    For DenseNet this is denseblock4, not `features`: torchvision applies an in-place
    ReLU to the output of `features`, which breaks backward hooks on that module.
    """
    return model.features.denseblock4 if arch == "densenet121" else model.layer4


@torch.no_grad()
def predict_logits(model: nn.Module, loader, device: str) -> tuple[torch.Tensor, torch.Tensor]:
    model.eval()
    logits, labels = [], []
    for x, y in loader:
        logits.append(model(x.to(device)).squeeze(1).float().cpu())
        labels.append(y)
    return torch.cat(logits), torch.cat(labels)
