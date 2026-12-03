"""Modèle PyTorch (transfer learning EfficientNet-B0) + transforms partagées.

Convention identique à la version Keras : real = 0, fake = 1.
=> sigmoid(logit) = P(contrefaçon).

Nécessite torchvision :  pip install torchvision
"""
import torch
import torch.nn as nn
from torchvision import models, transforms

IMG_SIZE = 224
CLASS_NAMES = ["real", "fake"]
# Statistiques de normalisation ImageNet (attendues par les poids pré-entraînés).
_MEAN = [0.485, 0.456, 0.406]
_STD = [0.229, 0.224, 0.225]


def build_model(weights: str | None = "imagenet", dropout: float = 0.3) -> nn.Module:
    w = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if weights == "imagenet" else None
    net = models.efficientnet_b0(weights=w)
    in_features = net.classifier[1].in_features
    # 1 seul logit en sortie -> BCEWithLogitsLoss
    net.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_features, 1))
    return net


def get_transforms(img_size: int = IMG_SIZE, train: bool = True) -> transforms.Compose:
    if train:
        return transforms.Compose(
            [
                transforms.RandomResizedCrop(img_size, scale=(0.7, 1.0)),
                transforms.RandomHorizontalFlip(),
                # jitter couleur léger : la couleur reste un indice de contrefaçon
                transforms.ColorJitter(0.1, 0.1, 0.1, 0.02),
                transforms.RandomRotation(8),
                transforms.ToTensor(),
                transforms.Normalize(_MEAN, _STD),
            ]
        )
    return transforms.Compose(
        [
            transforms.Resize(int(img_size * 1.14)),
            transforms.CenterCrop(img_size),
            transforms.ToTensor(),
            transforms.Normalize(_MEAN, _STD),
        ]
    )


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():  # GPU Apple Silicon
        return torch.device("mps")
    return torch.device("cpu")
