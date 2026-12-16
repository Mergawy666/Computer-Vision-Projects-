"""Frozen ImageNet backbone with a new one-logit head."""

from __future__ import annotations

import os
import warnings
from pathlib import Path

import torch
from torch import nn
from torchvision import models

from medscreen.config import IMAGENET_MEAN, IMAGENET_STD, Config

BACKBONES = {
    "resnet18": (models.resnet18, models.ResNet18_Weights.IMAGENET1K_V1, 512),
    "mobilenet_v2": (models.mobilenet_v2, models.MobileNet_V2_Weights.IMAGENET1K_V1, 1280),
}


class ScreeningModel(nn.Module):
    """Greyscale image in [0, 1] -> one logit; positive means PNEUMONIA.

    ``features`` and ``classify`` are separate so Grad-CAM can stop in between.
    """

    def __init__(self, features: nn.Module, channels: int, dropout: float):
        super().__init__()
        self.features = features
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(channels, 1))
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)
        for parameter in self.features.parameters():
            parameter.requires_grad_(False)

    def train(self, mode: bool = True) -> ScreeningModel:
        """Keep the backbone in eval mode.

        ``requires_grad=False`` does not stop BatchNorm from updating its running
        statistics, so a backbone left in train mode would not really be frozen.
        """
        super().train(mode)
        self.features.eval()
        return self

    def extract(self, images: torch.Tensor) -> torch.Tensor:
        return self.features((images.expand(-1, 3, -1, -1) - self.mean) / self.std)

    def classify(self, maps: torch.Tensor) -> torch.Tensor:
        return self.head(maps.mean(dim=(2, 3))).squeeze(1)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.classify(self.extract(images))


def _find_offline_weights(filename_prefix: str, root: str = "/kaggle/input") -> Path | None:
    for folder, _, files in os.walk(root):
        for name in files:
            if name.startswith(filename_prefix) and name.endswith((".pth", ".pt")):
                return Path(folder) / name
    return None


def _load_backbone(arch: str, weights: str) -> nn.Module:
    constructor, imagenet, _ = BACKBONES[arch]
    if weights == "none":
        return constructor(weights=None)
    if weights == "imagenet":
        try:
            return constructor(weights=imagenet)
        except OSError as error:  # includes URLError: no internet
            found = _find_offline_weights(arch)
            if found is None:
                raise RuntimeError(
                    f"Could not download the {arch} ImageNet weights ({error}). On Kaggle, turn on "
                    f"Settings > Internet, or attach an input that contains a {arch}*.pth file."
                ) from error
            weights = str(found)
    net = constructor(weights=None)
    net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    return net


def build_model(cfg: Config) -> ScreeningModel:
    if cfg.arch not in BACKBONES:
        raise ValueError(f"Unknown arch '{cfg.arch}'. Choose from: {', '.join(BACKBONES)}")
    torch.manual_seed(cfg.seed)
    net = _load_backbone(cfg.arch, cfg.weights)
    features = net.features if cfg.arch == "mobilenet_v2" else nn.Sequential(*list(net.children())[:-2])
    return ScreeningModel(features, BACKBONES[cfg.arch][2], cfg.dropout)


def pick_device() -> torch.device:
    """Use CUDA only if it really works.

    Kaggle's P100 is listed as available but recent PyTorch builds no longer support
    it, so run one small operation before trusting the GPU.
    """
    if torch.cuda.is_available():
        try:
            layer = nn.Conv2d(1, 1, 3).cuda()
            layer(torch.zeros(1, 1, 8, 8, device="cuda")).cpu()
            return torch.device("cuda")
        except RuntimeError as error:
            warnings.warn(
                f"GPU found but unusable, falling back to CPU. On Kaggle pick 'GPU T4 x2'. ({error})", stacklevel=2
            )
    return torch.device("cpu")


def save_head(model: ScreeningModel, cfg: Config, threshold: float, path: str | Path) -> None:
    """Save the trained head only (a few kB). The frozen backbone is public."""
    torch.save(
        {
            "arch": cfg.arch,
            "weights": "none" if cfg.weights == "none" else "imagenet",
            "seed": cfg.seed,
            "image_size": cfg.image_size,
            "threshold": float(threshold),
            "head": {k: v.cpu() for k, v in model.head.state_dict().items()},
        },
        path,
    )


def load_head(path: str | Path) -> tuple[ScreeningModel, dict]:
    """Rebuild the model from ``head.pt`` plus the public backbone weights."""
    saved = torch.load(path, map_location="cpu", weights_only=True)
    model = build_model(Config(arch=saved["arch"], weights=saved["weights"], seed=saved["seed"]))
    model.head.load_state_dict(saved["head"])
    return model.eval(), saved
