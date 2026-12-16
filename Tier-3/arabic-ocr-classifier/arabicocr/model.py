"""Classifiers, checkpoints and tile prediction."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn

from .config import IMAGE_SIZE, LETTERS, NUM_CLASSES


class ArabicCNN(nn.Module):
    """VGG-style network for 1x32x32 tiles."""

    def __init__(self, num_classes: int = NUM_CLASSES, width: int = 32, dropout: float = 0.3):
        super().__init__()

        def conv(i: int, o: int) -> list[nn.Module]:
            return [nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True)]

        w = width
        self.features = nn.Sequential(
            *conv(1, w), *conv(w, w), nn.MaxPool2d(2),
            *conv(w, 2 * w), *conv(2 * w, 2 * w), nn.MaxPool2d(2), nn.Dropout2d(0.1),
            *conv(2 * w, 4 * w), *conv(4 * w, 4 * w), nn.MaxPool2d(2), nn.Dropout2d(0.1),
        )  # fmt: skip
        # Flatten instead of global pooling: "dot above" and "dot below" must
        # stay distinguishable, so the 4x4 grid of positions is kept.
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(4 * w * 4 * 4, 128), nn.ReLU(True), nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )  # fmt: skip

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))


def resnet18_gray(num_classes: int = NUM_CLASSES) -> nn.Module:
    """torchvision ResNet18 with a 1-channel 3x3 stem and no early pooling."""
    from torchvision.models import resnet18

    net = resnet18(weights=None, num_classes=num_classes)
    net.conv1 = nn.Conv2d(1, 64, kernel_size=3, stride=1, padding=1, bias=False)
    net.maxpool = nn.Identity()
    return net


def build_model(arch: str = "cnn") -> nn.Module:
    if arch == "cnn":
        return ArabicCNN()
    if arch == "resnet18":
        return resnet18_gray()
    raise ValueError(f"unknown arch {arch!r}; choose 'cnn' or 'resnet18'")


def pick_device(prefer: str | None = None) -> torch.device:
    """CUDA if it really works. Recent PyTorch builds no longer ship kernels for
    Kaggle's older P100, where is_available() is True but every op fails."""
    if prefer:
        return torch.device(prefer)
    if torch.cuda.is_available():
        try:
            nn.Conv2d(1, 1, 3).cuda()(torch.zeros(1, 1, 8, 8, device="cuda")).sum().item()
            return torch.device("cuda")
        except RuntimeError as err:
            print(f"GPU unusable, falling back to CPU: {str(err).splitlines()[0]}")
    return torch.device("cpu")


def to_tensor(tiles: np.ndarray) -> torch.Tensor:
    """(n, 32, 32) uint8 -> (n, 1, 32, 32) float in [-1, 1]."""
    tiles = np.asarray(tiles)
    if tiles.ndim != 3 or tiles.shape[1:] != (IMAGE_SIZE, IMAGE_SIZE):
        raise ValueError(f"expected (n, {IMAGE_SIZE}, {IMAGE_SIZE}) tiles, got {tiles.shape}")
    return torch.from_numpy(tiles.copy()).float().unsqueeze(1).div_(127.5).sub_(1.0)


@torch.inference_mode()
def predict_proba(model: nn.Module, tiles: np.ndarray, batch_size: int = 512) -> np.ndarray:
    """Class probabilities, shape (n, 28)."""
    if len(tiles) == 0:
        return np.zeros((0, NUM_CLASSES), np.float32)
    device = next(model.parameters()).device
    model.eval()
    batches = to_tensor(tiles).split(batch_size)
    return torch.cat([model(b.to(device)).softmax(1).cpu() for b in batches]).numpy()


def save_checkpoint(path: str | Path, model: nn.Module, arch: str, **meta) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save({"arch": arch, "letters": "".join(LETTERS), "meta": meta, "state": state}, path)


def load_checkpoint(path: str | Path, device: str | torch.device = "cpu") -> nn.Module:
    if not Path(path).is_file():
        raise FileNotFoundError(f"no checkpoint at {path}; run `python -m arabicocr train` first")
    blob = torch.load(path, map_location="cpu", weights_only=True)
    if blob["letters"] != "".join(LETTERS):
        raise ValueError("checkpoint was trained with a different class order")
    model = build_model(blob["arch"])
    model.load_state_dict(blob["state"])
    return model.to(device).eval()
