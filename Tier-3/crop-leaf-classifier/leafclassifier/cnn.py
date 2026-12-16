"""Transfer learning: frozen ImageNet backbone + small trainable head."""

from __future__ import annotations

import copy
import random
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

from .config import IMAGENET_MEAN, IMAGENET_STD, Config
from .data import Sample, load_rgb


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def pick_device() -> torch.device:
    """Use the GPU only if a real convolution runs on it.

    ``cuda.is_available()`` can be True for a card the installed PyTorch no
    longer has kernels for, so it is not enough by itself.
    """
    if torch.cuda.is_available():
        try:
            nn.Conv2d(3, 4, 3).cuda()(torch.zeros(1, 3, 8, 8, device="cuda")).sum().item()
            return torch.device("cuda")
        except RuntimeError as error:
            print(f"GPU found but unusable, falling back to CPU: {str(error).splitlines()[0]}")
    return torch.device("cpu")


class LeafNet(nn.Module):
    """``features`` (frozen) -> global average pool -> ``head`` (trained)."""

    def __init__(
        self,
        n_classes: int,
        arch: str = "mobilenet_v2",
        pretrained: bool = True,
        hidden_units: int = 256,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        builder, weights, channels = {
            "mobilenet_v2": (models.mobilenet_v2, models.MobileNet_V2_Weights.IMAGENET1K_V1, 1280),
            "resnet18": (models.resnet18, models.ResNet18_Weights.IMAGENET1K_V1, 512),
        }[arch]
        try:
            network = builder(weights=weights if pretrained else None)
        except OSError as error:  # URLError is an OSError
            raise RuntimeError(
                f"Could not download the ImageNet weights for {arch}. "
                "On Kaggle, set Settings > Internet to On and run again."
            ) from error

        if arch == "mobilenet_v2":
            self.features = network.features
        else:
            self.features = nn.Sequential(*list(network.children())[:-2])
        for parameter in self.features.parameters():
            parameter.requires_grad = False

        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(channels, hidden_units),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_units, n_classes),
        )

    def train(self, mode: bool = True) -> "LeafNet":
        # Keep the backbone in eval mode: otherwise its BatchNorm running
        # statistics would drift even though its weights are frozen.
        super().train(mode)
        self.features.eval()
        return self

    def classify(self, feature_maps: torch.Tensor) -> torch.Tensor:
        return self.head(feature_maps.mean(dim=(2, 3)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            feature_maps = self.features(x)
        return self.classify(feature_maps)


def view_transform(image_size: int) -> transforms.Compose:
    """Resize + centre crop: exactly what the network sees, still as an image."""
    return transforms.Compose([transforms.Resize(image_size), transforms.CenterCrop(image_size)])


def eval_transform(image_size: int) -> transforms.Compose:
    return transforms.Compose(
        [
            view_transform(image_size),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def train_transform(image_size: int) -> transforms.Compose:
    # Hue is barely touched because lesion colour is part of the diagnosis.
    return transforms.Compose(
        [
            transforms.RandomResizedCrop(image_size, scale=(0.7, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1, hue=0.01),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


class LeafDataset(Dataset):
    def __init__(self, samples: list[Sample], transform) -> None:
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        sample = self.samples[index]
        return self.transform(load_rgb(sample.path)), sample.label


def make_loader(samples: list[Sample], cfg: Config, train: bool) -> DataLoader:
    transform = (train_transform if train else eval_transform)(cfg.image_size)
    return DataLoader(
        LeafDataset(samples, transform),
        batch_size=cfg.batch_size,
        shuffle=train,
        num_workers=cfg.num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=cfg.num_workers > 0,
        generator=torch.Generator().manual_seed(cfg.seed),
    )


@torch.no_grad()
def predict_proba(model: LeafNet, loader: DataLoader, device: torch.device) -> np.ndarray:
    model.eval()
    batches = []
    for images, _ in loader:
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            logits = model(images.to(device, non_blocking=True))
        batches.append(logits.float().softmax(1).cpu().numpy())
    return np.concatenate(batches)


def fit(
    model: LeafNet,
    train: list[Sample],
    val: list[Sample],
    cfg: Config,
    device: torch.device,
) -> list[dict]:
    """Train the head; leave the epoch with the best validation macro-F1 loaded."""
    seed_everything(cfg.seed)
    model.to(device)
    train_loader = make_loader(train, cfg, train=True)
    val_loader = make_loader(val, cfg, train=False)
    val_labels = np.array([s.label for s in val])

    n_classes = model.head[-1].out_features
    counts = np.bincount([s.label for s in train], minlength=n_classes)
    class_weights = torch.tensor(counts.sum() / (n_classes * counts), dtype=torch.float32)
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
    optimizer = torch.optim.AdamW(
        model.head.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay
    )
    steps = cfg.epochs * len(train_loader)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps)
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")

    history, best_f1, best_head = [], -1.0, None
    for epoch in range(1, cfg.epochs + 1):
        start, total_loss = time.perf_counter(), 0.0
        model.train()
        for images, labels in train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                loss = criterion(model(images), labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            total_loss += loss.item() * len(labels)

        predicted = predict_proba(model, val_loader, device).argmax(1)
        row = {
            "epoch": epoch,
            "train_loss": total_loss / len(train),
            "val_accuracy": float((predicted == val_labels).mean()),
            "val_macro_f1": float(f1_score(val_labels, predicted, average="macro")),
            "seconds": time.perf_counter() - start,
        }
        history.append(row)
        print(
            f"epoch {epoch}/{cfg.epochs}  loss {row['train_loss']:.4f}  "
            f"val acc {row['val_accuracy']:.4f}  val macro-F1 {row['val_macro_f1']:.4f}  "
            f"({row['seconds']:.0f}s)"
        )
        if row["val_macro_f1"] > best_f1:
            best_f1 = row["val_macro_f1"]
            best_head = copy.deepcopy(model.head.state_dict())

    model.head.load_state_dict(best_head)
    model.eval()
    return history


def save_checkpoint(model: LeafNet, classes: list[str], cfg: Config, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    state = {k: v.cpu() for k, v in model.state_dict().items()}
    torch.save({"state_dict": state, "classes": classes, "config": cfg.to_dict()}, path)


def load_checkpoint(
    path: str | Path, device: torch.device | str = "cpu"
) -> tuple[LeafNet, list[str], Config]:
    # weights_only=True refuses pickled code, so a downloaded file cannot run anything.
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    cfg = Config(**checkpoint["config"])
    classes = checkpoint["classes"]
    model = LeafNet(len(classes), cfg.arch, False, cfg.hidden_units, cfg.dropout)
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device).eval(), classes, cfg
