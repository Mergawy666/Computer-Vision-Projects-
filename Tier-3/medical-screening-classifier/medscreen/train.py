"""Train the head and predict with it."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn

from medscreen.config import Config
from medscreen.data import DataBundle, ImageSet, augment
from medscreen.metrics import classification_metrics, ranking_metrics
from medscreen.model import ScreeningModel


@dataclass
class History:
    rows: list[dict] = field(default_factory=list)
    best_epoch: int = 0

    def column(self, name: str) -> list[float]:
        return [row[name] for row in self.rows]


@torch.no_grad()
def predict_logits(model: ScreeningModel, data: ImageSet, batch_size: int = 64) -> np.ndarray:
    model.eval()
    device = next(model.parameters()).device
    return np.concatenate([model(x.to(device)).float().cpu().numpy() for x, _ in data.batches(batch_size)])


def sigmoid(logits: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-np.asarray(logits, dtype=np.float64)))


def train_head(model: ScreeningModel, data: DataBundle, cfg: Config, log=print) -> History:
    """Optimise the head; keep the epoch with the lowest validation loss."""
    device = next(model.parameters()).device
    labels = data.train.labels
    # PNEUMONIA outnumbers NORMAL about 3:1 in the training folder. Without this weight
    # the model could score well by leaning towards PNEUMONIA.
    pos_weight = (labels == 0).sum() / (labels == 1).sum()
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight.to(device))
    optimizer = torch.optim.AdamW(model.head.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, cfg.epochs)
    shuffle = torch.Generator().manual_seed(cfg.seed)

    history, best_loss, best_head = History(), float("inf"), None
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        total = 0.0
        for images, targets in data.train.batches(cfg.batch_size, shuffle):
            images, targets = augment(images.to(device), cfg), targets.to(device)
            loss = loss_fn(model(images), targets)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(targets)
        scheduler.step()

        logits = predict_logits(model, data.val, cfg.batch_size)
        val_loss = loss_fn(torch.from_numpy(logits).to(device), data.val.labels.to(device)).item()
        y_val, p_val = data.val.labels.numpy().astype(int), sigmoid(logits)
        at_half = classification_metrics(y_val, p_val, 0.5)
        row = {
            "epoch": epoch,
            "train_loss": total / len(data.train),
            "val_loss": val_loss,
            "val_roc_auc": ranking_metrics(y_val, p_val)["roc_auc"],
            "val_recall": at_half["recall"],
            "val_specificity": at_half["specificity"],
        }
        history.rows.append(row)
        log(
            f"epoch {epoch:2d}/{cfg.epochs}  train loss {row['train_loss']:.4f}  val loss {val_loss:.4f}  "
            f"val AUC {row['val_roc_auc']:.4f}  recall {row['val_recall']:.3f}  "
            f"specificity {row['val_specificity']:.3f}"
        )
        if val_loss < best_loss:
            best_loss, history.best_epoch = val_loss, epoch
            best_head = copy.deepcopy(model.head.state_dict())
    model.head.load_state_dict(best_head)
    model.eval()
    return history
