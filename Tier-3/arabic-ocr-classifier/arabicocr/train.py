"""Training loop with on-device augmentation."""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .config import TRAIN, TrainConfig
from .model import build_model, pick_device, to_tensor


@dataclass
class History:
    train_loss: list[float] = field(default_factory=list)
    train_acc: list[float] = field(default_factory=list)  # on augmented batches
    val_loss: list[float] = field(default_factory=list)
    val_acc: list[float] = field(default_factory=list)
    best_epoch: int = 0
    seconds: float = 0.0


def augment(x: torch.Tensor, cfg: TrainConfig) -> torch.Tensor:
    """Random affine warp plus stroke thickening/thinning. Never flips."""
    n, device = len(x), x.device

    def uniform(limit: float) -> torch.Tensor:
        return (torch.rand(n, device=device) * 2 - 1) * limit

    angle, shear = torch.deg2rad(uniform(cfg.rotate_deg)), torch.deg2rad(uniform(cfg.shear_deg))
    sx, sy = 1 + uniform(cfg.scale), 1 + uniform(cfg.scale)
    cos, sin = torch.cos(angle), torch.sin(angle)
    theta = torch.stack(
        [
            torch.stack([cos * sx, -sin + shear, uniform(cfg.translate) * 2], 1),
            torch.stack([sin, cos * sy, uniform(cfg.translate) * 2], 1),
        ],
        1,
    )
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    # grid_sample pads with 0; shift so that 0 is background, then shift back.
    x = F.grid_sample(x + 1, grid, align_corners=False) - 1
    pick = torch.rand(n, 1, 1, 1, device=device)
    thick = F.max_pool2d(x, 2, 1, padding=1)[:, :, 1:, 1:]
    thin = -F.max_pool2d(-x, 2, 1, padding=1)[:, :, 1:, 1:]
    # Thinning can erase faint dots, so it is blended rather than applied fully.
    x = torch.where(pick < cfg.thickness_prob, thick, x)
    return torch.where(pick > 1 - cfg.thickness_prob, 0.5 * (x + thin), x)


@torch.inference_mode()
def evaluate_loss(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> tuple[float, float]:
    model.eval()
    logits = torch.cat([model(b) for b in x.split(512)])
    return F.cross_entropy(logits, y).item(), (logits.argmax(1) == y).float().mean().item()


def fit(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray | None = None,
    y_val: np.ndarray | None = None,
    cfg: TrainConfig = TRAIN,
    device: str | torch.device | None = None,
    log=print,
) -> tuple[nn.Module, History]:
    """Train on normalised tiles. With validation data the best epoch is kept,
    without it the last one is. The test set is never passed in here."""
    torch.manual_seed(cfg.seed)
    device = torch.device(device) if device else pick_device()
    model = build_model(cfg.arch).to(device)
    x, y = to_tensor(x_train).to(device), torch.as_tensor(y_train).to(device)
    has_val = x_val is not None and y_val is not None
    if has_val:
        xv, yv = to_tensor(x_val).to(device), torch.as_tensor(y_val).to(device)

    steps = max(1, len(x) // cfg.batch_size)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=cfg.lr, total_steps=steps * cfg.epochs, pct_start=0.2
    )
    history, best, best_state = History(), (-1.0, 0.0), None
    start = time.time()
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        order = torch.randperm(len(x), device=device)
        loss_sum = correct = seen = 0.0
        for i in range(steps):
            idx = order[i * cfg.batch_size : (i + 1) * cfg.batch_size]
            logits = model(augment(x[idx], cfg))
            loss = F.cross_entropy(logits, y[idx], label_smoothing=cfg.label_smoothing)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            schedule.step()
            loss_sum += loss.item() * len(idx)
            correct += (logits.argmax(1) == y[idx]).sum().item()
            seen += len(idx)
        history.train_loss.append(loss_sum / seen)
        history.train_acc.append(correct / seen)
        message = f"epoch {epoch:2d}/{cfg.epochs}  train loss {loss_sum / seen:.3f}"
        if has_val:
            val_loss, val_acc = evaluate_loss(model, xv, yv)
            history.val_loss.append(val_loss)
            history.val_acc.append(val_acc)
            message += f"  val loss {val_loss:.3f}  val acc {val_acc:.4f}"
            if (val_acc, -val_loss) > best:
                best, history.best_epoch = (val_acc, -val_loss), epoch
                best_state = copy.deepcopy(model.state_dict())
        log(f"{message}  ({time.time() - start:.0f}s)")
    if best_state is not None:
        model.load_state_dict(best_state)
    else:
        history.best_epoch = cfg.epochs
    history.seconds = time.time() - start
    return model.eval(), history
