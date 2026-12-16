"""Where did the model look? Grad-CAM and occlusion sensitivity.

Both explain the *predicted* class: on a false negative they show what argued for
NORMAL, not where pneumonia was missed.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from medscreen.model import ScreeningModel


def _direction(logits: torch.Tensor, threshold_logit: float) -> torch.Tensor:
    """+1 where the model says PNEUMONIA, -1 where it says NORMAL."""
    return torch.where(logits >= threshold_logit, 1.0, -1.0)


def grad_cam(model: ScreeningModel, images: torch.Tensor, threshold_logit: float = 0.0) -> torch.Tensor:
    """Grad-CAM for the predicted class. Returns ``N x H x W`` maps scaled to [0, 1].

    A map is all zeros when no region argued for the prediction. Each map is scaled on
    its own, so brightness cannot be compared between images.
    """
    model.eval()
    with torch.no_grad():
        maps = model.extract(images)
    maps = maps.detach().requires_grad_(True)  # the frozen backbone needs no graph
    with torch.enable_grad():
        logits = model.classify(maps)
        sign = _direction(logits.detach(), threshold_logit)
        gradients = torch.autograd.grad((logits * sign).sum(), maps)[0]
    channel_weights = gradients.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((channel_weights * maps.detach()).sum(dim=1, keepdim=True))
    cam = F.interpolate(cam, size=images.shape[-2:], mode="bilinear", align_corners=False).squeeze(1)
    peak = cam.amax(dim=(1, 2), keepdim=True)
    return torch.where(peak > 0, cam / peak.clamp_min(1e-12), torch.zeros_like(cam))


@torch.no_grad()
def occlusion_map(
    model: ScreeningModel, image: torch.Tensor, threshold_logit: float = 0.0, batch_size: int = 64
) -> torch.Tensor:
    """Slide a grey patch over one ``1 x H x W`` image and record the lost evidence.

    Works on the logit: probabilities near 0 or 1 barely move and would hide the effect.
    Returns an unscaled ``H x W`` map; positive means hiding that area weakens the
    prediction. Unlike Grad-CAM this tests the model directly, without gradients.
    """
    model.eval()
    _, height, width = image.shape
    patch = max(2, round(height / 7))
    stride = max(1, patch // 2)
    tops = sorted({*range(0, height - patch + 1, stride), height - patch})
    lefts = sorted({*range(0, width - patch + 1, stride), width - patch})
    corners = [(t, l) for t in tops for l in lefts]

    base = model(image.unsqueeze(0))
    sign = _direction(base, threshold_logit)
    fill = image.mean()
    total, count = torch.zeros_like(image[0]), torch.zeros_like(image[0])
    for start in range(0, len(corners), batch_size):
        chunk = corners[start : start + batch_size]
        batch = image.unsqueeze(0).repeat(len(chunk), 1, 1, 1)
        for i, (t, l) in enumerate(chunk):
            batch[i, :, t : t + patch, l : l + patch] = fill
        drop = (base - model(batch)) * sign
        for value, (t, l) in zip(drop, chunk):
            total[t : t + patch, l : l + patch] += value
            count[t : t + patch, l : l + patch] += 1
    return total / count


def border_share(cams: torch.Tensor, fraction: float) -> torch.Tensor:
    """Share of each map's heat in the outer frame, where there is little or no lung.

    NaN for an empty map. Compare with ``uniform_border_share``.
    """
    _, height, width = cams.shape
    dy, dx = round(height * fraction), round(width * fraction)
    total = cams.sum(dim=(1, 2))
    inner = cams[:, dy : height - dy, dx : width - dx].sum(dim=(1, 2))
    return torch.where(total > 0, 1 - inner / total.clamp_min(1e-12), torch.full_like(total, float("nan")))


def uniform_border_share(fraction: float) -> float:
    """What ``border_share`` would be if the heat were spread evenly."""
    return 1 - (1 - 2 * fraction) ** 2


def pick_examples(kinds: np.ndarray, probabilities: np.ndarray, per_kind: int) -> list[int]:
    """Choose cases for the figure by rule, not by eye.

    True positives: the ones nearest the median score, so they are typical.
    Errors: the ones furthest on the wrong side, so they are the worst.
    """
    chosen = []
    for kind in ("TP", "FP", "FN"):
        idx = np.flatnonzero(kinds == kind)
        p = probabilities[idx]
        if kind == "TP" and len(idx):
            order = np.argsort(np.abs(p - np.median(p)), kind="stable")
        else:
            order = np.argsort(-p if kind == "FP" else p, kind="stable")
        chosen += [int(i) for i in idx[order[:per_kind]]]
    return chosen
