"""Grad-CAM (Selvaraju et al., 2017) on the last convolutional feature maps."""

from __future__ import annotations

import matplotlib
import numpy as np
import torch
from PIL import Image

from .cnn import LeafNet


def grad_cam(
    model: LeafNet, batch: torch.Tensor, targets: torch.Tensor | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(heatmaps, probabilities)`` for a normalised image batch.

    Heatmaps are in [0, 1] with the input's height and width. ``targets``
    defaults to each image's predicted class.
    """
    model.eval()
    with torch.no_grad():
        activations = model.features(batch)
    # The backbone is frozen, so the graph starts at its output.
    activations = activations.detach().requires_grad_(True)
    with torch.enable_grad():
        logits = model.classify(activations)
        if targets is None:
            targets = logits.argmax(1)
        score = logits.gather(1, targets.view(-1, 1)).sum()
        gradients = torch.autograd.grad(score, activations)[0]

    channel_weights = gradients.mean(dim=(2, 3), keepdim=True)
    cam = (channel_weights * activations).sum(1, keepdim=True).relu().detach()
    cam = torch.nn.functional.interpolate(
        cam, size=batch.shape[-2:], mode="bilinear", align_corners=False
    ).squeeze(1)
    peak = cam.amax(dim=(1, 2), keepdim=True)
    cam = torch.where(peak > 0, cam / peak.clamp_min(1e-12), torch.zeros_like(cam))
    return cam.cpu().numpy(), logits.detach().softmax(1).cpu().numpy()


def overlay(image: Image.Image, heatmap: np.ndarray, strength: float = 0.7) -> Image.Image:
    """Colour the evidence on a greyscale copy, so heat is never confused with leaf colour."""
    gray = np.asarray(image.convert("L").convert("RGB"), dtype=np.float32) / 255.0
    colour = matplotlib.colormaps["inferno"](heatmap)[..., :3]
    alpha = strength * heatmap[..., None]
    blended = gray * (1 - alpha) + colour * alpha
    return Image.fromarray((blended * 255).round().clip(0, 255).astype(np.uint8))
