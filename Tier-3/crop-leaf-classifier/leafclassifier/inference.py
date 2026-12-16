"""Predict disease + confidence for a single leaf photo."""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from .cnn import eval_transform, load_checkpoint, pick_device, view_transform
from .data import load_rgb
from .gradcam import grad_cam, overlay


class LeafPredictor:
    def __init__(self, checkpoint: str | Path = "models/cnn.pt") -> None:
        if not Path(checkpoint).is_file():
            raise FileNotFoundError(
                f"No model at {checkpoint}. Train one with the Kaggle notebook and import its zip: "
                "python -m leafclassifier import-results crop-leaf-results.zip"
            )
        self.device = pick_device()
        self.model, self.classes, self.cfg = load_checkpoint(checkpoint, self.device)

    def predict(self, photo: str | Path | Image.Image, top_k: int = 3) -> dict:
        image = photo if isinstance(photo, Image.Image) else load_rgb(photo)
        image = image.convert("RGB")
        batch = eval_transform(self.cfg.image_size)(image).unsqueeze(0).to(self.device)
        heatmaps, probabilities = grad_cam(self.model, batch)
        order = probabilities[0].argsort()[::-1][: max(1, top_k)]
        top = [(self.classes[i], float(probabilities[0][i])) for i in order]
        view = view_transform(self.cfg.image_size)(image)
        return {
            "crop": self.cfg.crop,
            "disease": top[0][0],
            "confidence": top[0][1],
            "low_confidence": top[0][1] < self.cfg.low_confidence,
            "top": top,
            "gradcam": overlay(view, heatmaps[0]),
        }
