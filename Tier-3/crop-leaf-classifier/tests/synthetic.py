"""Draw fake PlantVillage-style leaves so the tests need no download."""

from __future__ import annotations

import uuid
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

CLASSES = (
    "Tomato___Early_blight",
    "Tomato___Septoria_leaf_spot",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato___healthy",
)


def draw_leaf(kind: str, rng: np.random.Generator, size: int = 128) -> Image.Image:
    shade = int(rng.integers(130, 170))
    image = Image.new("RGB", (size, size), (shade, shade - 4, shade + 4))
    draw = ImageDraw.Draw(image)
    body = (190, 190, 60) if "Yellow" in kind else (60, 130, 50)
    body = tuple(int(c + rng.integers(-15, 16)) for c in body)
    box = [int(v * size) for v in (0.18, 0.06, 0.82, 0.94)]
    draw.ellipse(box, fill=body)
    draw.line([(size // 2, box[1]), (size // 2, box[3])], fill=(150, 180, 110), width=2)

    def spot(radius: float, rings: int) -> None:
        angle, reach = rng.uniform(0, 2 * np.pi), rng.uniform(0, 0.7)
        x = size / 2 + reach * 0.30 * size * np.cos(angle)
        y = size / 2 + reach * 0.42 * size * np.sin(angle)
        for ring in range(rings, 0, -1):
            r = radius * ring / rings
            colour = (95, 60, 30) if ring % 2 else (150, 110, 60)
            draw.ellipse([x - r, y - r, x + r, y + r], fill=colour)

    if "Early_blight" in kind:
        for _ in range(int(rng.integers(2, 5))):
            spot(rng.uniform(0.08, 0.12) * size, rings=4)
    elif "Septoria" in kind:
        for _ in range(int(rng.integers(22, 34))):
            spot(rng.uniform(0.012, 0.022) * size, rings=1)

    image = image.filter(ImageFilter.GaussianBlur(0.6)).rotate(
        float(rng.uniform(-25, 25)), fillcolor=(shade, shade - 4, shade + 4)
    )
    noise = rng.normal(0, 4, (size, size, 3))
    return Image.fromarray((np.asarray(image) + noise).clip(0, 255).astype(np.uint8))


def make_dataset(parent: Path, per_class: int = 30, size: int = 128, seed: int = 0) -> Path:
    """Write class folders under ``parent`` with realistic PlantVillage file names."""
    rng = np.random.default_rng(seed)
    for kind in CLASSES:
        folder = parent / kind
        folder.mkdir(parents=True, exist_ok=True)
        for i in range(per_class):
            token = uuid.UUID(bytes=rng.bytes(16))
            name = f"{token}___RS_Synth {1000 + i:04d}.JPG"
            draw_leaf(kind, rng, size).save(folder / name, format="JPEG", quality=92)
    return parent
