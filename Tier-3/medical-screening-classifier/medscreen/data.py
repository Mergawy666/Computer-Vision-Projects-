"""Find the dataset, split it by patient, and turn it into tensors.

All images are decoded once into a uint8 tensor (about 300 MB for 5,856 images at
224 px). Decoding the large JPEGs is the slow part; doing it once per run, not once
per epoch, is what keeps training to a few minutes.
"""

from __future__ import annotations

import os
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold

from medscreen.config import CLASSES, IMAGE_EXTENSIONS, KAGGLE_DATASET, SYNTHETIC_MARKER, Config

SEARCH_ROOTS = ("/kaggle/input", "data")


@dataclass(frozen=True)
class Sample:
    path: str
    label: int
    patient: str
    subtype: str  # "normal", "bacteria", "virus" or "unknown"


# --------------------------------------------------------------------- finding


def _is_dataset_root(path: Path) -> bool:
    return all((path / split / name).is_dir() for split in ("train", "test") for name in CLASSES)


def find_dataset_root(data_dir: str | None = None) -> Path:
    """Locate the folder that holds ``train/`` and ``test/``.

    The Kaggle archive nests a second copy of itself and a ``__MACOSX`` folder, and
    Kaggle has changed where datasets are mounted, so this searches breadth-first and
    returns the shallowest match rather than trusting one fixed path.
    """
    roots = [Path(data_dir)] if data_dir else [Path(r) for r in SEARCH_ROOTS]
    for root in roots:
        level = [root] if root.is_dir() else []
        while level:
            for folder in level:
                if _is_dataset_root(folder):
                    return folder
            level = [
                Path(entry.path)
                for folder in level
                for entry in sorted(os.scandir(folder), key=lambda e: e.name)
                if entry.is_dir() and not entry.name.startswith((".", "__MACOSX")) and entry.name not in CLASSES
            ]
    searched = ", ".join(str(r) for r in roots)
    raise FileNotFoundError(
        f"No train/ + test/ folders with {'/'.join(CLASSES)} inside were found under: {searched}. "
        f"On Kaggle, use Add Input and attach '{KAGGLE_DATASET}'. "
        "Elsewhere, unzip the dataset into data/ or pass --data-dir."
    )


def parse_name(path: str | Path, label: int) -> tuple[str, str]:
    """Return ``(patient, subtype)`` from a Kaggle file name.

    ``person63_bacteria_306.jpeg`` -> ``("person63", "bacteria")``
    ``NORMAL2-IM-0329-0001.jpeg``  -> ``("NORMAL2-IM-0329", "normal")``
    """
    stem = Path(path).stem
    if match := re.match(r"(person\d+)_(bacteria|virus)", stem):
        return match[1], match[2]
    if match := re.match(r"((?:NORMAL2-)?IM-\d+)", stem):
        return match[1], "normal" if label == 0 else "unknown"
    return stem, "normal" if label == 0 else "unknown"


def index_split(root: Path, split: str) -> list[Sample]:
    samples = []
    for label, name in enumerate(CLASSES):
        folder = root / split / name
        if not folder.is_dir():
            continue
        for path in sorted(folder.iterdir()):
            if path.suffix.lower() in IMAGE_EXTENSIONS and not path.name.startswith("."):
                samples.append(Sample(str(path), label, *parse_name(path, label)))
    return samples


def split_by_patient(samples: list[Sample], val_fraction: float, seed: int) -> tuple[list[Sample], list[Sample]]:
    """Stratified train/validation split that never puts one patient on both sides."""
    labels = [s.label for s in samples]
    groups = [s.patient for s in samples]
    folds = StratifiedGroupKFold(n_splits=max(2, round(1 / val_fraction)), shuffle=True, random_state=seed)
    train_idx, val_idx = next(folds.split(np.zeros(len(samples)), labels, groups))
    return [samples[i] for i in train_idx], [samples[i] for i in val_idx]


# --------------------------------------------------------------------- loading


def load_image(path: str | Path, size: int) -> np.ndarray:
    """Decode to greyscale and resize to a square.

    The image is stretched, not padded: black bars would tell the model the original
    aspect ratio, which differs between the classes and has nothing to do with lungs.
    """
    with Image.open(path) as image:
        image.draft("L", (size * 2, size * 2))  # cheap partial JPEG decode
        return np.asarray(image.convert("L").resize((size, size), Image.Resampling.BILINEAR))


@dataclass
class ImageSet:
    samples: list[Sample]
    images: torch.Tensor  # N x 1 x H x W, uint8
    labels: torch.Tensor  # N, float

    def __len__(self) -> int:
        return len(self.samples)

    @classmethod
    def load(cls, samples: list[Sample], size: int, threads: int = 8) -> ImageSet:
        with ThreadPoolExecutor(threads) as pool:
            arrays = list(pool.map(lambda s: load_image(s.path, size), samples))
        images = torch.from_numpy(np.stack(arrays)).unsqueeze(1)
        return cls(samples, images, torch.tensor([s.label for s in samples], dtype=torch.float32))

    def batches(self, batch_size: int, generator: torch.Generator | None = None):
        """Yield ``(images in [0, 1], labels)``; shuffled when a generator is given."""
        n = len(self)
        order = torch.randperm(n, generator=generator) if generator else torch.arange(n)
        for start in range(0, n, batch_size):
            idx = order[start : start + batch_size]
            yield self.images[idx].float() / 255, self.labels[idx]


@dataclass
class DataBundle:
    root: Path
    train: ImageSet
    val: ImageSet
    test: ImageSet

    @property
    def is_synthetic(self) -> bool:
        return (self.root / SYNTHETIC_MARKER).exists()

    @property
    def shared_patients(self) -> set[str]:
        """Patient IDs that appear in the test folder and also in training/validation."""
        seen = {s.patient for s in self.train.samples + self.val.samples}
        return seen & {s.patient for s in self.test.samples}


def load_data(cfg: Config) -> DataBundle:
    """Use the official test folder untouched; re-split train + val by patient.

    The official ``val`` folder has 16 images, too few to pick a threshold from.
    """
    root = find_dataset_root(cfg.data_dir)
    pool = index_split(root, "train") + index_split(root, "val")
    train, val = split_by_patient(pool, cfg.val_fraction, cfg.seed)
    test = index_split(root, "test")
    sets = [ImageSet.load(s, cfg.image_size, cfg.loader_threads) for s in (train, val, test)]
    return DataBundle(root, *sets)


# ---------------------------------------------------------------- augmentation


def augment(images: torch.Tensor, cfg: Config) -> torch.Tensor:
    """Small random rotation, shift, zoom and contrast change, per image."""
    n, device = images.shape[0], images.device

    def uniform(limit: float) -> torch.Tensor:
        return (torch.rand(n, device=device) * 2 - 1) * limit

    angle = torch.deg2rad(uniform(cfg.rotate_degrees))
    zoom = 1 + uniform(cfg.scale)
    cos, sin = torch.cos(angle) * zoom, torch.sin(angle) * zoom
    shift_x, shift_y = uniform(2 * cfg.translate), uniform(2 * cfg.translate)
    theta = torch.stack([torch.stack([cos, -sin, shift_x], 1), torch.stack([sin, cos, shift_y], 1)], 1)
    grid = F.affine_grid(theta, list(images.shape), align_corners=False)
    warped = F.grid_sample(images, grid, padding_mode="border", align_corners=False)
    gain = (1 + uniform(cfg.contrast)).view(n, 1, 1, 1)
    mean = warped.mean(dim=(1, 2, 3), keepdim=True)
    return ((warped - mean) * gain + mean).clamp(0, 1)
