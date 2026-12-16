"""AHCD loading (CSV or image layout) and writer-block bookkeeping."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .config import (
    IMAGE_SIZE,
    NUM_CLASSES,
    NUM_WRITER_BLOCKS,
    TEST_PER_LETTER,
    TRAIN_PER_LETTER,
)
from .segment import normalize_glyph

PIXELS = IMAGE_SIZE * IMAGE_SIZE
_IMAGE_NAME = re.compile(r"id_(\d+)_label_(\d+)\.png$", re.IGNORECASE)


@dataclass
class AHCD:
    """Upright uint8 images (white on black) and labels 0..27, in dataset order."""

    x_train: np.ndarray
    y_train: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray
    source: str


def load_ahcd(root: str | Path) -> AHCD:
    """Find and load AHCD anywhere below `root`; CSV first, then PNG folders."""
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"{root} is not a directory")
    data = _load_csv(root) or _load_images(root)
    if data is None:
        raise FileNotFoundError(
            f"AHCD not found under {root}. Expected 'csvTrainImages 13440x1024.csv' and its three "
            "companions, or images named 'id_<n>_label_<k>.png' in train/ and test/ folders. "
            "On Kaggle: Add Input -> search 'Arabic Handwritten Characters Dataset' (mloey1/ahcd1)."
        )
    for x, y in ((data.x_train, data.y_train), (data.x_test, data.y_test)):
        if len(x) != len(y) or len(x) == 0:
            raise ValueError(f"image/label count mismatch: {len(x)} vs {len(y)}")
        if y.min() < 0 or y.max() >= NUM_CLASSES:
            raise ValueError("labels outside 1..28")
    return data


def _load_csv(root: Path) -> AHCD | None:
    found: dict[str, Path] = {}
    for path in sorted(root.rglob("*.csv")):
        name = re.sub(r"[^a-z]", "", path.stem.lower())
        for split in ("train", "test"):
            for kind in ("image", "label"):
                key = f"{split}_{kind}"
                if split in name and kind in name and key not in found:
                    if _csv_columns(path) == (PIXELS if kind == "image" else 1):
                        found[key] = path
    if len(found) < 4:
        return None

    def images(key: str) -> np.ndarray:
        flat = pd.read_csv(found[key], header=None, dtype=np.uint8).to_numpy()
        # The CSVs were exported column by column (MATLAB order), so a plain
        # reshape gives mirrored, rotated letters. Transposing restores them.
        return flat.reshape(-1, IMAGE_SIZE, IMAGE_SIZE).transpose(0, 2, 1).copy()

    def labels(key: str) -> np.ndarray:
        return pd.read_csv(found[key], header=None).to_numpy().ravel().astype(np.int64) - 1

    return AHCD(
        images("train_image"), labels("train_label"),
        images("test_image"), labels("test_label"), "csv",
    )  # fmt: skip


def _csv_columns(path: Path) -> int:
    with open(path, encoding="utf-8", errors="replace") as f:
        return f.readline().count(",") + 1


def _load_images(root: Path) -> AHCD | None:
    splits: dict[str, dict[int, tuple[Path, int]]] = {"train": {}, "test": {}}
    for path in root.rglob("*.png"):
        match = _IMAGE_NAME.search(path.name)
        if not match:
            continue
        # Nearest folder decides: ".../Train Images 13440x32x32/train/id_1_label_1.png"
        for parent in path.relative_to(root).parts[-2::-1]:
            split = next((s for s in splits if s in parent.lower()), None)
            if split:
                splits[split].setdefault(int(match[1]), (path, int(match[2]) - 1))
                break
    if not splits["train"] or not splits["test"]:
        return None

    def load(items: dict[int, tuple[Path, int]]) -> tuple[np.ndarray, np.ndarray]:
        ordered = [items[i] for i in sorted(items)]
        x = np.stack([cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) for p, _ in ordered])
        return x, np.array([label for _, label in ordered], np.int64)

    return AHCD(*load(splits["train"]), *load(splits["test"]), "images")


def to_tiles(images: np.ndarray) -> np.ndarray:
    """Apply the segmenter's glyph normalisation to dataset images."""
    return np.stack([normalize_glyph(im) for im in images])


def writer_blocks(labels: np.ndarray, per_letter: int) -> np.ndarray | None:
    """Writer-block id of every row, or None if the rows are not in AHCD order."""
    block = np.repeat(np.arange(NUM_CLASSES), per_letter)
    if len(labels) % len(block) or not np.array_equal(
        labels, np.tile(block, len(labels) // len(block))
    ):
        return None
    return np.arange(len(labels)) // len(block)


def train_blocks(data: AHCD) -> np.ndarray | None:
    return writer_blocks(data.y_train, TRAIN_PER_LETTER)


def test_blocks(data: AHCD) -> np.ndarray | None:
    return writer_blocks(data.y_test, TEST_PER_LETTER)


def writer_overlap(data: AHCD) -> tuple[int, int] | None:
    """How many test blocks look most like the *same-numbered* training block?

    Each block is described by per-letter handwriting statistics (ink, stroke
    thickness, height, width). With disjoint writers about 1 in 60 would match.
    """
    a, b = train_blocks(data), test_blocks(data)
    if a is None or b is None or a.max() != b.max() or a.max() + 1 != NUM_WRITER_BLOCKS:
        return None

    def style(images: np.ndarray, per_letter: int) -> np.ndarray:
        rows = []
        for im in images:
            mask = (im > 100).astype(np.uint8)
            ys, xs = np.nonzero(mask)
            thick = cv2.distanceTransform(mask, cv2.DIST_L2, 3).max()
            extent = (np.ptp(ys) + 1, np.ptp(xs) + 1) if len(ys) else (0, 0)
            rows.append((mask.sum(), thick, *extent))
        f = np.array(rows, np.float64).reshape(-1, NUM_CLASSES, per_letter, 4)
        return f.mean(axis=2)

    train, test = style(data.x_train, TRAIN_PER_LETTER), style(data.x_test, TEST_PER_LETTER)
    mean, std = train.mean(axis=0), train.std(axis=0) + 1e-6
    train = ((train - mean) / std).reshape(len(train), -1)
    test = ((test - mean) / std).reshape(len(test), -1)
    corr = np.corrcoef(test, train)[: len(test), len(test) :]
    return int((corr.argmax(axis=1) == np.arange(len(test))).sum()), len(test)


# pytest would otherwise collect this helper when it is imported into a test
test_blocks.__test__ = False  # type: ignore[attr-defined]
