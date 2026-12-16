"""Every constant and tunable value of the project lives here."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"
DEFAULT_CHECKPOINT = PROJECT_ROOT / "models" / "ahcd_cnn.pt"

# --------------------------------------------------------------------------
# Classes: AHCD label n (1..28) is LETTERS[n - 1]
# --------------------------------------------------------------------------
LETTERS = (
    "ا", "ب", "ت", "ث", "ج", "ح", "خ", "د", "ذ", "ر", "ز", "س", "ش", "ص",
    "ض", "ط", "ظ", "ع", "غ", "ف", "ق", "ك", "ل", "م", "ن", "ه", "و", "ي",
)  # fmt: skip
LETTER_NAMES = (
    "alef", "beh", "teh", "theh", "jeem", "hah", "khah", "dal", "thal", "reh",
    "zain", "seen", "sheen", "sad", "dad", "tah", "zah", "ain", "ghain", "feh",
    "qaf", "kaf", "lam", "meem", "noon", "heh", "waw", "yeh",
)  # fmt: skip
NUM_CLASSES = len(LETTERS)

# Letters that share (nearly) one body and differ mainly in their dots.
DOT_FAMILIES = (
    ("beh", "teh", "theh"),
    ("jeem", "hah", "khah"),
    ("dal", "thal"),
    ("reh", "zain"),
    ("seen", "sheen"),
    ("sad", "dad"),
    ("tah", "zah"),
    ("ain", "ghain"),
    ("feh", "qaf"),
)

# --------------------------------------------------------------------------
# AHCD layout
# --------------------------------------------------------------------------
IMAGE_SIZE = 32
GLYPH_BOX = 26  # the longest side of a normalised glyph inside the 32x32 tile
# Rows are ordered as 60 blocks; every block holds 28 letters x 8 (train) or
# x 2 (test) samples. See README, "Who wrote the test set?".
NUM_WRITER_BLOCKS = 60
TRAIN_PER_LETTER = 8
TEST_PER_LETTER = 2


@dataclass(frozen=True)
class SegmentConfig:
    """Parameters of the classical pipeline. Lengths are relative to the stroke
    width or the letter size measured in the image, so they survive rescaling."""

    max_side: int = 1800  # larger photographs are downscaled first
    flatten_illumination: bool = True
    background_kernel_frac: float = 0.06  # closing kernel, fraction of long side
    blur_ksize: int = 5
    min_contrast: int = 30  # below this the page is treated as blank
    morph_ksize: int = 3

    speck_stroke_frac: float = 0.20  # drop components < frac * stroke_width**2
    mark_size_ratio: float = 0.40  # mark if longest side < ratio * letter size
    lone_body_ratio: float = 0.24  # ... unless it stands alone in its columns
    mark_dx_weight: float = 0.6  # penalty for sitting left/right of a body
    body_overlap_merge: float = 0.75  # broken strokes: merge stacked bodies
    line_merge_ratio: float = 0.45  # short row bands (dots) join their line

    link_thickness: float = 1.6  # cursive link: column ink <= this * stroke
    min_piece_frac: float = 0.35  # cursive: narrower pieces are not cut off


@dataclass(frozen=True)
class TrainConfig:
    arch: str = "cnn"  # "cnn" or "resnet18"
    epochs: int = 30
    batch_size: int = 128
    lr: float = 3e-3
    weight_decay: float = 1e-2
    label_smoothing: float = 0.05
    val_writers: int = 6  # writer blocks held out for checkpoint selection
    seed: int = 42
    # augmentation (no flips: mirrored Arabic letters are not Arabic letters)
    rotate_deg: float = 10.0
    shear_deg: float = 10.0
    scale: float = 0.12
    translate: float = 0.06
    thickness_prob: float = 0.25


SEGMENT = SegmentConfig()
TRAIN = TrainConfig()
