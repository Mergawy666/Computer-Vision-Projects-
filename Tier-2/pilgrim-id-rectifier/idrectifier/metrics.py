"""Scores for OCR text, colour cast and uneven lighting."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter

import cv2
import numpy as np

from .whitebalance import srgb_to_linear


def normalise(text: str) -> str:
    """Uppercase, letters and digits only, single spaces. Works for any script."""
    text = unicodedata.normalize("NFKC", text).upper()
    return re.sub(r"[\W_]+", " ", text).strip()


def edit_distance(a, b) -> int:
    """Levenshtein distance: insertions + deletions + substitutions."""
    row = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, cb in enumerate(b, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (ca != cb))
    return row[-1]


def char_accuracy(truth: str, read: str) -> float:
    """1 - edit distance / true length, floored at 0. Invented text costs points."""
    truth, read = normalise(truth), normalise(read)
    if not truth:
        return 0.0
    return max(0.0, 1.0 - edit_distance(truth, read) / len(truth))


def word_accuracy(truth: str, read: str) -> float:
    """Share of the true words that were read exactly right, in any order."""
    want, got = Counter(normalise(truth).split()), Counter(normalise(read).split())
    total = sum(want.values())
    return sum((want & got).values()) / total if total else 0.0


def colour_cast(image: np.ndarray, reference: np.ndarray) -> float:
    """Angle in degrees between the mean linear colours of two images (0 = no cast)."""
    a, b = (srgb_to_linear(im).reshape(-1, 3).mean(axis=0, dtype=np.float64) for im in (image, reference))
    cos = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12)
    return float(np.degrees(np.arccos(np.clip(cos, -1, 1))))


def lighting_ratio(image: np.ndarray, reference: np.ndarray) -> float:
    """Best-lit / worst-lit part of the card, in linear light (1 = perfectly even).

    Dividing by the evenly lit reference cancels the printed design, so only
    the leftover light pattern is measured. Both images must be aligned.
    """
    def luminance(im):
        g = srgb_to_linear(im).astype(np.float32) @ np.float32([0.0722, 0.7152, 0.2126])
        return cv2.resize(g, (32, 32), interpolation=cv2.INTER_AREA)[2:-2, 2:-2] + 0.01

    lo, hi = np.percentile(luminance(image) / luminance(reference), (5, 95))
    return float(hi / lo)
