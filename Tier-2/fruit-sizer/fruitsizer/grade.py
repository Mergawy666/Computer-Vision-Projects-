"""Ripeness from colour (stretch goal): HSV thresholds -> colour fractions -> ripeness index -> grade."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict

import cv2
import numpy as np

from .config import Config, RipenessProfile

COLOURS = ("green", "yellow", "orange", "red", "dark")


@dataclass
class Grade:
    label: str                                  # unripe | half-ripe | ripe | overripe | n/a
    index: float = float("nan")                 # 0 = unripe ... 1 = ripe
    fractions: Dict[str, float] = field(default_factory=dict)     # share of each colour (coloured + dark = 1)


def white_balance(img: np.ndarray, bg: np.ndarray, cfg: Config) -> np.ndarray:
    """Scale the channels so that the background becomes grey (its brightness is kept).

    Only done when the background is nearly neutral: balancing on a wooden table
    would turn the wood grey and the tomatoes blue.
    """
    c = np.median(bg.reshape(-1, 3), axis=0)
    sat = 255 * (c.max() - c.min()) / max(float(c.max()), 1.0)
    if not cfg.white_balance or sat > cfg.neutral_sat or c.max() < 40:
        return img
    gain = c.mean() / np.maximum(c, 1.0)
    return np.clip(img.astype(np.float32) * gain, 0, 255).astype(np.uint8)


def hsv_classes(hsv: np.ndarray, cfg: Config) -> Dict[str, np.ndarray]:
    """Boolean masks, one per colour class. Pixels in no class (glare, grey, blue) are ignored."""
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    # relative to the item itself, so that a photo taken in dim light is not full of "spoiled" fruit
    dark = v < max(cfg.dark_value, cfg.dark_ratio * np.percentile(v, 90))
    col = (s >= cfg.min_sat) & ~dark
    return {
        "green": col & (h >= cfg.yellow_hue_max) & (h < cfg.green_hue_max),
        "yellow": col & (h >= cfg.orange_hue_max) & (h < cfg.yellow_hue_max),
        "orange": col & (h >= cfg.red_hue_max) & (h < cfg.orange_hue_max),
        "red": col & ((h < cfg.red_hue_max) | (h >= cfg.red_hue_min)),
        "dark": dark,
    }


def grade(balanced: np.ndarray, item_mask: np.ndarray, width_px: float, profile: RipenessProfile, cfg: Config) -> Grade:
    if not profile.gradable:
        return Grade("n/a")
    k = max(3, int(2 * cfg.grade_erode * width_px) | 1)
    x, y, w, h = cv2.boundingRect(item_mask)
    core = cv2.erode(cv2.copyMakeBorder(item_mask[y:y + h, x:x + w], 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0),
                     cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)), borderValue=0)[1:-1, 1:-1] > 0
    if core.sum() < 50:
        return Grade("n/a")
    hsv = cv2.cvtColor(balanced[y:y + h, x:x + w], cv2.COLOR_BGR2HSV)[core]
    counts = {n: int(m.sum()) for n, m in hsv_classes(hsv, cfg).items()}
    total = sum(counts.values())
    if total < cfg.min_coloured * len(hsv):
        return Grade("n/a")
    frac = {n: c / total for n, c in counts.items()}
    coloured = 1 - frac["dark"]
    index = sum(frac[n] * getattr(profile, n) for n in ("green", "yellow", "orange", "red")) / coloured if coloured > 0 else float("nan")
    if frac["dark"] >= cfg.overripe_dark:
        label = "overripe"
    elif index < cfg.unripe_below:
        label = "unripe"
    elif index > cfg.ripe_above:
        label = "ripe"
    else:
        label = "half-ripe"
    return Grade(label, float(index), frac)
