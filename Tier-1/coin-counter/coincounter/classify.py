"""Denomination classification: size first, colour / ring structure second.

* size   - refined diameter in mm compared with each denomination (Gaussian likelihood)
* colour - stretch goal. Similar sizes (21/23/25 mm) are separated by *look*:
           silver (25 PT), gold (50 PT) and a gold centre inside a silver ring (1 pound).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .coins import CoinType
from .config import Config
from .detect import Circle


@dataclass
class Coin:
    x: float
    y: float
    r_px: float
    diameter_mm: float
    look: Optional[str]                 # measured: silver | gold | bimetal | None
    kind: Optional[CoinType]            # None = unknown object
    confidence: float
    size_only: Optional[CoinType]       # what size alone would have said
    flags: List[str] = field(default_factory=list)
    yellow_ring: float = 0.0
    yellow_centre: float = 0.0

    @property
    def value(self) -> float:
        return self.kind.value if self.kind else 0.0


# ------------------------------------------------------------------ colour ---
def _lab(image: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(image.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB)


def _disk_stat(lab: np.ndarray, c: Circle, r0: float, r1: float) -> np.ndarray:
    """Median Lab colour in the annulus r0*R .. r1*R of a circle."""
    R = c.r
    x0, y0 = int(max(c.x - R, 0)), int(max(c.y - R, 0))
    x1, y1 = int(min(c.x + R + 1, lab.shape[1])), int(min(c.y + R + 1, lab.shape[0]))
    patch = lab[y0:y1, x0:x1]
    yy, xx = np.mgrid[y0:y1, x0:x1]
    rr = np.hypot(xx - c.x, yy - c.y) / R
    m = (rr >= r0) & (rr <= r1)
    return np.median(patch[m], axis=0) if m.sum() > 10 else np.zeros(3)


def background_lab(lab: np.ndarray, circles: Sequence[Circle], exclude: Optional[np.ndarray]) -> np.ndarray:
    """Median colour of the plain background (everything that is not a coin or the reference)."""
    h, w = lab.shape[:2]
    m = np.ones((h, w), np.uint8)
    for c in circles:
        cv2.circle(m, (int(c.x), int(c.y)), int(c.r * 1.25), 0, -1)
    if exclude is not None:
        m[exclude > 0] = 0
    sample = lab[::8, ::8][m[::8, ::8] > 0]
    return np.median(sample, axis=0) if len(sample) > 50 else np.zeros(3)


def measure_looks(image: np.ndarray, circles: Sequence[Circle], cfg: Config,
                  exclude: Optional[np.ndarray] = None):
    """Per coin: yellowness (Lab b*) of the rim ring and of the centre, relative to the background."""
    lab = _lab(image)
    bg = background_lab(lab, circles, exclude) if cfg.bg_white_balance else np.zeros(3)
    ring, centre = [], []
    for c in circles:
        ring.append(_disk_stat(lab, c, 0.78, 0.92)[2] - bg[2])
        centre.append(_disk_stat(lab, c, 0.0, 0.40)[2] - bg[2])
    return np.array(ring), np.array(centre)


def gold_threshold(ring: np.ndarray, centre: np.ndarray, cfg: Config) -> float:
    """Split 'yellow' from 'grey' metal: 2-means on all measurements when the two groups are clearly apart."""
    vals = np.concatenate([ring, centre])
    if len(vals) >= 4:
        lo, hi = vals.min(), vals.max()
        for _ in range(20):
            mid = (lo + hi) / 2
            a, b = vals[vals < mid], vals[vals >= mid]
            if len(a) == 0 or len(b) == 0:
                break
            lo, hi = a.mean(), b.mean()
        if hi - lo > 2 * cfg.bimetal_diff:
            return float((lo + hi) / 2)
    return cfg.gold_threshold


def look_of(ring_y: float, centre_y: float, thr: float, cfg: Config) -> str:
    if centre_y - ring_y > cfg.bimetal_diff and centre_y > thr:
        return "bimetal"
    return "gold" if (ring_y + centre_y) / 2 > thr else "silver"


# ---------------------------------------------------------------- the rule ---
def score_candidates(diameter_mm: float, look: Optional[str], table: Sequence[CoinType], cfg: Config) -> np.ndarray:
    s = np.array([-0.5 * ((diameter_mm - t.diameter_mm) / cfg.size_sigma_mm) ** 2 for t in table])
    if cfg.use_color and look is not None:
        s = s + np.array([0.0 if t.look == look else -cfg.color_penalty for t in table])
    return s


def classify(circles: Sequence[Circle], image: np.ndarray, px_per_mm: float, table: Sequence[CoinType],
             cfg: Config, exclude: Optional[np.ndarray] = None) -> List[Coin]:
    if not circles:
        return []
    ring, centre = measure_looks(image, circles, cfg, exclude) if cfg.use_color else (np.zeros(len(circles)),) * 2
    thr = gold_threshold(ring, centre, cfg)
    coins: List[Coin] = []
    for c, ry, cy in zip(circles, ring, centre):
        d = 2 * c.r / px_per_mm
        look = look_of(ry, cy, thr, cfg) if cfg.use_color else None
        size_scores = score_candidates(d, None, table, cfg)
        full = score_candidates(d, look, table, cfg)
        nearest = float(min(abs(d - t.diameter_mm) for t in table))
        post = np.exp(full - full.max())
        post /= post.sum()
        best = int(np.argmax(full))
        flags: List[str] = []
        kind: Optional[CoinType] = table[best]
        h_img, w_img = image.shape[:2]
        slack = 0.12 * c.r
        if c.x - c.r < -slack or c.y - c.r < -slack or c.x + c.r > w_img + slack or c.y + c.r > h_img + slack:
            kind, flags = None, ["cut off by the image border"]      # a partly visible coin cannot be sized reliably
        elif nearest > cfg.unknown_mm:
            kind, flags = None, ["unknown size"]
        size_best = table[int(np.argmax(size_scores))]
        if kind is not None:
            if post[best] < 0.75:
                flags.append("ambiguous")
            if kind.value != size_best.value or kind.name != size_best.name:
                flags.append("colour decided")
        if c.support < 0.7:
            flags.append("weak edge")
        coins.append(Coin(c.x, c.y, c.r, d, look, kind, float(post[best]) if kind else 0.0,
                          size_best if nearest <= cfg.unknown_mm else None, flags, float(ry), float(cy)))
    return coins
