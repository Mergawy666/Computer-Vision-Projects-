"""Gaussian blur -> HoughCircles -> radius refinement -> calibrated size bins -> colour check -> total."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import cv2
import numpy as np

from .calibrate import Calibration, find_reference
from .classify import Coin, classify
from .coins import DEFAULT_TABLE, CoinType, diameter_range
from .config import Config
from .detect import Circle, detect_circles


class CalibrationError(RuntimeError):
    pass


@dataclass
class CountResult:
    coins: List[Coin]
    calibration: Calibration
    scale: float                          # factor applied to the input photo (<= 1)
    image: np.ndarray                     # the (possibly down-scaled) photo that was analysed
    table: Sequence[CoinType]
    cfg: Config
    circles: List[Circle] = field(default_factory=list)

    @property
    def total(self) -> float:
        return round(sum(c.value for c in self.coins), 2)

    @property
    def counts(self) -> Dict[str, int]:
        cnt = Counter(c.kind.name if c.kind else "unknown" for c in self.coins)
        return dict(cnt)

    @property
    def n_coins(self) -> int:
        return sum(1 for c in self.coins if c.kind is not None)


class CoinCounter:
    def __init__(self, cfg: Optional[Config] = None, table: Optional[Sequence[CoinType]] = None):
        self.cfg = cfg or Config()
        self.table = list(table) if table else list(DEFAULT_TABLE)

    def count(self, image: np.ndarray, reference: str = "card", px_per_mm: Optional[float] = None) -> CountResult:
        cfg = self.cfg
        h, w = image.shape[:2]
        scale = min(1.0, cfg.max_dim / float(max(h, w)))
        img = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else image.copy()

        # 1. scale calibration from the reference object (or a manual value)
        if px_per_mm is not None:
            calib = Calibration(px_per_mm * scale, "manual")
        else:
            if reference not in ("card", "a4"):
                raise CalibrationError("give a reference ('card' or 'a4') or --px-per-mm")
            calib = find_reference(img, reference)
            if calib is None:
                raise CalibrationError(f"could not find the {reference.upper()} reference in the photo "
                                       f"(fully visible, good contrast?) - or pass --px-per-mm")
        ppm = calib.px_per_mm

        # 2. circles: search only radii that a real Egyptian coin can have at this scale
        d_lo, d_hi = diameter_range(self.table)
        r_min = d_lo / 2 * ppm * (1 - cfg.radius_margin)
        r_max = d_hi / 2 * ppm * (1 + cfg.radius_margin)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        exclude = None
        if calib.polygon is not None and calib.source == "card":
            exclude = np.zeros(gray.shape, np.uint8)
            cv2.fillPoly(exclude, [calib.polygon.astype(np.int32)], 255)
            exclude = cv2.dilate(exclude, np.ones((9, 9), np.uint8))
        circles = detect_circles(gray, r_min, r_max, cfg, exclude)

        # 3. denominations (size, then colour) and total
        coins = classify(circles, img, ppm, self.table, cfg, exclude)
        coins.sort(key=lambda c: (round(c.y / (2 * c.r_px)), c.x))
        return CountResult(coins, calib, scale, img, self.table, cfg, circles)
