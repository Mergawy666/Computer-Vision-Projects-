"""Design check: recognise a coin face by its relief (SIFT keypoints + RANSAC).

Some older Egyptian coins share size *and* colour but not value - the 1972 5 piastres and the 1984
10 piastres are both 25 mm copper-nickel. The only thing left to look at is the design. Each coin is
cropped to a standard size, SIFT keypoints are matched with the reference photo of every design in
the coin table, and the matches must agree on one rotation (a coin can lie at any angle).
"""

from __future__ import annotations

from functools import lru_cache
from typing import Optional, Sequence, Tuple

import cv2
import numpy as np

from .coins import CoinType
from .config import Config
from .detect import Circle

SIZE = 320          # side of the normalised coin crop, px


def crop_coin(image: np.ndarray, c: Circle) -> np.ndarray:
    """Coin cut out and resampled to SIZE x SIZE (rim touching the sides)."""
    s = SIZE / (2 * c.r)
    M = np.float32([[s, 0, SIZE / 2 - s * c.x], [0, s, SIZE / 2 - s * c.y]])
    return cv2.warpAffine(image, M, (SIZE, SIZE), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def _features(crop: np.ndarray):
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    gray = cv2.createCLAHE(3.0, (4, 4)).apply(gray)
    mask = np.zeros(gray.shape, np.uint8)
    cv2.circle(mask, (SIZE // 2, SIZE // 2), int(0.44 * SIZE), 255, -1)      # skip the bead ring: it fits every coin
    return cv2.SIFT_create(contrastThreshold=0.02).detectAndCompute(gray, mask)


@lru_cache(maxsize=64)
def _template(path: str):
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"design image not found: {path}")
    return _features(cv2.resize(img, (SIZE, SIZE), interpolation=cv2.INTER_AREA))


def count_inliers(fa, fb) -> int:
    """Matches that agree on one rotation (scale must stay ~1: both crops are normalised)."""
    (ka, da), (kb, db) = fa, fb
    if da is None or db is None or len(ka) < 2 or len(kb) < 2:
        return 0
    good = [p[0] for p in cv2.BFMatcher(cv2.NORM_L2).knnMatch(da, db, k=2) if len(p) == 2 and p[0].distance < 0.8 * p[1].distance]
    if len(good) < 4:
        return 0
    src = np.float32([ka[m.queryIdx].pt for m in good])
    dst = np.float32([kb[m.trainIdx].pt for m in good])
    cv2.setRNGSeed(0)
    M, inl = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=6.0)
    if M is None or not 0.85 < float(np.hypot(M[0, 0], M[1, 0])) < 1.18:
        return 0
    return int(inl.sum())


def recognise(image: np.ndarray, c: Circle, table: Sequence[CoinType], cfg: Config) -> Tuple[Optional[CoinType], int]:
    """The coin type whose design matches best, or (None, inliers) when nothing is convincing."""
    with_design = [t for t in table if t.design]
    if not with_design:
        return None, 0
    f = _features(crop_coin(image, c))
    scores = [count_inliers(f, _template(t.design)) for t in with_design]
    order = np.argsort(scores)[::-1]
    best, second = scores[order[0]], scores[order[1]] if len(scores) > 1 else 0
    if best < cfg.design_min_inliers or best < 2 * second:
        return None, best
    return with_design[order[0]], best
