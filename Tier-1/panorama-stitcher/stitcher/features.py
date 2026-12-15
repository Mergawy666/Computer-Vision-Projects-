"""Step 1-2: keypoint detection, description and ratio-test matching."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import cv2
import numpy as np

from .config import Config


@dataclass
class Features:
    pts: np.ndarray        # (N, 2) float32 keypoint positions
    desc: np.ndarray       # (N, D) descriptors
    size: Tuple[int, int]  # (w, h)


def detect(image: np.ndarray, cfg: Config) -> Features:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    if cfg.detector == "sift":
        det = cv2.SIFT_create(nfeatures=cfg.n_features)
    elif cfg.detector == "orb":
        det = cv2.ORB_create(nfeatures=cfg.n_features, scaleFactor=1.2, nlevels=8)
    else:
        raise ValueError("detector must be 'sift' or 'orb'")
    kps, desc = det.detectAndCompute(gray, None)
    h, w = gray.shape[:2]
    if desc is None or len(kps) == 0:
        return Features(np.zeros((0, 2), np.float32), np.zeros((0, 128), np.float32), (w, h))
    pts = np.float32([k.pt for k in kps]).reshape(-1, 2)
    return Features(pts, desc, (w, h))


def match(fa: Features, fb: Features, cfg: Config) -> Tuple[np.ndarray, np.ndarray]:
    """kNN match fa -> fb and keep matches passing Lowe's ratio test.

    Returns index arrays ``(ia, ib)`` into ``fa.pts`` / ``fb.pts``.
    """
    empty = np.zeros(0, int)
    if len(fa.pts) < 2 or len(fb.pts) < 2:
        return empty, empty
    norm = cv2.NORM_L2 if cfg.detector == "sift" else cv2.NORM_HAMMING
    knn = cv2.BFMatcher(norm).knnMatch(fa.desc, fb.desc, k=2)
    ia, ib = [], []
    for pair in knn:
        if len(pair) == 2 and pair[0].distance < cfg.ratio * pair[1].distance:
            ia.append(pair[0].queryIdx)
            ib.append(pair[0].trainIdx)
    return np.array(ia, int), np.array(ib, int)
