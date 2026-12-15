"""Step 1-2: grayscale, optional night enhancement, blur, Canny."""

from __future__ import annotations

import cv2
import numpy as np

from .config import Config


def to_gray(frame: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame


def preprocess(gray: np.ndarray, night: bool, cfg: Config) -> np.ndarray:
    """Optional CLAHE (night only) followed by Gaussian blur."""
    if night:
        gray = cv2.createCLAHE(clipLimit=cfg.clahe_clip, tileGridSize=(8, 8)).apply(gray)
    k = cfg.blur_ksize | 1
    return cv2.GaussianBlur(gray, (k, k), 0)


def canny(blurred: np.ndarray, night: bool, cfg: Config) -> np.ndarray:
    lo, hi = (cfg.night_canny_low, cfg.night_canny_high) if night else (cfg.canny_low, cfg.canny_high)
    return cv2.Canny(blurred, lo, hi)
