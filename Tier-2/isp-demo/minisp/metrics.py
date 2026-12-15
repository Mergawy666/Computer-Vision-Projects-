"""Similarity scores for the JPEG comparison."""

import cv2
import numpy as np


def match_size(reference: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """Resize a reference image to the ISP output's height and width."""
    height, width = shape[:2]
    if reference.shape[:2] == (height, width):
        return reference
    shrinking = reference.shape[0] > height
    method = cv2.INTER_AREA if shrinking else cv2.INTER_CUBIC
    return cv2.resize(reference, (width, height), interpolation=method)


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    """Peak signal-to-noise ratio in dB for 8-bit images. Higher is closer."""
    mse = np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2, dtype=np.float64)
    return float("inf") if mse == 0 else float(10 * np.log10(255**2 / mse))


def ssim(a: np.ndarray, b: np.ndarray) -> float:
    """Structural similarity on luma (Wang et al. 2004, 11x11 Gaussian window)."""
    x, y = (cv2.cvtColor(i, cv2.COLOR_RGB2GRAY).astype(np.float64) for i in (a, b))

    def blur(image):
        return cv2.GaussianBlur(image, (11, 11), 1.5)

    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    mx, my = blur(x), blur(y)
    vx, vy = blur(x * x) - mx * mx, blur(y * y) - my * my
    cov = blur(x * y) - mx * my
    score = ((2 * mx * my + c1) * (2 * cov + c2)) / ((mx**2 + my**2 + c1) * (vx + vy + c2))
    return float(score.mean())
