"""The ISP stages. Each one is a pure function: array in, new array out.

After black-level subtraction all data is linear float32 in [0, 1].
"""

import cv2
import numpy as np

from . import config
from .bayer import cfa_channels, check_pattern

# Bilinear interpolation weights. Green has twice as many samples as red or
# blue, so its nearest neighbours form a plus sign; red/blue need a full 3x3.
_KERNEL_G = np.array([[0, 1, 0], [1, 4, 1], [0, 1, 0]], np.float32)
_KERNEL_RB = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]], np.float32)

# OpenCV names Bayer layouts by pixels (1,1) and (1,2), not by the first row.
_CV2_EDGE_AWARE = {
    "RGGB": cv2.COLOR_BayerBG2RGB_EA,
    "BGGR": cv2.COLOR_BayerRG2RGB_EA,
    "GRBG": cv2.COLOR_BayerGB2RGB_EA,
    "GBRG": cv2.COLOR_BayerGR2RGB_EA,
}


def subtract_black_level(
    raw: np.ndarray, black_level: float, white_level: float = config.WHITE_LEVEL
) -> np.ndarray:
    """Remove the sensor's dark offset and normalise the signal to [0, 1]."""
    if not 0 <= black_level < white_level:
        raise ValueError(f"black_level must be in [0, {white_level}), got {black_level}")
    signal = (raw.astype(np.float32) - black_level) / (white_level - black_level)
    return np.clip(signal, 0.0, 1.0)


def demosaic_bilinear(plane: np.ndarray, pattern: str) -> np.ndarray:
    """Fill in the two missing colours per pixel by averaging neighbours.

    Dividing by the filtered mask makes the weights sum to one everywhere, so
    measured samples are kept exactly and image borders are handled correctly.
    """
    cfa = cfa_channels(*plane.shape, pattern)
    channels = []
    for index, kernel in enumerate((_KERNEL_RB, _KERNEL_G, _KERNEL_RB)):
        mask = (cfa == index).astype(np.float32)
        total = cv2.filter2D(plane * mask, -1, kernel, borderType=cv2.BORDER_CONSTANT)
        weight = cv2.filter2D(mask, -1, kernel, borderType=cv2.BORDER_CONSTANT)
        channels.append(total / weight)
    return np.stack(channels, axis=-1)


def demosaic_edge_aware(plane: np.ndarray, pattern: str) -> np.ndarray:
    """OpenCV's edge-aware demosaic: interpolates along edges, not across them."""
    quantised = np.rint(np.clip(plane, 0, 1) * 65535).astype(np.uint16)
    rgb = cv2.demosaicing(quantised, _CV2_EDGE_AWARE[check_pattern(pattern)])
    return rgb.astype(np.float32) / 65535


def demosaic(plane: np.ndarray, pattern: str, method: str = config.DEFAULT_DEMOSAIC) -> np.ndarray:
    """Convert a one-channel mosaic (HxW) into a full RGB image (HxWx3)."""
    if method == "bilinear":
        return demosaic_bilinear(plane, pattern)
    if method == "edge-aware":
        return demosaic_edge_aware(plane, pattern)
    raise ValueError(f"Unknown demosaic method {method!r}; use {config.DEMOSAIC_METHODS}")


def gray_world_gains(rgb: np.ndarray) -> tuple[float, float, float]:
    """Estimate white-balance gains by assuming the scene averages to gray.

    Gains are relative to green and limited to the slider range. Clipped pixels
    are ignored because their true colour is unknown.
    """
    pixels = rgb.reshape(-1, 3)
    usable = pixels[(pixels < config.GRAY_WORLD_CLIP).all(axis=1)]
    means = (usable if len(usable) else pixels).mean(axis=0, dtype=np.float64)
    low, high = config.GAIN_RANGE[:2]
    gains = means[1] / np.maximum(means, 1e-6) if means[1] > 1e-6 else np.ones(3)
    return tuple(float(g) for g in np.clip(gains, low, high))


def white_balance(rgb: np.ndarray, gains: tuple[float, float, float]) -> np.ndarray:
    """Multiply R, G and B by their own gain, then clip to the valid range."""
    return np.clip(rgb * np.asarray(gains, np.float32), 0.0, 1.0)


def gamma_correct(rgb: np.ndarray, gamma: float = config.DEFAULT_GAMMA) -> np.ndarray:
    """Brighten linear data for display: out = in ** (1 / gamma)."""
    if gamma <= 0:
        raise ValueError(f"gamma must be positive, got {gamma}")
    return np.power(np.clip(rgb, 0.0, 1.0), np.float32(1.0 / gamma))


def to_uint8(image: np.ndarray) -> np.ndarray:
    """Convert a [0, 1] float image to 8-bit."""
    return np.rint(np.clip(image, 0.0, 1.0) * 255).astype(np.uint8)
