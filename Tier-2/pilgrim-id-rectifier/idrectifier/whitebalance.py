"""Global white balance: Gray-World and White-Patch, computed in linear light.

Both methods use the diagonal (von Kries) model: a colour cast is undone by
multiplying each channel by one gain. Light adds up linearly on the sensor but
a JPEG stores gamma-encoded values, so pixels are decoded first, scaled, then
encoded again. That is also where a camera's ISP does it.
"""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

from . import config

METHODS = ("gray-world", "white-patch", "none")


def _decode(v: np.ndarray) -> np.ndarray:
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)


def _encode(v: np.ndarray) -> np.ndarray:
    v = np.clip(v, 0, 1)
    return np.where(v <= 0.0031308, v * 12.92, 1.055 * v ** (1 / 2.4) - 0.055)


_LINEAR = _decode(np.arange(256) / 255.0).astype("float32")


def srgb_to_linear(image: np.ndarray) -> np.ndarray:
    """uint8 sRGB -> float32 linear light in 0..1."""
    return _LINEAR[image]


def linear_to_srgb(linear: np.ndarray) -> np.ndarray:
    """float linear light -> uint8 sRGB (values outside 0..1 are clipped)."""
    return np.round(_encode(linear) * 255).astype(np.uint8)


def estimate_gains(image: np.ndarray, method: Optional[str] = None) -> np.ndarray:
    """Per-channel (B, G, R) gains that neutralise the colour cast.

    gray-world  : the average colour of the scene is assumed to be grey,
                  so  gain_c = mean(all channels) / mean(channel c)
    white-patch : the brightest surface is assumed to be white, so
                  gain_c = max / high percentile of channel c

    Burnt-out and almost black pixels are ignored because they carry no
    colour. Gains are scaled so the smallest is 1: pure white stays white
    instead of picking up a tint.
    """
    method = method or config.WB_METHOD
    if method not in METHODS:
        raise ValueError(f"white balance must be one of {METHODS}, got {method!r}")
    if method == "none":
        return np.ones(3)

    px = image.reshape(-1, 3)
    usable = px[(px.max(axis=1) <= config.WB_CLIP_LEVEL) & (px.max(axis=1) >= config.WB_DARK_LEVEL)]
    if len(usable) < 0.02 * len(px):  # almost everything is clipped or black
        return np.ones(3)
    lin = srgb_to_linear(usable)
    if method == "gray-world":
        level = lin.mean(axis=0, dtype=np.float64)
    else:
        level = np.percentile(lin, config.WB_PERCENTILE, axis=0)
    gains = level.max() / np.maximum(level, 1e-6)
    return np.minimum(gains, config.WB_MAX_GAIN)


def apply_gains(image: np.ndarray, gains: np.ndarray) -> np.ndarray:
    """Multiply the channels in linear light (done with one lookup table each)."""
    lut = linear_to_srgb(_LINEAR[:, None] * np.asarray(gains)[None, :])
    return cv2.LUT(image, lut.reshape(256, 1, 3))


def white_balance(image: np.ndarray, method: Optional[str] = None) -> np.ndarray:
    return apply_gains(image, estimate_gains(image, method))
