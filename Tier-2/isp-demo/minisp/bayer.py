"""Bayer colour filter array (CFA) helpers and the sensor simulator."""

import cv2
import numpy as np

from . import config

_CHANNEL = {"R": 0, "G": 1, "B": 2}


def check_pattern(pattern: str) -> str:
    pattern = pattern.upper()
    if pattern not in config.BAYER_PATTERNS:
        raise ValueError(f"Unknown Bayer pattern {pattern!r}; use {config.BAYER_PATTERNS}")
    return pattern


def cfa_channels(height: int, width: int, pattern: str) -> np.ndarray:
    """Return an HxW array holding 0, 1 or 2 (R, G, B): the filter on each pixel."""
    tile = np.array([_CHANNEL[c] for c in check_pattern(pattern)], np.uint8).reshape(2, 2)
    return np.tile(tile, (height // 2 + 1, width // 2 + 1))[:height, :width]


def mosaic(rgb: np.ndarray, pattern: str) -> np.ndarray:
    """Keep only the one colour per pixel that the Bayer filter lets through."""
    cfa = cfa_channels(*rgb.shape[:2], pattern)
    return np.take_along_axis(rgb, cfa[..., None].astype(np.intp), axis=2)[..., 0]


def colorize_mosaic(plane: np.ndarray, pattern: str) -> np.ndarray:
    """Show a mosaic as RGB by painting each sample in its own filter colour."""
    cfa = cfa_channels(*plane.shape, pattern)
    return np.where(cfa[..., None] == np.arange(3), plane[..., None], 0).astype(plane.dtype)


def srgb_to_linear(srgb: np.ndarray) -> np.ndarray:
    """Undo the sRGB transfer curve. Input and output are in [0, 1]."""
    srgb = np.asarray(srgb, np.float32)
    return np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4).astype(
        np.float32
    )


def simulate_sensor(
    rgb8: np.ndarray,
    pattern: str = config.DEFAULT_PATTERN,
    black_level: int = config.DEFAULT_BLACK_LEVEL,
    noise: bool = True,
) -> np.ndarray:
    """Turn a finished 8-bit sRGB image back into a 12-bit Bayer mosaic.

    This runs the ISP in reverse: undo gamma, undo white balance, drop two of
    the three colours at each pixel, add the black-level pedestal, add noise.
    """
    linear = srgb_to_linear(rgb8 / np.float32(255))
    linear = linear * np.array(config.SIM_SENSOR_RESPONSE, np.float32)
    signal = mosaic(linear, pattern) * (config.WHITE_LEVEL - black_level)
    if noise:
        rng = np.random.default_rng(config.SIM_SEED)
        sigma = np.sqrt(config.SIM_READ_NOISE_DN**2 + config.SIM_SHOT_NOISE * signal)
        signal = signal + rng.standard_normal(signal.shape, np.float32) * sigma
    return np.clip(np.rint(signal + black_level), 0, config.WHITE_LEVEL).astype(np.uint16)


def shrink_mosaic(plane: np.ndarray, max_side: int) -> np.ndarray:
    """Reduce a mosaic without mixing colours.

    An ordinary resize would blend red, green and blue samples. Here the four
    CFA positions are separated, resized on their own and interleaved again.
    """
    height, width = (s - s % 2 for s in plane.shape)
    scale = min(1.0, max_side / max(height, width))
    if scale == 1.0:
        return plane[:height, :width]
    half_h, half_w = (max(1, round(s * scale / 2)) for s in (height, width))
    out = np.empty((half_h * 2, half_w * 2), np.float32)
    for y in (0, 1):
        for x in (0, 1):
            site = plane[y:height:2, x:width:2].astype(np.float32)
            out[y::2, x::2] = cv2.resize(site, (half_w, half_h), interpolation=cv2.INTER_AREA)
    return out
