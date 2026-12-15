"""Run the stages in order and keep every intermediate image."""

from dataclasses import dataclass

import numpy as np

from . import config, stages
from .bayer import colorize_mosaic

STAGES = (
    "1. Bayer mosaic",
    "2. Black level",
    "3. Demosaic",
    "4. White balance",
    "5. Gamma (final)",
)

Gains = tuple[float, float, float]


@dataclass
class RawFrame:
    """One Bayer frame on the 12-bit scale, plus what we know about it."""

    mosaic: np.ndarray
    pattern: str = config.DEFAULT_PATTERN
    black_level: float = 0.0
    as_shot_gains: Gains | None = None  # gains the camera (or simulator) recorded
    reference: np.ndarray | None = None  # 8-bit RGB image to compare against
    reference_label: str = ""
    note: str = ""


@dataclass(frozen=True)
class ISPParams:
    black_level: float = config.DEFAULT_BLACK_LEVEL
    gains: Gains = (1.0, 1.0, 1.0)
    gamma: float = config.DEFAULT_GAMMA
    demosaic: str = config.DEFAULT_DEMOSAIC


@dataclass(frozen=True)
class ISPResult:
    """8-bit RGB pictures of each stage, keyed by the names in STAGES."""

    images: dict[str, np.ndarray]

    @property
    def final(self) -> np.ndarray:
        return self.images[STAGES[-1]]


def run_isp(frame: RawFrame, params: ISPParams) -> ISPResult:
    """Mosaic -> black level -> demosaic -> white balance -> gamma."""
    signal = stages.subtract_black_level(frame.mosaic, params.black_level)
    rgb = stages.demosaic(signal, frame.pattern, params.demosaic)
    balanced = stages.white_balance(rgb, params.gains)
    final = stages.gamma_correct(balanced, params.gamma)

    raw_view = frame.mosaic.astype(np.float32) / config.WHITE_LEVEL
    views = (
        colorize_mosaic(raw_view, frame.pattern),
        colorize_mosaic(signal, frame.pattern),
        rgb,
        balanced,
        final,
    )
    return ISPResult({name: stages.to_uint8(v) for name, v in zip(STAGES, views)})


def auto_gains(
    frame: RawFrame, black_level: float, demosaic: str = config.DEFAULT_DEMOSAIC
) -> Gains:
    """Gray-World gains for a frame at the given black level."""
    signal = stages.subtract_black_level(frame.mosaic, black_level)
    return stages.gray_world_gains(stages.demosaic(signal, frame.pattern, demosaic))
