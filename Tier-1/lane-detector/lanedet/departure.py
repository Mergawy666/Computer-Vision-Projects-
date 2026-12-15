"""Stretch goal: lane-departure warning from the offset to the lane centre."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .config import Config


@dataclass
class Departure:
    offset_m: Optional[float]   # + = car is right of lane centre, - = left
    warning: bool
    side: Optional[str]         # "LEFT" / "RIGHT" while warning
    status: str                 # OK / WARNING / ONE LANE / SEARCHING


class WarningState:
    """Hysteresis + persistence logic, shared by the live monitor and the evaluation oracle."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.count = 0
        self.active = False

    def reset(self) -> None:
        self.count, self.active = 0, False

    def update(self, offset_m: float) -> bool:
        cfg = self.cfg
        if abs(offset_m) > cfg.warn_offset_m:
            self.count += 1
        elif abs(offset_m) < cfg.clear_offset_m:
            self.count = 0
            self.active = False
        elif not self.active:
            self.count = 0
        if self.count >= cfg.warn_frames:
            self.active = True
        return self.active


class DepartureMonitor:
    """Flat-road, centred-camera approximation.

    At the bottom ROI row the lane is ``w`` pixels wide and really ``lane_width_m``
    metres wide, so one pixel = ``lane_width_m / w`` metres there. The car's
    centre is the image centre (shifted by ``camera_offset_px`` if the camera is
    not mounted on the car's axis).
    """

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.width_px: Optional[float] = None   # smoothed lane width at the bottom row
        self.state = WarningState(cfg)

    def update(self, left: Optional[np.ndarray], right: Optional[np.ndarray], img_w: int) -> Departure:
        cfg = self.cfg
        cx = img_w / 2.0 + cfg.camera_offset_px

        if left is not None and right is not None:
            w = float(right[0] - left[0])
            self.width_px = w if self.width_px is None else 0.9 * self.width_px + 0.1 * w
            centre, width_px, status = (left[0] + right[0]) / 2.0, w, "OK"
        elif self.width_px is not None and (left is not None or right is not None):
            if left is not None:
                centre = left[0] + self.width_px / 2.0
            else:
                centre = right[0] - self.width_px / 2.0
            width_px, status = self.width_px, "ONE LANE"
        else:
            self.state.reset()
            return Departure(None, False, None, "SEARCHING")

        offset = (cx - centre) * cfg.lane_width_m / width_px

        active = self.state.update(offset)

        side = ("RIGHT" if offset > 0 else "LEFT") if active else None
        return Departure(float(offset), active, side, "WARNING" if active else status)
