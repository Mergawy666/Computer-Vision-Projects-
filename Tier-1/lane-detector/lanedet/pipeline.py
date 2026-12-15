"""The full per-frame pipeline.

    grayscale -> (night CLAHE) -> blur -> Canny -> ROI mask -> HoughLinesP
    -> slope-based left/right split -> dominant-line fit -> temporal smoothing
    -> lane-departure check
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from .config import Config
from .departure import Departure, DepartureMonitor
from .lines import (EMPTY, fit_lane, hough_segments, keep_painted, paint_response,
                    plausible_pair, select_line, split_left_right)
from .preprocess import canny, preprocess, to_gray
from .roi import roi_mask, roi_rows
from .tracking import LaneTrack


@dataclass
class FrameResult:
    left_raw: Optional[np.ndarray]    # this frame's own measurement [x_bottom, x_top]
    right_raw: Optional[np.ndarray]
    left: Optional[np.ndarray]        # smoothed / tracked lane
    right: Optional[np.ndarray]
    y_bottom: float
    y_top: float
    departure: Departure
    night: bool
    brightness: float
    blurred: np.ndarray               # intermediates, kept so every stage can be inspected
    edges_full: np.ndarray
    edges: np.ndarray
    tophat: np.ndarray
    segments: np.ndarray
    left_segments: np.ndarray
    right_segments: np.ndarray

    @property
    def offset_m(self) -> Optional[float]:
        return self.departure.offset_m

    @property
    def warning(self) -> bool:
        return self.departure.warning


class LaneDetector:
    """Stateful detector - feed it consecutive frames of one video."""

    def __init__(self, cfg: Optional[Config] = None):
        self.cfg = cfg or Config()
        self._shape = None
        self._mask = None
        self.reset()

    def reset(self) -> None:
        self._shape = None
        self._brightness: Optional[float] = None
        self._night = False
        self.left_track: Optional[LaneTrack] = None
        self.right_track: Optional[LaneTrack] = None
        self.monitor = DepartureMonitor(self.cfg)

    def _setup(self, shape) -> None:
        self._shape = shape[:2]
        self._mask = roi_mask(shape, self.cfg)
        w = shape[1]
        self.left_track = LaneTrack(self.cfg, w)
        self.right_track = LaneTrack(self.cfg, w)

    def _update_mode(self, gray: np.ndarray) -> float:
        """Day/night switch on the smoothed mean brightness inside the ROI."""
        mean = float(cv2.mean(gray, mask=self._mask)[0])
        self._brightness = mean if self._brightness is None else 0.9 * self._brightness + 0.1 * mean
        # hysteresis so the mode does not flicker around the threshold
        thr = self.cfg.night_brightness
        if self._night and self._brightness > thr * 1.15:
            self._night = False
        elif not self._night and self._brightness < thr:
            self._night = True
        return self._brightness

    def process(self, frame: np.ndarray) -> FrameResult:
        cfg = self.cfg
        if self._shape != frame.shape[:2]:
            self._setup(frame.shape)
        h, w = frame.shape[:2]
        y_b, y_t = roi_rows(frame.shape, cfg)

        gray = to_gray(frame)
        brightness = self._update_mode(gray)
        night = self._night

        blurred = preprocess(gray, night, cfg)
        edges_full = canny(blurred, night, cfg)
        edges = cv2.bitwise_and(edges_full, self._mask)

        segs = hough_segments(edges, cfg)
        tophat = paint_response(blurred, cfg)
        painted = keep_painted(segs, tophat, cfg)
        left_s, right_s = split_left_right(painted, w, cfg)
        left_s = select_line(left_s, y_b, w, cfg) if len(left_s) else EMPTY
        right_s = select_line(right_s, y_b, w, cfg) if len(right_s) else EMPTY

        left_m, ev_l = fit_lane(left_s, y_b, y_t, w, cfg)
        right_m, ev_r = fit_lane(right_s, y_b, y_t, w, cfg)
        if not plausible_pair(left_m, right_m, w, cfg):          # keep only the stronger one
            if ev_l >= ev_r:
                right_m = None
            else:
                left_m = None

        left = self.left_track.update(left_m)
        right = self.right_track.update(right_m)
        dep = self.monitor.update(left, right, w)

        return FrameResult(left_m, right_m, left, right, y_b, y_t, dep, night, brightness,
                           blurred, edges_full, edges, tophat, segs, left_s, right_s)
