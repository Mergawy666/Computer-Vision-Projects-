"""All tunable parameters in one place.

Every number that influences a decision lives here, so the whole system can be
audited (and tuned for a new camera) by reading a single dataclass.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

# Trapezoid corners as fractions of (width, height): bottom-left, top-left,
# top-right, bottom-right.
DEFAULT_ROI: Tuple[Tuple[float, float], ...] = ((0.04, 0.95), (0.40, 0.64), (0.60, 0.64), (0.96, 0.95))

# ROI for the real 1920x1080 highway clip. The horizon sits at ~40% of the height
# (the synthetic camera has it much lower), so the trapezoid starts higher and is
# narrower: wide enough for the double yellow line and the white edge line, but
# without the oncoming lane's white line, the grass or the gravel shoulder.
REAL_ROI: Tuple[Tuple[float, float], ...] = ((0.19, 0.96), (0.40, 0.50), (0.53, 0.50), (0.82, 0.96))


@dataclass
class Config:
    # --- 1. pre-processing -------------------------------------------------
    blur_ksize: int = 5
    night_brightness: float = 70.0   # mean ROI grey level below which "night" mode switches on
    clahe_clip: float = 3.0          # contrast boost used in night mode

    # --- 2. edges ----------------------------------------------------------
    canny_low: int = 50
    canny_high: int = 150
    night_canny_low: int = 25
    night_canny_high: int = 75

    # --- 3. region of interest --------------------------------------------
    roi: Tuple[Tuple[float, float], ...] = DEFAULT_ROI

    # --- 4. Hough transform ------------------------------------------------
    hough_threshold: int = 25
    min_line_len_frac: float = 0.05   # of frame height
    max_line_gap_frac: float = 0.06   # of frame height

    # --- 4b. paint test: a marking is a BRIGHT STRIPE, a road edge is only a step ---
    paint_kernel_frac: float = 0.05   # white top-hat kernel, fraction of frame width (> paint width)
    paint_contrast: float = 14.0      # min mean top-hat response along a segment (grey levels)
    paint_relative: float = 0.5       # ... and at least this share of the clearest segment's response

    # --- 5. left / right separation (explainable rules) ---------------------
    min_abs_slope: float = 0.40       # |dy/dx| below this = near-horizontal -> ignore
    max_abs_slope: float = 4.00       # above this = near-vertical -> ignore
    side_limit: float = 0.62          # left lines must lie left of 62% of width (mirror for right)
    cluster_frac: float = 0.04        # width of the histogram bin used to find the dominant line
    cluster_tol_frac: float = 0.05    # keep segments within this distance of a group's centre
    inner_ratio: float = 0.25         # a group needs this share of the strongest group's evidence to count
    min_evidence_frac: float = 0.06   # total segment length needed (fraction of frame height)
    min_lane_width_frac: float = 0.20  # plausible lane width at ROI bottom (fraction of frame width)
    max_lane_width_frac: float = 0.95

    # --- 6. temporal smoothing ----------------------------------------------
    alpha: float = 0.30               # EMA weight of the newest measurement
    max_hold: int = 10                # frames a lane is kept alive without a measurement
    max_jump_frac: float = 0.05       # reject a measurement this far (fraction of width) from the track ...
    jump_growth_frac: float = 0.01    # ... plus this much more for every frame the lane was not seen

    # --- 7. lane-departure warning (stretch goal) ---------------------------
    lane_width_m: float = 3.5         # real lane width used to convert pixels to metres
    warn_offset_m: float = 0.50       # warn when the car is this far from the lane centre
    clear_offset_m: float = 0.35      # hysteresis: warning clears below this
    warn_frames: int = 3              # consecutive frames needed before warning fires
    camera_offset_px: float = 0.0     # camera mounting error (+ = camera right of car centre)


# Overrides tuned on real dashcam footage (daylight, 1080p, yellow left / white right).
# Everything not listed keeps the default above. Use with `--preset real` or
# `Config(**REAL_DASHCAM)`.
REAL_DASHCAM = dict(
    roi=REAL_ROI,
    canny_low=20,              # yellow paint on grey asphalt is a weak step in grayscale:
    canny_high=60,             # at 50/150 most of its edges vanish, only white paint survives
    hough_threshold=30,        # a little stricter, to offset the extra edges from the lower Canny
    min_line_len_frac=0.04,    # short enough for a single distant yellow dash
    max_line_gap_frac=0.04,
    paint_relative=0.25,       # yellow is far dimmer than white; 0.5 rejected it next to the white line
    alpha=0.20,                # steadier overlay while only dashes are visible
)

PRESETS = {"default": {}, "real": REAL_DASHCAM}
