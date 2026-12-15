"""All tunable parameters in one place."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Config:
    # --- features & matching -------------------------------------------------
    detector: str = "sift"          # sift | orb
    n_features: int = 4000
    ratio: float = 0.75             # Lowe ratio test
    # --- geometry ---------------------------------------------------------------
    ransac: str = "opencv"          # opencv | numpy (from-scratch DLT + RANSAC)
    ransac_thresh: float = 3.0      # inlier reprojection threshold (px); grows with photos larger than 1280 px
    min_inliers: int = 12           # a pair needs at least this many inliers ...
    inlier_base: float = 8.0        # ... and  inliers > base + frac * matches  (Brown & Lowe)
    inlier_frac: float = 0.30
    projection: str = "auto"        # auto | planar | cylindrical
    auto_planar_limit_deg: float = 100.0   # auto: wider than this -> cylindrical
    # --- compositing --------------------------------------------------------------
    blend: str = "multiband"        # multiband | feather | none
    bands: int = 7                  # pyramid levels: the cross-fade is ~2^bands px wide, so raise it with max_input_dim
    gain: bool = True               # exposure (gain) compensation
    crop: str = "inner"             # inner | bbox | none
    # --- size limits -----------------------------------------------------------------
    max_input_dim: int = 2400       # inputs are resized so the longest side is at most this
    max_canvas_px: int = 28_000_000  # output is down-scaled beyond this many pixels
    seed: int = 0
