"""All tunable parameters in one place."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Config:
    # --- pre-processing -----------------------------------------------------
    max_dim: int = 1600               # photos are down-scaled so the longest side is at most this
    blur_sigma: float = 2.0           # Gaussian blur before HoughCircles
    # --- HoughCircles ----------------------------------------------------------
    hough_dp: float = 1.2
    hough_param1: float = 120.0       # upper Canny threshold
    hough_param2: float = 26.0        # accumulator threshold (lower = more circles, more false ones)
    radius_margin: float = 0.22       # search radii from table range -/+ this fraction
    min_dist_factor: float = 1.5      # min centre distance = factor * smallest radius
    # --- radius refinement ---------------------------------------------------------
    refine_angles: int = 96
    min_edge_support: float = 0.55    # fraction of angles needed to accept a circle
    # --- classification ----------------------------------------------------------------
    size_sigma_mm: float = 0.7        # expected diameter measurement noise
    color_penalty: float = 3.0        # log-likelihood penalty for a colour that does not match the denomination
    unknown_mm: float = 2.0           # farther than this from every known diameter => "unknown object"
    use_color: bool = True            # stretch goal: colour / ring-structure check
    bg_white_balance: bool = True     # measure colours relative to the (plain) background
    bimetal_diff: float = 8.0         # centre-vs-ring yellowness difference that means "bimetal"
    gold_threshold: float = 14.0      # fallback yellowness threshold (gold vs silver)
