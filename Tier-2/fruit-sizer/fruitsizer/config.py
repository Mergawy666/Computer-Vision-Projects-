"""All tunable parameters in one place."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass
class Config:
    # --- pre-processing -----------------------------------------------------
    max_dim: int = 1600               # photos are down-scaled so the longest side is at most this
    # --- calibration (reference card) ------------------------------------------
    card_min_area: float = 0.005      # smallest / largest card, as a fraction of the photo
    card_max_area: float = 0.30
    a4_min_area: float = 0.10
    tilted_ratio_tol: float = 0.20    # second look for a card squeezed by a tilted camera (first look: 0.10)
    card_edge_share: float = 0.40     # innermost edge at least this strong (share of the strongest) is the card's own
    card_shadow_mm: float = 2.5       # ... looked for up to this far inside, so a thin shadow beside the card is skipped
    use_homography: bool = True       # False = one px/mm value for the whole photo (only right with no tilt)
    # --- produce height correction -----------------------------------------------
    correct_height: bool = True       # the widest part of a fruit is above the table, so it looks bigger than it is
    height_ratio: float = 0.90        # assumed height / width of an item lying on the table
    default_focal_35mm: float = 26.0  # phone main camera, used only when the photo has no EXIF focal length
    camera_height_mm: Optional[float] = None   # measured camera-to-table distance; overrides the focal length
    # --- segmentation ----------------------------------------------------------------
    method: str = "otsu"              # "otsu" | "grabcut" (Otsu mask refined by GrabCut; slower)
    blur_sigma: float = 1.5           # Gaussian blur before the colour distance is computed
    shadow_min: float = 0.40          # background darkened down to this fraction is treated as shadow
    otsu_min: float = 8.0             # Otsu's threshold (Lab colour distance) is kept inside this range
    otsu_max: float = 16.0
    edge_fraction: float = 0.40       # the outline is where the distance falls to this fraction of the skin next to it
    edge_band_mm: float = 4.0         # ... and may move by up to this much (0 = keep Otsu's outline)
    open_mm: float = 4.0              # morphological opening: removes stems, crumbs, shadow fringes
    close_mm: float = 3.0             # morphological closing: fills glare and small gaps
    item_close_mm: float = 10.0       # second closing, done per item: repairs notches without merging neighbours
    grabcut_iters: int = 2
    grabcut_band_mm: float = 4.0      # GrabCut may move the outline by up to this much
    # --- which blobs are produce ----------------------------------------------------------
    min_size_mm: float = 15.0         # ignore blobs whose shorter side is below this
    max_size_mm: float = 400.0        # ... or whose longer side is above this
    min_solidity: float = 0.90        # below this the outline is concave: touching items or a curved fruit
    # --- ripeness (OpenCV HSV: H 0-179, S and V 0-255) ----------------------------------------
    grade_erode: float = 0.12         # skip the rim of the item (fraction of its width) when reading colour
    white_balance: bool = True        # neutralise the colour cast using the background, if that is near-neutral
    neutral_sat: int = 70             # a background more saturated than this (wood) is not used for white balance
    red_hue_min: int = 170            # red:    H >= 170 or H < 9
    red_hue_max: int = 9
    orange_hue_max: int = 21          # orange:  9 <= H < 21
    yellow_hue_max: int = 33          # yellow: 21 <= H < 33
    green_hue_max: int = 90           # green:  33 <= H < 90
    min_sat: int = 60                 # less saturated pixels carry no colour (glare, grey)
    dark_value: int = 40              # darker pixels count as brown / spoiled ...
    dark_ratio: float = 0.42          # ... and so do pixels below this fraction of the item's bright parts
    overripe_dark: float = 0.20       # this fraction of dark pixels means "overripe"
    unripe_below: float = 0.20        # ripeness index below this is "unripe" ...
    ripe_above: float = 0.85          # ... above this "ripe", in between "half-ripe"
    min_coloured: float = 0.25        # fewer coloured pixels than this: no grade


@dataclass(frozen=True)
class RipenessProfile:
    """How ripe each colour is (0 = unripe, 1 = ripe) for one kind of produce."""
    green: float
    yellow: float
    orange: float
    red: float
    gradable: bool = True


PROFILES = {
    "default": RipenessProfile(green=0.0, yellow=0.5, orange=1.0, red=1.0),        # tomato, orange, pepper, mango
    "yellow": RipenessProfile(green=0.0, yellow=1.0, orange=1.0, red=1.0),         # banana, lemon
    "none": RipenessProfile(0.0, 0.0, 0.0, 0.0, gradable=False),                   # cucumber, lime: size only
}
