"""All tunable parameters of the scanning pipeline, in one place."""

# --- Edge detection -------------------------------------------------------
WORK_HEIGHT = 1200         # detection runs on a copy downscaled to this height
BLUR_KSIZE = 5             # Gaussian blur before Canny (odd)
CANNY_LOW_FACTOR = 0.66    # low threshold  = factor * median gray level
CANNY_HIGH_FACTOR = 1.33   # high threshold = factor * median gray level
EDGE_KERNEL = 3            # dilate / close kernel that joins broken edges

# --- Page outline ---------------------------------------------------------
MIN_AREA_FRAC = 0.15       # page must cover at least this share of the frame
MAX_AREA_FRAC = 0.98       # ... and at most this (rejects the frame itself)
APPROX_EPS = (0.02, 0.03, 0.05)  # approxPolyDP tolerance / perimeter, in order
CROP_INSET = 0.016         # trim this share of the page's short side per edge

# --- Adaptive threshold (bw mode) -----------------------------------------
# Sizes are shares of the page's short side, so small and large photos behave
# alike; both are rounded up to an odd number of pixels.
PRE_BLUR_FRAC = 0.002      # blur that calms paper grain first (never below 3 px)
ADAPTIVE_BLOCK_FRAC = 0.04  # neighbourhood the threshold compares against
ADAPTIVE_C = 9             # pixel must be this much darker than its surroundings
MIN_SPECK_FRAC = 6e-6      # drop black specks smaller than this share of the page
