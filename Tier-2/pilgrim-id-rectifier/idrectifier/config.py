"""All tunable parameters of the rectification pipeline, in one place."""

# --- Edge detection -------------------------------------------------------
WORK_HEIGHT = 1000         # detection runs on a copy downscaled to this height
BLUR_SIGMA = 1.6           # Gaussian blur before Canny; raise for grainy ground
LOG_STRENGTH = 60          # log curve: higher = more weight on edges in deep shade
CANNY_LOW = 30             # fixed thresholds work because the log curve makes an
CANNY_HIGH = 75            # edge equally strong in sun and in shade
EDGE_KERNEL = 3            # dilate / close kernel that joins broken edges

# --- Card outline ---------------------------------------------------------
MIN_AREA_FRAC = 0.08       # card must cover at least this share of the frame
MAX_AREA_FRAC = 0.98       # ... and at most this (rejects the frame itself)
APPROX_EPS = (0.02, 0.03, 0.05)  # approxPolyDP tolerance / perimeter, in order
HOUGH_LINES = 10           # border-line candidates kept per direction
MIN_SIDE_SUPPORT = 0.55    # share of EVERY side that must lie on a detected edge
CROP_INSET = 0.012         # trim this share of the card's short side per edge

# --- Paper strip (long tags cut off by the frame or bent) -----------------
STRIP_WHITE_SATURATION = 70   # HSV saturation below this counts as white paper
STRIP_MIN_AREA = 0.03         # strip must cover at least this share of the photo
STRIP_MIN_LENGTH = 1.1        # visible length / width must be at least this
STRIP_MIN_FILL = 0.85         # overlap between fitted outline and segmented paper
STRIP_MIN_GAIN = 1.2          # strip replaces a detected quad only if this much larger

# --- White balance (runs on the rectified card, in linear light) ----------
WB_METHOD = "white-patch"  # "white-patch" | "gray-world" | "none"
WB_PERCENTILE = 95         # white-patch: this percentile counts as "white"
WB_CLIP_LEVEL = 250        # pixels with a channel above this are burnt out: ignored
WB_DARK_LEVEL = 10         # ... and pixels darker than this are mostly noise
WB_MAX_GAIN = 2.5          # never multiply one channel by more than this

# --- Shading correction (divides out sun / shadow before CLAHE) ------------
FLATTEN_SHADING = True     # False = white balance + CLAHE only
SHADING_KERNEL_FRAC = 0.05 # background window / short side; must exceed stroke width
SHADING_MAX_CHROMA = 0.55  # background this different in colour is ink, not shade
SHADING_MIN_LIGHT = 0.04   # never brighten by more than 1 / this

# --- Local contrast (CLAHE on the L channel of LAB) -----------------------
CLAHE_CLIP_LIMIT = 1.5     # higher = more local contrast and noise; 0 = off
CLAHE_TILES = 2            # tiles along the card's short side
# Used instead when shading correction is off: CLAHE then has to fight the
# shadow on its own and needs stronger, finer settings.
CLAHE_ONLY_CLIP_LIMIT = 4.0
CLAHE_ONLY_TILES = 14

# --- OCR (optional) -------------------------------------------------------
OCR_LANG = "eng"           # tesseract language(s), e.g. "ara+eng"
OCR_PSM = 4                # layout: 4 = lines of varying size, 6 = one block, 11 = sparse
OCR_LONG_SIDE = 1100       # cards are resized to this; very large print also confuses OCR
TESSERACT_CMD = ""         # full path to tesseract(.exe) if it is not on PATH
