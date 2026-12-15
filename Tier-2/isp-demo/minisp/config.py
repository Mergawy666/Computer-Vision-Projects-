"""Every tunable number and path used by the project, in one place."""

from pathlib import Path

# --- Paths -------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent.parent
SAMPLES_DIR = ROOT_DIR / "data" / "samples"
REAL_DIR = ROOT_DIR / "data" / "real"
RESULTS_DIR = ROOT_DIR / "results"
REAL_MOSAIC = REAL_DIR / "iss030e122639_bayer12.png"
REAL_JPEG = REAL_DIR / "iss030e122639_camera.jpg"

# --- Sensor model ------------------------------------------------------------
# Every input, including 14-bit camera RAW, is rescaled to this 12-bit range so
# that one Black Level slider works for all of them. DN = "digital number".
WHITE_LEVEL = 4095
DEFAULT_BLACK_LEVEL = 256  # pedestal added when simulating a sensor
BAYER_PATTERNS = ("RGGB", "BGGR", "GRBG", "GBRG")
DEFAULT_PATTERN = "RGGB"

# How strongly the simulated sensor responds to a white object, per channel.
# Green is the most sensitive channel, as on most real cameras.
SIM_SENSOR_RESPONSE = (0.50, 1.00, 0.65)
SIM_READ_NOISE_DN = 2.0  # constant noise floor
SIM_SHOT_NOISE = 0.35  # noise variance added per DN of signal
SIM_SEED = 381

# --- ISP defaults ------------------------------------------------------------
DEFAULT_GAMMA = 2.2
DEMOSAIC_METHODS = ("bilinear", "edge-aware")
DEFAULT_DEMOSAIC = "bilinear"
GRAY_WORLD_CLIP = 0.98  # pixels brighter than this are ignored by Gray-World

# --- Slider ranges: (minimum, maximum, step) ---------------------------------
BLACK_LEVEL_RANGE = (0, 1024, 1)
GAIN_RANGE = (0.10, 4.00, 0.01)
GAMMA_RANGE = (1.00, 4.00, 0.05)

# --- Input limits ------------------------------------------------------------
MAX_SIDE = 1280  # larger inputs are reduced so that sliders stay responsive
MIN_SIDE = 16
RAW_EXTENSIONS = (
    ".nef",
    ".cr2",
    ".cr3",
    ".arw",
    ".dng",
    ".raf",
    ".rw2",
    ".orf",
    ".pef",
    ".srw",
)
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp")
