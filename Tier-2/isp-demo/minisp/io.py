"""Load camera RAW files, Bayer mosaics and ordinary images as RawFrame."""

import json
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps, PngImagePlugin, UnidentifiedImageError

from . import config
from .bayer import shrink_mosaic, simulate_sensor
from .metrics import match_size
from .pipeline import RawFrame

KINDS = ("auto", "standard image", "bayer mosaic")
_META_KEY = "minisp"


def read_rgb(path: str | Path) -> np.ndarray:
    """Read an ordinary image as 8-bit RGB, honouring EXIF rotation."""
    # Decoding from memory also works for non-ASCII paths on Windows.
    bgr = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"Could not read {Path(path).name} as an image.")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def simulate_frame(rgb8: np.ndarray, pattern: str = config.DEFAULT_PATTERN) -> RawFrame:
    """Build a simulated RAW frame from an ordinary image."""
    height, width = rgb8.shape[:2]
    if min(height, width) < config.MIN_SIDE:
        raise ValueError(f"Image is too small; each side needs {config.MIN_SIDE}+ pixels.")
    scale = min(1.0, config.MAX_SIDE / max(height, width))
    new_h, new_w = (max(2, int(s * scale) // 2 * 2) for s in (height, width))
    rgb8 = match_size(rgb8, (new_h, new_w))
    red, green, blue = config.SIM_SENSOR_RESPONSE
    return RawFrame(
        mosaic=simulate_sensor(rgb8, pattern),
        pattern=pattern,
        black_level=config.DEFAULT_BLACK_LEVEL,
        as_shot_gains=(green / red, 1.0, green / blue),
        reference=rgb8,
        reference_label="Uploaded original (before simulation)",
        note="Standard image: a 12-bit Bayer mosaic was simulated from it.",
    )


# --- Bayer mosaics stored as grayscale images --------------------------------


def save_mosaic(path: str | Path, frame: RawFrame) -> None:
    """Save a mosaic as 16-bit grayscale PNG with its settings in a text tag."""
    info = PngImagePlugin.PngInfo()
    meta = {
        "pattern": frame.pattern,
        "black_level": frame.black_level,
        "as_shot_gains": frame.as_shot_gains,
    }
    info.add_text(_META_KEY, json.dumps(meta))
    data = np.clip(np.rint(frame.mosaic), 0, config.WHITE_LEVEL).astype(np.uint16)
    Image.fromarray(data).save(path, pnginfo=info)


def _read_mosaic_meta(path: str | Path) -> dict:
    try:
        with Image.open(path) as image:
            return json.loads(image.info.get(_META_KEY, "{}"))
    except (UnidentifiedImageError, ValueError):
        return {}


def load_mosaic(path: str | Path, pattern: str = config.DEFAULT_PATTERN) -> RawFrame:
    """Load a one-channel 8-bit or 16-bit Bayer mosaic."""
    data = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_UNCHANGED)
    if data is None:
        raise ValueError(f"Could not read {Path(path).name} as an image.")
    if data.ndim != 2 or data.dtype not in (np.uint8, np.uint16):
        raise ValueError("A Bayer mosaic must be a one-channel 8-bit or 16-bit image.")
    if min(data.shape) < config.MIN_SIDE:
        raise ValueError(f"Mosaic is too small; each side needs {config.MIN_SIDE}+ pixels.")

    meta = _read_mosaic_meta(path)
    if meta:
        white, note = config.WHITE_LEVEL, "Bayer mosaic with embedded sensor settings."
    else:
        if data.dtype == np.uint8:
            white = 255
        else:  # a 16-bit container usually holds 10-, 12- or 14-bit samples
            peak = int(data.max())
            white = next(w for w in (1023, 4095, 16383, 65535) if peak <= w)
        note = (
            f"Bayer mosaic without settings: assumed {pattern} and white level {white}. "
            "Adjust the Black Level slider if shadows look hazy."
        )
    scaled = data.astype(np.float32) * (config.WHITE_LEVEL / white)
    gains = meta.get("as_shot_gains")
    return RawFrame(
        mosaic=shrink_mosaic(scaled, config.MAX_SIDE),
        pattern=meta.get("pattern", pattern),
        black_level=float(meta.get("black_level", 0)),
        as_shot_gains=tuple(gains) if gains else None,
        note=note,
    )


# --- Camera RAW files --------------------------------------------------------

# LibRaw's "flip" code -> number of counter-clockwise quarter turns.
_QUARTER_TURNS = {0: 0, 3: 2, 5: 1, 6: 3}


def _embedded_jpeg(raw, rawpy, turns: int, landscape: bool) -> np.ndarray | None:
    """Return the JPEG that the camera itself stored inside the RAW file."""
    try:
        thumb = raw.extract_thumb()
    except (rawpy.LibRawNoThumbnailError, rawpy.LibRawUnsupportedThumbnailError):
        return None
    if thumb.format != rawpy.ThumbFormat.JPEG:
        return None
    with Image.open(BytesIO(thumb.data)) as image:
        rgb = np.asarray(ImageOps.exif_transpose(image).convert("RGB"))
    # Some cameras leave the orientation tag out of the embedded JPEG.
    if turns % 2 and (rgb.shape[1] >= rgb.shape[0]) != landscape:
        rgb = np.rot90(rgb, turns)
    return np.ascontiguousarray(rgb)


def load_camera_raw(path: str | Path) -> RawFrame:
    """Load a Bayer RAW file (NEF, CR2, ARW, DNG, ...) through LibRaw."""
    import rawpy

    try:
        with rawpy.imread(str(path)) as raw:
            if raw.raw_pattern is None or raw.raw_pattern.shape != (2, 2):
                raise ValueError("Only Bayer sensors are supported (not X-Trans or Foveon).")
            turns = _QUARTER_TURNS.get(raw.sizes.flip, 0)
            # Rotate samples and filter layout together, so the pattern that we
            # read afterwards is still correct for the upright image.
            data = np.rot90(raw.raw_image_visible.astype(np.float32), turns)
            colors = np.rot90(raw.raw_colors_visible, turns)
            letters = raw.color_desc.decode()
            pattern = "".join(letters[i] for i in colors[:2, :2].ravel())
            black = np.array(raw.black_level_per_channel, np.float32)
            wb = raw.camera_whitebalance
            white = float(raw.white_level)
            reference = _embedded_jpeg(raw, rawpy, turns, data.shape[1] >= data.shape[0])
    except rawpy.LibRawError as error:
        raise ValueError(f"LibRaw could not decode {Path(path).name}: {error}") from error

    # Even out small offsets between the four channels so one slider is enough.
    common = float(black.mean())
    scale = config.WHITE_LEVEL / white
    data = np.clip((data - (black - common)[colors]) * scale, 0, config.WHITE_LEVEL)

    gains = (wb[0] / wb[1], 1.0, wb[2] / wb[1]) if min(wb[:3]) > 0 else None
    return RawFrame(
        mosaic=shrink_mosaic(data, config.MAX_SIDE),
        pattern=pattern,
        black_level=common * scale,
        as_shot_gains=gains,
        reference=reference,
        reference_label="Camera JPEG (embedded in the RAW file)",
        note=f"Camera RAW: {pattern}, black level {common:g}, white level {white:g}, "
        "rescaled to 12 bits.",
    )


def load_any(
    path: str | Path, kind: str = "auto", pattern: str = config.DEFAULT_PATTERN
) -> RawFrame:
    """Load any supported file.

    In "auto" mode, RAW extensions are decoded by LibRaw, 16-bit grayscale
    images are treated as Bayer mosaics, and everything else is simulated.
    """
    if kind not in KINDS:
        raise ValueError(f"Unknown kind {kind!r}; use {KINDS}")
    if Path(path).suffix.lower() in config.RAW_EXTENSIONS:
        return load_camera_raw(path)
    if kind == "auto":
        data = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_UNCHANGED)
        is_mosaic = data is not None and data.ndim == 2 and data.dtype == np.uint16
        kind = "bayer mosaic" if is_mosaic else "standard image"
    if kind == "bayer mosaic":
        return load_mosaic(path, pattern)
    return simulate_frame(read_rgb(path), pattern)


def load_real_example() -> RawFrame:
    """The bundled NASA photo: a reduced real mosaic and its camera JPEG."""
    frame = load_mosaic(config.REAL_MOSAIC)
    frame.reference = read_rgb(config.REAL_JPEG)
    frame.reference_label = "Camera JPEG (from the same exposure)"
    frame.note = "Real camera data: 12-bit Nikon RAW taken from the ISS (NASA), reduced in size."
    return frame
