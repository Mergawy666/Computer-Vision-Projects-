"""End-to-end pipeline: detect -> rectify -> white balance -> shading -> CLAHE (-> OCR)."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional, Union

import cv2
import numpy as np

from . import config
from .contrast import clahe_lab, flatten_shading
from .detect import find_corners, select_corners_manually
from .geometry import inset_quad, polygon_area
from .ocr import OcrResult, best_rotation, read_text, rotate
from .strip import find_strip, flatten_strip
from .warp import four_point_transform
from .whitebalance import white_balance

log = logging.getLogger("idrectifier")

METHODS = ("auto", "contour", "hough", "strip", "manual")


@dataclass
class RectifyResult:
    corners: np.ndarray               # (4, 2) TL, TR, BR, BL in original coords
    method: str                       # which detector produced the corners
    rectified: np.ndarray             # flat card, colours untouched ("before")
    balanced: np.ndarray              # + white balance
    enhanced: np.ndarray              # + shading correction + CLAHE ("after")
    edges: Optional[np.ndarray] = None
    found: bool = True                # False if we fell back to the full frame
    rotation: int = 0                 # clockwise turn applied after rectifying
    ocr_before: Optional[OcrResult] = None  # text read from ``rectified``
    ocr_after: Optional[OcrResult] = None   # text read from ``enhanced``
    debug: Dict[str, np.ndarray] = field(default_factory=dict)


def draw_outline(image: np.ndarray, corners: np.ndarray) -> np.ndarray:
    out = image.copy()
    t = max(2, image.shape[1] // 300)
    cv2.polylines(out, [np.round(corners).astype(int)], True, (0, 255, 0), t, cv2.LINE_AA)
    for p in np.round(corners).astype(int):
        cv2.circle(out, tuple(int(v) for v in p), t * 3, (0, 0, 255), -1, cv2.LINE_AA)
    return out


def enhance(card: np.ndarray, wb: Optional[str] = None, flatten: Optional[bool] = None) -> np.ndarray:
    """The ISP-style stage on an already rectified card.

    With ``flatten=False`` this is white balance + CLAHE and nothing else.
    """
    flatten = config.FLATTEN_SHADING if flatten is None else flatten
    out = white_balance(card, wb)
    if flatten:
        return clahe_lab(flatten_shading(out))
    return clahe_lab(out, config.CLAHE_ONLY_CLIP_LIMIT, config.CLAHE_ONLY_TILES)


def rectify_image(image: np.ndarray, method: str = "auto", aspect: Optional[float] = None,
                  wb: Optional[str] = None, flatten: Optional[bool] = None,
                  rotation: Union[int, str] = 0, ocr: bool = False,
                  lang: Optional[str] = None) -> RectifyResult:
    """Process a single BGR photo.

    rotation : 0, 90, 180, 270 (clockwise), or "auto" to let OCR pick the
               reading direction. The same turn is applied to every output.
    ocr      : also read the text before and after enhancement.
    """
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}")
    if rotation not in (0, 90, 180, 270, "auto"):
        raise ValueError('rotation must be 0, 90, 180, 270 or "auto"')

    strip = None
    if method == "manual":
        corners, edges, used = select_corners_manually(image), None, "manual"
    else:
        quad_method = "auto" if method == "strip" else method
        corners, edges, used = find_corners(image, quad_method)
        if method in ("auto", "strip"):
            strip = find_strip(image)
        # A quad clearly smaller than the paper is only a printed box on a tag
        # whose own outline is incomplete.
        if strip is not None and method == "auto" and corners is not None \
                and polygon_area(strip.corners) < config.STRIP_MIN_GAIN * polygon_area(corners):
            strip = None
        if strip is not None:
            corners, used = strip.corners, "strip"
        elif method == "strip":
            corners = None

    found = corners is not None
    if not found:
        log.warning("No card outline found - using the full frame.")
        h, w = image.shape[:2]
        corners = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype="float32")
        used = "fullframe"

    if strip is not None:
        rectified = flatten_strip(image, strip, aspect)
    elif found:
        # Corners stay as detected; only the crop is trimmed, so no ground
        # shows along the edges of the flat card.
        rectified = four_point_transform(image, inset_quad(corners, config.CROP_INSET), aspect)
    else:
        rectified = image.copy()
    enhanced = enhance(rectified, wb, flatten)
    turn = best_rotation(enhanced, lang) if rotation == "auto" else int(rotation)
    rectified, enhanced = rotate(rectified, turn), rotate(enhanced, turn)

    res = RectifyResult(corners, used, rectified, white_balance(rectified, wb), enhanced, edges, found, turn)
    if ocr:
        res.ocr_before, res.ocr_after = read_text(rectified, lang), read_text(enhanced, lang)
    res.debug = {"outline": draw_outline(image, corners), "1_rectified": res.rectified,
                 "2_white_balance": res.balanced, "3_enhanced": res.enhanced}
    if edges is not None:
        res.debug["edges"] = edges
    return res


def read_image(path: Union[str, Path]) -> np.ndarray:
    """Like cv2.imread, but also works with non-English folder names on Windows."""
    path = Path(path)
    image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR) if path.stat().st_size else None
    if image is None:
        raise ValueError(f"Could not read image: {path} (HEIC photos must be converted to JPG first)")
    return image


def write_image(path: Union[str, Path], image: np.ndarray, quality: int = 92) -> None:
    path = Path(path)
    params = [cv2.IMWRITE_JPEG_QUALITY, quality] if path.suffix.lower() in (".jpg", ".jpeg") else []
    ok, data = cv2.imencode(path.suffix or ".png", image, params)
    if not ok:
        raise ValueError(f"Could not encode {path}")
    data.tofile(path)


def rectify_file(path: Union[str, Path], **kwargs) -> RectifyResult:
    return rectify_image(read_image(path), **kwargs)
