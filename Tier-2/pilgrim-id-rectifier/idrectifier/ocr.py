"""Optional OCR through Tesseract. Everything else works without it."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from functools import lru_cache
from typing import Optional

import cv2
import numpy as np

from . import config

log = logging.getLogger("idrectifier")

INSTALL_HINT = ("OCR skipped: install the Tesseract program and run 'pip install -r requirements-ocr.txt'. "
                "If Tesseract is installed but not on PATH, set TESSERACT_CMD in idrectifier/config.py.")


@dataclass
class OcrResult:
    text: str = ""
    confidence: float = 0.0   # mean word confidence, 0..100
    words: int = 0            # words that Tesseract reported
    available: bool = True    # False if Tesseract could not be used at all


def _pytesseract():
    import pytesseract

    cmd = os.environ.get("TESSERACT_CMD") or config.TESSERACT_CMD
    if cmd:
        pytesseract.pytesseract.tesseract_cmd = cmd
    return pytesseract


@lru_cache(maxsize=1)
def tesseract_available() -> bool:
    """True if both the Python wrapper and the tesseract program are usable."""
    try:
        _pytesseract().get_tesseract_version()
        return True
    except (ImportError, OSError, SystemExit):  # TesseractNotFoundError is an OSError
        return False


def _prepare(image: np.ndarray) -> np.ndarray:
    """Grayscale, enlarged if small. Deliberately no thresholding or clean-up,

    so a before / after comparison measures the enhancement stage alone.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    scale = config.OCR_LONG_SIDE / max(gray.shape)
    if scale > 1:
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    return gray


def read_text(image: np.ndarray, lang: Optional[str] = None, psm: Optional[int] = None) -> OcrResult:
    """Read the text in ``image``. Returns an empty, unavailable result without Tesseract."""
    if not tesseract_available():
        return OcrResult(available=False)
    pt = _pytesseract()
    data = pt.image_to_data(_prepare(image), lang=lang or config.OCR_LANG,
                            config=f"--psm {psm or config.OCR_PSM}", output_type=pt.Output.DICT)
    lines, confidences = {}, []
    for i, word in enumerate(data["text"]):
        if not word.strip():
            continue
        key = (data["block_num"][i], data["par_num"][i], data["line_num"][i])
        lines.setdefault(key, []).append(word)
        confidences.append(float(data["conf"][i]))
    text = "\n".join(" ".join(words) for words in lines.values())
    return OcrResult(text, float(np.mean(confidences)) if confidences else 0.0, len(confidences))


def best_rotation(image: np.ndarray, lang: Optional[str] = None) -> int:
    """Clockwise turn (0, 90, 180, 270) that makes the text most readable."""
    def quality(angle):
        r = read_text(rotate(image, angle), lang)
        letters = sum(ch.isalnum() for ch in r.text)
        return r.confidence * letters

    return max((0, 90, 180, 270), key=quality) if tesseract_available() else 0


def rotate(image: np.ndarray, angle: int) -> np.ndarray:
    codes = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}
    return cv2.rotate(image, codes[angle]) if angle else image
