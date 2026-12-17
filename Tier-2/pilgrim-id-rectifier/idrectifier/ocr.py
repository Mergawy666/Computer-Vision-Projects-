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
    certainty: float = 0.0    # sum of confidence x characters; picks between readings
    sure: float = 0.0         # the same over long, confident words; picks the direction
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


def _prepare(image: np.ndarray, long_side: int):
    """Two grayscale versions of the image at the size Tesseract reads best.

    * luma: the normal grayscale
    * max : the brightest channel, where coloured paper (the green edge of an
      airline tag) turns almost white while black print stays black

    Deliberately no thresholding or clean-up, so a before / after comparison
    measures the enhancement stage alone.
    """
    versions = [image] if image.ndim == 2 else [cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), image.max(axis=2)]
    scale = long_side / max(image.shape[:2])
    interpolation = cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA
    return [cv2.resize(v, None, fx=scale, fy=scale, interpolation=interpolation) for v in versions]


def read_text(image: np.ndarray, lang: Optional[str] = None, psm: Optional[int] = None,
              long_side: Optional[int] = None) -> OcrResult:
    """Read the text in ``image``. Returns an empty, unavailable result without Tesseract.

    Both versions from ``_prepare`` are read, and the one Tesseract is surer of
    (confidence x characters) is kept. The true text is never involved.
    """
    if not tesseract_available():
        return OcrResult(available=False)
    results = [_read_once(v, lang or config.OCR_LANG, psm or config.OCR_PSM)
               for v in _prepare(image, long_side or config.OCR_LONG_SIDE)]
    return max(results, key=lambda r: r.certainty)


def _read_once(gray: np.ndarray, lang: str, psm: int) -> OcrResult:
    pt = _pytesseract()
    data = pt.image_to_data(gray, lang=lang, config=f"--psm {psm}", output_type=pt.Output.DICT)
    lines, confidences, certainty, sure = {}, [], 0.0, 0.0
    for i, word in enumerate(data["text"]):
        if not word.strip():
            continue
        key = (data["block_num"][i], data["par_num"][i], data["line_num"][i])
        lines.setdefault(key, []).append(word)
        confidences.append(float(data["conf"][i]))
        letters = sum(ch.isalnum() for ch in word)
        certainty += confidences[-1] * letters
        if confidences[-1] >= 80 and letters >= 3:
            sure += confidences[-1] * letters
    text = "\n".join(" ".join(words) for words in lines.values())
    return OcrResult(text, float(np.mean(confidences)) if confidences else 0.0, len(confidences), certainty, sure)


def best_rotation(image: np.ndarray, lang: Optional[str] = None) -> int:
    """Clockwise turn (0, 90, 180, 270) that makes the text most readable.

    Upside-down print also yields plenty of 'letters', but hardly any long
    word with high confidence, so those decide.
    """
    def quality(angle):
        r = read_text(rotate(image, angle), lang)
        return r.sure, r.certainty

    return max((0, 90, 180, 270), key=quality) if tesseract_available() else 0


def rotate(image: np.ndarray, angle: int) -> np.ndarray:
    codes = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}
    return cv2.rotate(image, codes[angle]) if angle else image
