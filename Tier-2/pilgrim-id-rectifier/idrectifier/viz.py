"""Comparison figures used by the scripts."""

from __future__ import annotations

from collections import Counter
from typing import Optional

import cv2
import numpy as np

from .metrics import char_accuracy, normalise, word_accuracy
from .ocr import OcrResult
from .pipeline import RectifyResult

FONT = cv2.FONT_HERSHEY_SIMPLEX
GREEN, RED, GREY = (120, 215, 120), (110, 110, 250), (200, 200, 200)


def _put(img, text, org, scale, colour, thickness=1):
    cv2.putText(img, text, org, FONT, scale, colour, thickness, cv2.LINE_AA)


def tile(img: np.ndarray, w: int, h: int, text: str, bg: int = 40) -> np.ndarray:
    """Fit ``img`` inside a w x h cell with a caption bar on top."""
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    s = min((w - 16) / img.shape[1], (h - 16) / img.shape[0])
    img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    cell = np.full((h + 36, w, 3), bg, np.uint8)
    y, x = 36 + (h - img.shape[0]) // 2, (w - img.shape[1]) // 2
    cell[y:y + img.shape[0], x:x + img.shape[1]] = img
    cell[:36] = 0
    _put(cell, text, (12, 25), 0.62, (255, 255, 255))
    return cell


def text_tile(result: Optional[OcrResult], truth: Optional[str], w: int, h: int, title: str) -> np.ndarray:
    """Panel with the text OCR returned: green = correct word, red = wrong."""
    cell = np.full((h + 36, w, 3), 28, np.uint8)
    cell[:36] = 0
    _put(cell, title, (12, 25), 0.62, (255, 255, 255))
    if result is None or not result.available:
        _put(cell, "Tesseract not installed", (14, 70), 0.6, GREY)
        return cell

    if truth:
        head = f"chars {char_accuracy(truth, result.text):.0%}   words {word_accuracy(truth, result.text):.0%}"
    else:
        head = f"{result.words} words, confidence {result.confidence:.0f}"
    _put(cell, head, (14, 66), 0.62, (90, 215, 255))

    left = Counter(normalise(truth).split()) if truth else None
    y, step = 104, 29
    lines = [ln for ln in result.text.splitlines() if ln.strip()]
    if not lines:
        _put(cell, "(no text found)", (14, y), 0.55, GREY)
    for i, line in enumerate(lines):
        if y > h + 22:
            break
        if y + step > h + 22 and i < len(lines) - 1:
            _put(cell, f"... {len(lines) - i} more lines", (14, y), 0.5, GREY)
            break
        x = 14
        for word in line.split():
            shown = word.encode("ascii", "replace").decode()  # OpenCV fonts are ASCII only
            width = cv2.getTextSize(shown + " ", FONT, 0.55, 1)[0][0]
            if x + width > w - 8:
                _put(cell, "...", (min(x, w - 34), y), 0.55, GREY)
                break
            colour = GREY
            if left is not None:
                parts = normalise(word).split()
                good = bool(parts) and all(left[p] > 0 for p in parts)
                if good:
                    left.subtract(parts)
                colour = GREEN if good else RED
            _put(cell, shown, (x, y), 0.55, colour)
            x += width + 5
        y += step
    return cell


def comparison_row(res: RectifyResult, name: str, truth: Optional[str] = None, height: int = 330) -> np.ndarray:
    """photo -> rectified -> enhanced -> OCR before -> OCR after."""
    w = 440
    return np.hstack([
        tile(res.debug["outline"], w, height, f"{name}"[:38]),
        tile(res.rectified, w, height, "Rectified"),
        tile(res.enhanced, w, height, "White balance + shading + CLAHE"),
        text_tile(res.ocr_before, truth, w, height, "OCR before (rectified)"),
        text_tile(res.ocr_after, truth, w, height, "OCR after (enhanced)"),
    ])
