"""Focal length from the photo's EXIF data.

With the focal length, the card gives more than a scale: it gives the position
of the camera above the table, which is needed to correct for produce height.
"""

from __future__ import annotations

from typing import Optional

from PIL import Image

EXIF_IFD = 0x8769
FOCAL_35MM_TAG = 0xA405                   # FocalLengthIn35mmFilm
FILM_DIAGONAL_MM = 43.267                 # 36 x 24 mm film


def focal_35mm_from_exif(path) -> Optional[float]:
    """35 mm equivalent focal length, or None (messaging apps usually strip EXIF)."""
    try:
        with Image.open(path) as im:
            f = im.getexif().get_ifd(EXIF_IFD).get(FOCAL_35MM_TAG)
        return float(f) if f else None
    except Exception:                     # damaged EXIF must never stop a measurement
        return None


def focal_px(focal_35mm: float, width: int, height: int) -> float:
    """Focal length in pixels of the uncropped photo (equivalence by image diagonal)."""
    return focal_35mm * (width ** 2 + height ** 2) ** 0.5 / FILM_DIAGONAL_MM
