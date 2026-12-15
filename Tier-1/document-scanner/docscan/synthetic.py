"""Synthetic test data: a fake 'document photo' with a KNOWN ground-truth outline.

Used by the unit tests and ``scripts/make_demo.py`` so the project can be
verified without any private photos. Replace with real photos for the README.
"""

from __future__ import annotations

import cv2
import numpy as np

DEFAULT_CORNERS = np.array([[330, 100], [840, 170], [930, 900], [250, 820]], dtype="float32")
ID_CORNERS = np.array([[180, 260], [900, 200], [960, 640], [230, 720]], dtype="float32")


def make_page(w: int = 620, h: int = 840, kind: str = "page") -> np.ndarray:
    page = np.full((h, w, 3), 245, np.uint8)
    if kind == "id":
        w, h = 856, 540
        page = np.full((h, w, 3), (235, 225, 205), np.uint8)
        cv2.rectangle(page, (30, 30), (w - 30, 110), (120, 70, 30), -1)
        cv2.putText(page, "IDENTITY CARD", (50, 85), cv2.FONT_HERSHEY_DUPLEX, 1.6, (255, 255, 255), 3)
        cv2.rectangle(page, (50, 160), (260, 420), (150, 150, 150), -1)
        for i, t in enumerate(["NAME: SAMPLE PERSON", "ID: 0000 0000 0000", "BORN: 01/01/2000"]):
            cv2.putText(page, t, (300, 220 + 70 * i), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (30, 30, 30), 2)
        return page
    cv2.putText(page, "Lecture Notes - Week 3", (50, 90), cv2.FONT_HERSHEY_DUPLEX, 1.3, (20, 20, 20), 2)
    rng = np.random.default_rng(3)
    for row in range(8):
        y = 170 + row * 38
        x = 50
        while x < w - 120:
            ww = int(rng.integers(40, 130))
            cv2.putText(page, "x" * int(ww / 14), (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (40, 40, 40), 1)
            x += ww + 14
    cv2.rectangle(page, (50, 520), (w - 50, 760), (90, 90, 90), 2)
    cv2.line(page, (50, 520), (w - 50, 760), (90, 90, 90), 2)
    cv2.line(page, (w - 50, 520), (50, 760), (90, 90, 90), 2)
    return page


def make_photo(corners=None, size=(1200, 1000), kind: str = "page",
               shadow: bool = True, seed: int = 0):
    """Return (photo, corners): the page warped onto a textured dark desk."""
    if corners is None:
        corners = ID_CORNERS if kind == "id" else DEFAULT_CORNERS
    rng = np.random.default_rng(seed)
    page = make_page(kind=kind)
    h, w = page.shape[:2]
    W, H = size
    bg = np.full((H, W, 3), (45, 70, 95), np.uint8)
    noise = rng.normal(0, 12, (H, W, 1)).astype(np.float32)
    bg = np.clip(bg.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    bg = cv2.GaussianBlur(bg, (0, 0), 1.2)

    src = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype="float32")
    M = cv2.getPerspectiveTransform(src, corners.astype("float32"))
    warped = cv2.warpPerspective(page, M, (W, H))
    mask = cv2.warpPerspective(np.full((h, w), 255, np.uint8), M, (W, H))

    if shadow:  # soft lighting gradient across the paper
        xs = np.linspace(1.0, 0.62, W, dtype=np.float32)[None, :, None]
        warped = np.clip(warped.astype(np.float32) * xs, 0, 255).astype(np.uint8)

    photo = np.where(mask[:, :, None] > 0, warped, bg)
    return photo, corners.astype("float32")
