"""Scale calibration from a known reference object in the photo.

The pixel-to-millimetre scale is the only thing that turns circle radii into
denominations, so it is measured from an object whose real size is known:
an ID-1 card (bank card / ID, 85.60 x 53.98 mm) or an A4 sheet (297 x 210 mm).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

REFERENCES = {            # (long side mm, short side mm)
    "card": (85.60, 53.98),
    "a4": (297.0, 210.0),
}


@dataclass
class Calibration:
    px_per_mm: float
    source: str                        # "card" | "a4" | "manual"
    polygon: Optional[np.ndarray] = None   # 4 corners of the reference in image pixels
    consistency: float = 1.0           # long-side / short-side scale agreement (1.0 = perfect)


def _order(pts: np.ndarray) -> np.ndarray:
    s, d = pts.sum(axis=1), np.diff(pts, axis=1).ravel()
    return np.array([pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]], np.float32)


def _adaptive_threshold(resid: np.ndarray) -> float:
    """Contrast needed to call a pixel 'not background': 4x the robust noise of the residual.

    A dark desk with a dim card needs a low threshold; a streaky wood table needs a high one.
    """
    med = np.median(resid)
    noise = 1.4826 * float(np.median(np.abs(resid - med)))
    return float(np.clip(4.0 * noise, 8.0, 30.0))


def _background_masks(gray: np.ndarray):
    """Lazily yield binary masks of 'things that differ from the plain background'."""
    h, w = gray.shape
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    yield cv2.Canny(blur, 30, 90)

    # illumination-flattened masks, computed on a 1/4-scale copy (cheap) and scaled back up
    sm = cv2.resize(blur, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    k = max(5, max(sm.shape) // 4) | 1
    kbg = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    bg_hi = cv2.resize(cv2.morphologyEx(sm, cv2.MORPH_CLOSE, kbg), (w, h), interpolation=cv2.INTER_LINEAR)
    r_dark = bg_hi.astype(np.int16) - blur                                       # card on a light table
    yield (r_dark > _adaptive_threshold(r_dark)).astype(np.uint8) * 255
    bg_lo = cv2.resize(cv2.morphologyEx(sm, cv2.MORPH_OPEN, kbg), (w, h), interpolation=cv2.INTER_LINEAR)
    r_bright = blur.astype(np.int16) - bg_lo                                     # sheet on a dark table
    yield (r_bright > _adaptive_threshold(r_bright)).astype(np.uint8) * 255

    r_med = np.abs(blur.astype(np.float32) - float(np.median(blur)))
    diff = r_med > max(22.0, _adaptive_threshold(r_med))
    yield diff.astype(np.uint8) * 255
    yield (~diff).astype(np.uint8) * 255


def _candidates(gray: np.ndarray):
    """Contours from several segmentations / closing sizes (printed details can split a card)."""
    h, w = gray.shape
    sizes = (3,) + tuple(max(5, int(f * min(h, w))) for f in (0.02, 0.04, 0.06, 0.08))
    for m in _background_masks(gray):
        for k in sizes:
            # pad with background first: closing next to the image border otherwise grows spurs along it
            padded = cv2.copyMakeBorder(m, k, k, k, k, cv2.BORDER_CONSTANT, value=0)
            closed = cv2.morphologyEx(padded, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))[k:-k, k:-k]
            cnts, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for c in cnts:
                yield c


def refine_quad(gray: np.ndarray, quad: np.ndarray, reach: float = 8.0) -> np.ndarray:
    """Move every side of the rectangle onto the true edge (sub-pixel).

    Binary masks put the outline a pixel or two off, which is a ~0.5 % scale
    error - enough to misjudge a 21 mm coin. For each side we sample brightness
    along its normal, take the strongest edge position at many points, and shift
    the side by the median of those positions; corners are then re-intersected.
    """
    smooth = cv2.GaussianBlur(gray, (0, 0), 1.0).astype(np.float32)
    centre = quad.mean(axis=0)
    lines = []
    for i in range(4):
        p0, p1 = quad[i], quad[(i + 1) % 4]
        d = (p1 - p0) / max(np.linalg.norm(p1 - p0), 1e-6)
        n = np.array([d[1], -d[0]])
        if np.dot(n, (p0 + p1) / 2 - centre) < 0:
            n = -n                                             # outward normal
        ts = np.linspace(0.15, 0.85, 36)
        offs = np.arange(-reach, reach + 0.01, 0.5)
        pts = p0[None, :] + ts[:, None] * (p1 - p0)[None, :]
        xs = pts[:, 0:1] + offs[None, :] * n[0]
        ys = pts[:, 1:2] + offs[None, :] * n[1]
        prof = cv2.remap(smooth, xs.astype(np.float32), ys.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        g = np.abs(np.gradient(prof, axis=1))
        pos = offs[g.argmax(axis=1)]
        shift = float(np.median(pos))
        lines.append((p0 + n * shift, d))
    corners = []
    for i in range(4):
        (a, da), (b, db) = lines[i - 1], lines[i]
        M = np.array([[da[0], -db[0]], [da[1], -db[1]]])
        if abs(np.linalg.det(M)) < 1e-6:
            return quad
        t = np.linalg.solve(M, b - a)
        corners.append(a + da * t[0])
    return np.array(corners, np.float32)


def find_reference(image: np.ndarray, kind: str) -> Optional[Calibration]:
    """Locate the reference rectangle and return the scale it implies (or None)."""
    long_mm, short_mm = REFERENCES[kind]
    expect = long_mm / short_mm
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    h, w = gray.shape
    img_area = float(h * w)
    min_area = (0.012 if kind == "card" else 0.20) * img_area
    max_area = (0.30 if kind == "card" else 0.97) * img_area

    best, best_score = None, 0.0
    for c in _candidates(gray):
        area = cv2.contourArea(c)
        if not (min_area <= area <= max_area):
            continue
        hull = cv2.convexHull(c)
        (cx, cy), (rw, rh), _ = cv2.minAreaRect(hull)       # tolerant of rounded corners / small bumps
        long_px, short_px = max(rw, rh), min(rw, rh)
        if short_px < 1:
            continue
        quad = _order(cv2.boxPoints(((cx, cy), (rw, rh), _)).astype(np.float32))
        ratio_err = abs(long_px / short_px - expect) / expect
        fill = cv2.contourArea(hull) / (long_px * short_px)     # how rectangular is it?
        if ratio_err > 0.10 or fill < 0.92:
            continue
        if (quad[:, 0] < 3).any() or (quad[:, 1] < 3).any() or (quad[:, 0] > w - 4).any() or (quad[:, 1] > h - 4).any():
            continue                                    # the reference must be fully inside the photo
        # favour the cleanest rectangle with the right proportions; size only breaks ties
        score = fill ** 8 * max(1 - 4 * ratio_err, 0.05) * (area / img_area) ** 0.1
        if score > best_score:
            best_score, best = score, (quad, long_px, short_px)
        if fill > 0.985 and ratio_err < 0.02:          # a textbook rectangle: no need to look further
            break
    if best is None:
        return None
    quad, long_px, short_px = best
    quad = refine_quad(gray, quad)
    sd = [np.linalg.norm(quad[(k + 1) % 4] - quad[k]) for k in range(4)]
    a_len, b_len = (sd[0] + sd[2]) / 2, (sd[1] + sd[3]) / 2
    long_px, short_px = max(a_len, b_len), min(a_len, b_len)
    s_long, s_short = long_px / long_mm, short_px / short_mm
    return Calibration(px_per_mm=float((s_long + s_short) / 2), source=kind, polygon=quad,
                       consistency=float(min(s_long, s_short) / max(s_long, s_short)))
