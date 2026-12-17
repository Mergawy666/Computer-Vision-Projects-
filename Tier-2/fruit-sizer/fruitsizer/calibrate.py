"""Planar calibration from a known reference object in the photo.

The card finder is the one from my coin-counter project: an ID-1 card (bank card
/ ID, 85.60 x 53.98 mm) or an A4 sheet (297 x 210 mm) is located by flattened
segmentation and a rectangle fit. What is new here:

* every side is fitted as a free line, so the card may appear as a trapezoid;
* the four corners give a homography (image pixels -> millimetres on the table)
  instead of a single px/mm number, so a tilted camera is handled;
* with the focal length, the same corners give the camera position, which
  ``measure.py`` needs to correct for the height of the produce.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np

from .config import Config

REFERENCES = {            # (long side mm, short side mm)
    "card": (85.60, 53.98),
    "a4": (297.0, 210.0),
}


@dataclass
class Calibration:
    px_per_mm: float
    source: str                        # "card" | "a4" | "manual"
    polygon: Optional[np.ndarray] = None   # 4 corners of the reference in image pixels
    consistency: float = 1.0           # long-side / short-side scale agreement (1.0 = no tilt visible)
    H: np.ndarray = field(default_factory=lambda: np.eye(3))     # image pixels -> table millimetres
    camera_xy_mm: Optional[np.ndarray] = None      # point on the table right below the camera
    camera_height_mm: Optional[float] = None
    tilt_deg: Optional[float] = None
    focal_source: str = "none"         # "exif" | "given" | "camera height" | "assumed" | "none"

    def to_mm(self, pts: np.ndarray) -> np.ndarray:
        return cv2.perspectiveTransform(np.asarray(pts, np.float64).reshape(-1, 1, 2), self.H).reshape(-1, 2)

    def to_px(self, pts: np.ndarray) -> np.ndarray:
        return cv2.perspectiveTransform(np.asarray(pts, np.float64).reshape(-1, 1, 2), np.linalg.inv(self.H)).reshape(-1, 2)


def _order(pts: np.ndarray) -> np.ndarray:
    """Corners in clockwise order (as seen in the image), starting at the top left.

    Sorting by angle also works for a card lying at 45 degrees, where the usual
    "smallest x+y, smallest y-x ..." rule picks the same corner twice.
    """
    c = pts.mean(axis=0)
    pts = pts[np.argsort(np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0]))]
    return np.roll(pts, -int(np.argmin(pts.sum(axis=1))), axis=0).astype(np.float32)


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


def refine_quad(gray: np.ndarray, quad: np.ndarray, reach: float = 8.0, passes: int = 2,
                inner: float = 0.0, share: float = 0.4) -> np.ndarray:
    """Move every side of the outline onto the true edge (sub-pixel).

    Brightness is sampled along the normal at many points of each side, the
    strongest edge is located in each sample (or a slightly weaker one up to
    ``inner`` pixels further inside: next to a thin shadow the strongest edge can
    be shadow -> paper instead of card -> shadow), and a straight line is fitted
    through those points (outliers rejected). Corners are the intersections of
    neighbouring lines, so the rounded corners of a card do not matter.
    """
    smooth = cv2.GaussianBlur(gray, (0, 0), 1.0).astype(np.float32)
    start = quad.astype(np.float64)
    quad = start
    for _ in range(passes):
        centre = quad.mean(axis=0)
        lines = []
        for i in range(4):
            p0, p1 = quad[i], quad[(i + 1) % 4]
            d = (p1 - p0) / max(np.linalg.norm(p1 - p0), 1e-6)
            n = np.array([d[1], -d[0]])
            if np.dot(n, (p0 + p1) / 2 - centre) < 0:
                n = -n                                             # outward normal
            ts = np.linspace(0.12, 0.88, 60)
            offs = np.arange(-reach, reach + 0.01, 0.5)
            pts = p0[None, :] + ts[:, None] * (p1 - p0)[None, :]
            xs = pts[:, 0:1] + offs[None, :] * n[0]
            ys = pts[:, 1:2] + offs[None, :] * n[1]
            prof = cv2.remap(smooth, xs.astype(np.float32), ys.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            g = np.abs(np.gradient(prof, axis=1))
            k = np.clip(g.argmax(axis=1), 1, len(offs) - 2)
            row = np.arange(len(k))
            if inner > 0:
                peak = np.zeros_like(g, bool)
                peak[:, 1:-1] = (g[:, 1:-1] >= g[:, :-2]) & (g[:, 1:-1] >= g[:, 2:]) & (g[:, 1:-1] >= share * g[row, k][:, None])
                peak &= (offs[None, :] >= offs[k][:, None] - inner) & (offs[None, :] <= offs[k][:, None])
                k = np.where(peak.any(axis=1), peak.argmax(axis=1), k)
            a, b, c = g[row, k - 1], g[row, k], g[row, k + 1]
            pos = offs[k] + 0.5 * 0.5 * (a - c) / np.where(np.abs(a - 2 * b + c) < 1e-6, -1e-6, a - 2 * b + c)   # parabola peak
            keep = np.abs(pos - np.median(pos)) < reach
            for _fit in range(4):
                if keep.sum() < 10:
                    return start.astype(np.float32)
                slope, icpt = np.polyfit(ts[keep], pos[keep], 1)
                res = np.abs(pos - (slope * ts + icpt))
                keep = res < max(0.4, 2.5 * np.median(res))
            q0, q1 = p0 + n * icpt, p1 + n * (icpt + slope)
            lines.append((q0, (q1 - q0) / np.linalg.norm(q1 - q0)))
        corners = []
        for i in range(4):
            (a, da), (b, db) = lines[i - 1], lines[i]
            M = np.array([[da[0], -db[0]], [da[1], -db[1]]])
            if abs(np.linalg.det(M)) < 1e-6:
                return start.astype(np.float32)
            t = np.linalg.solve(M, b - a)
            corners.append(a + da * t[0])
        quad = np.array(corners)
    if np.abs(quad - start).max() > 0.12 * np.linalg.norm(start[0] - start[2]):
        return start.astype(np.float32)                            # ran away: keep the rectangle fit
    return quad.astype(np.float32)


def _best_rectangle(gray: np.ndarray, kind: str, cfg: Config, ratio_tol: float, min_fill: float):
    """The cleanest rectangle with the proportions of the reference, or None."""
    expect = REFERENCES[kind][0] / REFERENCES[kind][1]
    h, w = gray.shape
    img_area = float(h * w)
    min_area = (cfg.card_min_area if kind == "card" else cfg.a4_min_area) * img_area
    max_area = (cfg.card_max_area if kind == "card" else 0.97) * img_area

    best, best_score = None, 0.0
    for c in _candidates(gray):
        area = cv2.contourArea(c)
        if not (min_area <= area <= max_area):
            continue
        hull = cv2.convexHull(c)
        (cx, cy), (rw, rh), ang = cv2.minAreaRect(hull)     # tolerant of rounded corners / small bumps
        long_px, short_px = max(rw, rh), min(rw, rh)
        if short_px < 1:
            continue
        quad = _order(cv2.boxPoints(((cx, cy), (rw, rh), ang)).astype(np.float32))
        ratio_err = abs(long_px / short_px - expect) / expect
        fill = cv2.contourArea(hull) / (long_px * short_px)     # how rectangular is it?
        if ratio_err > ratio_tol or fill < min_fill:
            continue
        if (quad[:, 0] < 3).any() or (quad[:, 1] < 3).any() or (quad[:, 0] > w - 4).any() or (quad[:, 1] > h - 4).any():
            continue                                    # the reference must be fully inside the photo
        # favour the cleanest rectangle with the right proportions; size only breaks ties
        score = fill ** 8 * max(1 - 4 * ratio_err, 0.05) * (area / img_area) ** 0.1
        if score > best_score:
            best_score, best = score, quad
        if fill > 0.985 and ratio_err < 0.02:          # a textbook rectangle: no need to look further
            break
    return best


def find_reference(image: np.ndarray, kind: str = "card", cfg: Optional[Config] = None) -> Optional[Calibration]:
    """Locate the reference rectangle and return the calibration it implies (or None)."""
    cfg = cfg or Config()
    long_mm, short_mm = REFERENCES[kind]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    quad = _best_rectangle(gray, kind, cfg, ratio_tol=0.10, min_fill=0.92)
    if quad is None:                                    # second look: a tilted camera squeezes the card
        quad = _best_rectangle(gray, kind, cfg, cfg.tilted_ratio_tol, min_fill=0.88)
    if quad is None:
        return None
    rough = max(np.linalg.norm(quad[1] - quad[0]), np.linalg.norm(quad[2] - quad[1])) / long_mm
    inner = cfg.card_shadow_mm * rough if kind == "card" else 0.0
    quad = refine_quad(gray, quad, reach=max(8.0, inner), inner=inner, share=cfg.card_edge_share)
    sd = [np.linalg.norm(quad[(k + 1) % 4] - quad[k]) for k in range(4)]
    a_len, b_len = (sd[0] + sd[2]) / 2, (sd[1] + sd[3]) / 2
    s_long, s_short = max(a_len, b_len) / long_mm, min(a_len, b_len) / short_mm
    ppm = float((s_long + s_short) / 2)
    if b_len > a_len:                                   # start with a long side
        quad = np.roll(quad, -1, axis=0)
    calib = Calibration(px_per_mm=ppm, source=kind, polygon=quad,
                        consistency=float(min(s_long, s_short) / max(s_long, s_short)))
    if cfg.use_homography:
        calib.H = cv2.getPerspectiveTransform(quad.astype(np.float32), _object_corners(kind).astype(np.float32))
    else:
        calib.H = np.diag([1 / ppm, 1 / ppm, 1.0])
    return calib


def manual_calibration(px_per_mm: float) -> Calibration:
    return Calibration(px_per_mm, "manual", H=np.diag([1 / px_per_mm, 1 / px_per_mm, 1.0]))


def _object_corners(kind: str) -> np.ndarray:
    long_mm, short_mm = REFERENCES[kind]
    return np.array([[0, 0], [long_mm, 0], [long_mm, short_mm], [0, short_mm]], np.float64)


def locate_camera(calib: Calibration, f_px: float, shape, source: str) -> None:
    """Fill in where the camera was, from the reference corners and the focal length (pinhole model)."""
    h, w = shape[:2]
    cx, cy = (w - 1) / 2, (h - 1) / 2
    calib.focal_source = source
    # fallback, also used without a homography: camera looking straight down at the photo centre
    calib.camera_xy_mm = calib.to_mm([[cx, cy]])[0]
    calib.camera_height_mm = f_px / calib.px_per_mm
    calib.tilt_deg = None
    if calib.polygon is None or np.allclose(calib.H[2, :2], 0):
        return
    K = np.array([[f_px, 0, cx], [0, f_px, cy], [0, 0, 1.0]])
    obj = np.c_[_object_corners(calib.source), np.zeros(4)]
    n, rvecs, tvecs, _ = cv2.solvePnPGeneric(obj, calib.polygon.astype(np.float64), K, None, flags=cv2.SOLVEPNP_IPPE)
    if not n:
        return
    R = cv2.Rodrigues(rvecs[0])[0]                      # solutions are sorted by reprojection error
    c = (-R.T @ tvecs[0]).ravel()                       # camera centre; the z axis points into the table
    if c[2] >= 0:
        return
    calib.camera_xy_mm, calib.camera_height_mm = c[:2], float(-c[2])
    calib.tilt_deg = float(np.degrees(np.arccos(np.clip(R[2, 2], -1, 1))))
