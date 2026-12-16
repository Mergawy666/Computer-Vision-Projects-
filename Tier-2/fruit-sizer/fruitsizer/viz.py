"""Annotated output image, segmentation overlay and the step-by-step grids."""

from __future__ import annotations

from typing import List

import cv2
import numpy as np

from .config import Config
from .grade import hsv_classes
from .pipeline import SizeResult

GRADE_COLOURS = {                # BGR
    "unripe": (70, 190, 70),
    "half-ripe": (0, 200, 255),
    "ripe": (40, 60, 235),
    "overripe": (60, 80, 130),
    "n/a": (230, 170, 60),
}
TEXT_COLOURS = {"unripe": (130, 240, 130), "half-ripe": (80, 225, 255), "ripe": (130, 150, 255), "overripe": (150, 190, 225)}
CARD = (200, 60, 200)


def _label(img, lines, x, y, scale, thick):
    """Centred text lines [(text, colour), ...] on a dark plate, kept inside the image."""
    sizes = [cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)[0] for t, _ in lines]
    pad, lh = int(8 * scale) + 2, int(max(h for _, h in sizes) * 1.55)
    w, h = max(w for w, _ in sizes) + 2 * pad, lh * len(lines) + pad
    x0 = int(np.clip(x - w / 2, 0, max(img.shape[1] - w, 0)))
    y0 = int(np.clip(y - h / 2, 0, max(img.shape[0] - h, 0)))
    plate = img[y0:y0 + h, x0:x0 + w]
    plate[:] = (plate * 0.25).astype(np.uint8)
    for k, ((t, col), (tw, _)) in enumerate(zip(lines, sizes)):
        cv2.putText(img, t, (x0 + (w - tw) // 2, y0 + lh * (k + 1) - int(0.12 * lh)), cv2.FONT_HERSHEY_SIMPLEX, scale, col, thick, cv2.LINE_AA)


def title(img: np.ndarray, text: str) -> np.ndarray:
    """Add a title bar above an image."""
    s = img.shape[1] / 1600.0
    bar = np.full((int(64 * s), img.shape[1], 3), 30, np.uint8)
    cv2.putText(bar, text, (int(18 * s), int(44 * s)), cv2.FONT_HERSHEY_SIMPLEX, 1.15 * s, (255, 255, 255), max(1, int(2 * s)), cv2.LINE_AA)
    return np.vstack([bar, img])


def draw_reference(out: np.ndarray, res: SizeResult) -> None:
    s = max(out.shape[:2]) / 1600.0
    if res.calibration.polygon is None:
        return
    q = res.calibration.polygon
    cv2.polylines(out, [np.round(q).astype(np.int32)], True, CARD, max(2, int(4 * s)), cv2.LINE_AA)
    _label(out, [(f"{res.calibration.source.upper()} {res.calibration.px_per_mm:.2f} px/mm", (255, 190, 255))],
           float(q[:, 0].mean()), float(q[:, 1].min()) - 24 * s, 0.8 * s, max(1, int(2 * s)))


def annotate(res: SizeResult, panel: bool = True) -> np.ndarray:
    out = res.image.copy()
    s = max(out.shape[:2]) / 1600.0
    draw_reference(out, res)
    for k, it in enumerate(res.items, 1):
        col = GRADE_COLOURS[it.grade.label] if it.measured else (160, 160, 160)
        cv2.drawContours(out, [it.contour], -1, col, max(2, int(4 * s)), cv2.LINE_AA)
        x, y = it.centre_px
        if not it.measured:
            _label(out, [("cut off", (255, 255, 255))], x, y, 0.9 * s, max(1, int(2 * s)))
            continue
        cv2.polylines(out, [np.round(it.size.box_px).astype(np.int32)], True, (255, 160, 0), max(1, int(2 * s)), cv2.LINE_AA)
        text = [(f"#{k} {it.length_cm:.1f} x {it.width_cm:.1f} cm", (255, 255, 255))]
        if it.grade.label != "n/a":
            text.append((it.grade.label.upper(), TEXT_COLOURS[it.grade.label]))
        _label(out, text, x, y, 0.9 * s, max(1, int(2 * s)))
    if not panel:
        return out

    # summary: a strip below the photo, so it never covers an item
    n = len(res.measured)
    lines = [f"{n} item{'s' if n != 1 else ''} measured" + (f", {len(res.items) - n} cut off" if len(res.items) > n else "")]
    for k, it in enumerate(res.items, 1):
        if it.measured:
            idx = f"  (index {it.grade.index:.2f})" if np.isfinite(it.grade.index) else ""
            lines.append(f"#{k}  length {it.length_cm:.1f} cm   width {it.width_cm:.1f} cm   {it.grade.label}{idx}")
    pad, lh = int(16 * s), int(36 * s)
    strip = np.full((lh * len(lines) + 2 * pad, out.shape[1], 3), 30, np.uint8)
    for i, t in enumerate(lines):
        cv2.putText(strip, t, (pad, pad + lh * (i + 1) - int(9 * s)), cv2.FONT_HERSHEY_SIMPLEX, 0.8 * s,
                    (120, 255, 255) if i == 0 else (255, 255, 255), max(1, int(2 * s)), cv2.LINE_AA)
    return np.vstack([out, strip])


def mask_view(res: SizeResult) -> np.ndarray:
    """Reference card and produce mask on black; every item keeps its own colours."""
    out = np.where(res.mask[..., None] > 0, res.image, 0).astype(np.uint8)
    s = max(out.shape[:2]) / 1600.0
    cv2.drawContours(out, [i.contour for i in res.items], -1, (255, 255, 255), max(2, int(4 * s)), cv2.LINE_AA)
    if res.calibration.polygon is not None and res.calibration.source == "card":
        cv2.fillPoly(out, [np.round(res.calibration.polygon).astype(np.int32)], (90, 30, 90), cv2.LINE_AA)
    draw_reference(out, res)
    return out


def calibration_view(res: SizeResult, step_mm: float = 50.0) -> np.ndarray:
    """The homography made visible: a grid of 5 cm squares lying on the table."""
    out = res.image.copy()
    h, w = out.shape[:2]
    c = res.calibration.to_mm([[0, 0], [w, 0], [w, h], [0, h]])
    lo, hi = np.floor(c.min(axis=0) / step_mm) * step_mm, np.ceil(c.max(axis=0) / step_mm) * step_mm
    layer = out.copy()
    for axis in (0, 1):
        for v in np.arange(lo[axis], hi[axis] + 1, step_mm):
            p = np.array([[v, lo[1]], [v, hi[1]]]) if axis == 0 else np.array([[lo[0], v], [hi[0], v]])
            q = np.clip(res.calibration.to_px(p), -1e5, 1e5)
            cv2.line(layer, *[tuple(int(a) for a in r) for r in q], (200, 120, 0), 2, cv2.LINE_AA)
    out = cv2.addWeighted(layer, 0.6, out, 0.4, 0)
    draw_reference(out, res)
    return out


def distance_view(res: SizeResult) -> np.ndarray:
    return cv2.applyColorMap(np.clip(res.distance * 3, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO)


def hue_view(res: SizeResult, balanced: np.ndarray, cfg: Config) -> np.ndarray:
    """Which HSV colour class each produce pixel falls into."""
    out = np.full_like(res.image, 40)
    colours = {"green": (70, 180, 70), "yellow": (0, 220, 255), "orange": (0, 130, 255), "red": (40, 40, 220), "dark": (25, 45, 85)}
    for it in res.items:
        m = np.zeros(res.mask.shape, np.uint8)
        cv2.drawContours(m, [it.contour], -1, 255, -1)
        sel = m > 0
        out[sel] = (190, 190, 190)                                  # glare: no class
        px = out[sel]
        for name, c in hsv_classes(cv2.cvtColor(balanced, cv2.COLOR_BGR2HSV)[sel], cfg).items():
            px[c] = colours[name]
        out[sel] = px
    return out


def grid(panels: List[np.ndarray], columns: int, width: int = 800) -> np.ndarray:
    """Tile equally sized panels into one picture."""
    gap = 8
    small = [cv2.resize(p, (width, round(p.shape[0] * width / p.shape[1])), interpolation=cv2.INTER_AREA) for p in panels]
    rows = []
    for i in range(0, len(small), columns):
        row = small[i:i + columns]
        row += [np.full_like(row[0], 255)] * (columns - len(row))
        row = [np.pad(p, ((0, gap), (0, gap if j < columns - 1 else 0), (0, 0)), constant_values=255) for j, p in enumerate(row)]
        rows.append(np.hstack(row))
    return np.vstack(rows)[:-gap]


def three_step_grid(res: SizeResult) -> np.ndarray:
    """Original -> reference card and produce mask -> size and grade."""
    return grid([title(res.image, "1. Original"), title(mask_view(res), "2. Reference card + produce mask"),
                 title(annotate(res, panel=False), "3. Size in cm + ripeness grade")], 3)
