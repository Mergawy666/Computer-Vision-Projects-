"""Annotated output image: coloured circles, values, reference outline and a summary panel."""

from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np

from .pipeline import CountResult

PALETTE = {                      # BGR
    "25 piastres": (200, 160, 30),
    "50 piastres": (30, 140, 240),
    "1 pound": (60, 190, 60),
    "50 piastres (2005 issue)": (30, 100, 200),
    "2 piastres (Farouk)": (230, 230, 120),
    "5 piastres (1972)": (220, 90, 160),
    "5 piastres (2004)": (60, 220, 240),
    "10 piastres (1984)": (200, 130, 60),
    "20 piastres (1984)": (120, 200, 120),
    "25 piastres (1993, holed)": (120, 90, 240),
}
UNKNOWN = (60, 60, 230)


def _text(img, txt, org, scale=0.7, col=(255, 255, 255), thick=2):
    cv2.putText(img, txt, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, txt, org, cv2.FONT_HERSHEY_SIMPLEX, scale, col, thick, cv2.LINE_AA)


def annotate(res: CountResult) -> np.ndarray:
    out = res.image.copy()
    h, w = out.shape[:2]
    s = max(w, h) / 1600.0

    if res.calibration.polygon is not None:
        cv2.polylines(out, [res.calibration.polygon.astype(np.int32)], True, (200, 60, 200), max(2, int(3 * s)), cv2.LINE_AA)
        p = res.calibration.polygon[0]
        _text(out, f"reference {res.calibration.source.upper()}  {res.calibration.px_per_mm:.2f} px/mm",
              (int(p[0]), int(max(p[1] - 10, 24))), 0.6 * s, (255, 200, 255), max(1, int(2 * s)))

    for c in res.coins:
        col = PALETTE.get(c.kind.name, (200, 200, 200)) if c.kind else UNKNOWN
        centre, r = (int(round(c.x)), int(round(c.y))), int(round(c.r_px))
        cv2.circle(out, centre, r, col, max(2, int(4 * s)), cv2.LINE_AA)
        if c.kind is None:
            cv2.line(out, (centre[0] - r // 2, centre[1] - r // 2), (centre[0] + r // 2, centre[1] + r // 2), col, max(2, int(3 * s)), cv2.LINE_AA)
            cv2.line(out, (centre[0] - r // 2, centre[1] + r // 2), (centre[0] + r // 2, centre[1] - r // 2), col, max(2, int(3 * s)), cv2.LINE_AA)
            label = f"? {c.diameter_mm:.0f}mm"
        else:
            label = f"{c.kind.value:.2f}" + ("?" if "ambiguous" in c.flags else "")
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.8 * s, max(2, int(2 * s)))
        _text(out, label, (centre[0] - tw // 2, centre[1] + th // 2), 0.8 * s, (255, 255, 255), max(2, int(2 * s)))

    # summary panel: a strip below the photo, so it never covers a coin
    lines = [f"TOTAL  {res.total:.2f} EGP   ({res.n_coins} coins)"]
    by = {}
    for c in res.coins:
        if c.kind:
            by.setdefault(c.kind.name, [0, c.kind.value])[0] += 1
    for name, (n, v) in sorted(by.items(), key=lambda kv: kv[1][1]):
        lines.append(f"{n} x {name} = {n * v:.2f}")
    unk = sum(1 for c in res.coins if c.kind is None)
    if unk:
        lines.append(f"{unk} unknown object(s) not counted")
    pad, lh = int(14 * s), int(34 * s)
    strip = np.full((lh * len(lines) + 2 * pad, w, 3), 30, np.uint8)
    for i, t in enumerate(lines):
        _text(strip, t, (pad, pad + lh * (i + 1) - int(8 * s)), 0.8 * s, (120, 255, 255) if i == 0 else (255, 255, 255), 2)
    return np.vstack([out, strip])
