"""Drawing: lane polygon, HUD, offset gauge and a picture-in-picture edge view."""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

from .pipeline import FrameResult
from .roi import roi_polygon

GREEN, RED, YELLOW, WHITE, BLACK = (0, 200, 0), (0, 0, 255), (0, 215, 255), (255, 255, 255), (0, 0, 0)


def _pt(x: float, y: float):
    return int(round(x)), int(round(y))


def draw_lanes(frame: np.ndarray, res: FrameResult) -> np.ndarray:
    out = frame.copy()
    h, w = out.shape[:2]
    thick = max(2, w // 240)
    layer = out.copy()
    colour = RED if res.warning else GREEN
    if res.left is not None and res.right is not None:
        poly = np.array([_pt(res.left[0], res.y_bottom), _pt(res.left[1], res.y_top),
                         _pt(res.right[1], res.y_top), _pt(res.right[0], res.y_bottom)], np.int32)
        cv2.fillPoly(layer, [poly], colour)
        out = cv2.addWeighted(layer, 0.30, out, 0.70, 0)
    for lane in (res.left, res.right):
        if lane is not None:
            cv2.line(out, _pt(lane[0], res.y_bottom), _pt(lane[1], res.y_top), YELLOW, thick, cv2.LINE_AA)
    return out


def _text(img, txt, org, scale, colour=WHITE, thick=2):
    cv2.putText(img, txt, org, cv2.FONT_HERSHEY_SIMPLEX, scale, BLACK, thick + 2, cv2.LINE_AA)
    cv2.putText(img, txt, org, cv2.FONT_HERSHEY_SIMPLEX, scale, colour, thick, cv2.LINE_AA)


def draw_hud(frame: np.ndarray, res: FrameResult, frame_idx: Optional[int] = None,
             warn_limit_m: float = 0.5, gauge_range_m: float = 1.5) -> np.ndarray:
    out = frame
    h, w = out.shape[:2]
    s = w / 960.0
    dep = res.departure

    bar = out.copy()
    cv2.rectangle(bar, (0, 0), (w, int(46 * s)), BLACK, -1)
    out = cv2.addWeighted(bar, 0.55, out, 0.45, 0)
    status_col = RED if dep.warning else (GREEN if dep.status == "OK" else YELLOW)
    _text(out, dep.status, (int(12 * s), int(32 * s)), 0.9 * s, status_col)
    off = "--" if dep.offset_m is None else f"{dep.offset_m:+.2f} m"
    _text(out, f"offset {off}", (int(230 * s), int(32 * s)), 0.8 * s)
    _text(out, "NIGHT" if res.night else "DAY", (int(430 * s), int(32 * s)), 0.8 * s, YELLOW if res.night else WHITE)
    if frame_idx is not None:
        _text(out, f"frame {frame_idx}", (int(540 * s), int(32 * s)), 0.7 * s)

    if dep.warning:
        msg = f"LANE DEPARTURE - DRIFTING {dep.side}"
        (tw, th), _ = cv2.getTextSize(msg, cv2.FONT_HERSHEY_SIMPLEX, 1.0 * s, 3)
        x0, y0 = (w - tw) // 2, int(95 * s)
        cv2.rectangle(out, (x0 - 12, y0 - th - 12), (x0 + tw + 12, y0 + 12), RED, -1)
        cv2.putText(out, msg, (x0, y0), cv2.FONT_HERSHEY_SIMPLEX, 1.0 * s, WHITE, 3, cv2.LINE_AA)

    # offset gauge at the bottom: tick marks at +-warn limit, marker = car position
    gw, gy = int(320 * s), h - int(22 * s)
    gx0 = (w - gw) // 2
    cv2.line(out, (gx0, gy), (gx0 + gw, gy), WHITE, 2, cv2.LINE_AA)
    for m in (-warn_limit_m, 0.0, warn_limit_m):
        x = gx0 + int((m / gauge_range_m / 2 + 0.5) * gw)
        cv2.line(out, (x, gy - int(8 * s)), (x, gy + int(8 * s)), RED if m else WHITE, 2, cv2.LINE_AA)
    if dep.offset_m is not None:
        v = float(np.clip(dep.offset_m, -gauge_range_m, gauge_range_m))
        x = gx0 + int((v / gauge_range_m / 2 + 0.5) * gw)
        cv2.circle(out, (x, gy), int(8 * s), RED if dep.warning else GREEN, -1, cv2.LINE_AA)
    return out


def draw_pip(frame: np.ndarray, res: FrameResult, scale: float = 0.28) -> np.ndarray:
    """Small edge-map view (with Hough segments) in the top-right corner."""
    h, w = frame.shape[:2]
    view = cv2.cvtColor(res.edges, cv2.COLOR_GRAY2BGR)
    for x1, y1, x2, y2 in res.left_segments:
        cv2.line(view, _pt(x1, y1), _pt(x2, y2), (255, 120, 0), 2)
    for x1, y1, x2, y2 in res.right_segments:
        cv2.line(view, _pt(x1, y1), _pt(x2, y2), (0, 120, 255), 2)
    pw = int(w * scale)
    ph = int(h * scale)
    view = cv2.resize(view, (pw, ph), interpolation=cv2.INTER_AREA)
    cv2.rectangle(view, (0, 0), (pw - 1, ph - 1), WHITE, 1)
    out = frame.copy()
    y0 = int(120 * w / 960.0)            # below the warning banner
    out[y0:y0 + ph, w - pw - 8:w - 8] = view
    return out


def render(frame: np.ndarray, res: FrameResult, frame_idx: Optional[int] = None,
           pip: bool = False, warn_limit_m: float = 0.5) -> np.ndarray:
    out = draw_lanes(frame, res)
    out = draw_hud(out, res, frame_idx, warn_limit_m)
    if pip:
        out = draw_pip(out, res)
    return out


def draw_roi(frame: np.ndarray, cfg) -> np.ndarray:
    out = frame.copy()
    cv2.polylines(out, [roi_polygon(frame.shape, cfg)], True, (0, 255, 255), 2, cv2.LINE_AA)
    return out
