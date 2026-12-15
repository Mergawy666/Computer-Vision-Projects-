"""'Audit trail' view: one image showing the output of every pipeline stage."""

from __future__ import annotations

import cv2
import numpy as np

from .overlay import draw_lanes, draw_roi
from .pipeline import FrameResult, LaneDetector


def _bgr(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img.copy()


def _title(img: np.ndarray, text: str) -> np.ndarray:
    img = _bgr(img)
    cv2.rectangle(img, (0, 0), (img.shape[1], 30), (0, 0, 0), -1)
    cv2.putText(img, text, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
    return img


def stage_panels(frame: np.ndarray, res: FrameResult, detector: LaneDetector):
    """Return [(title, image), ...] for every stage of the pipeline."""
    mode = "night" if res.night else "day"
    segs = _bgr(frame)
    for x1, y1, x2, y2 in res.segments:
        cv2.line(segs, (int(x1), int(y1)), (int(x2), int(y2)), (200, 200, 200), 1, cv2.LINE_AA)
    for x1, y1, x2, y2 in res.left_segments:
        cv2.line(segs, (int(x1), int(y1)), (int(x2), int(y2)), (255, 120, 0), 3, cv2.LINE_AA)
    for x1, y1, x2, y2 in res.right_segments:
        cv2.line(segs, (int(x1), int(y1)), (int(x2), int(y2)), (0, 120, 255), 3, cv2.LINE_AA)
    return [
        ("1. input + ROI trapezoid", draw_roi(frame, detector.cfg)),
        (f"2. gray + blur ({mode} mode)", res.blurred),
        ("3. Canny edges", res.edges_full),
        ("4. ROI-masked edges", res.edges),
        ("5. paint test (white top-hat)", np.clip(res.tophat.astype(np.float32) * 4, 0, 255).astype(np.uint8)),
        ("6. HoughLinesP + slope split", segs),
        ("7. fitted + smoothed lanes", draw_lanes(frame, res)),
    ]


def montage(panels, cols: int = 4, width: int = 480) -> np.ndarray:
    tiles = []
    for title, img in panels:
        s = width / img.shape[1]
        tiles.append(_title(cv2.resize(_bgr(img), None, fx=s, fy=s, interpolation=cv2.INTER_AREA), title))
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
    return np.vstack(rows)
