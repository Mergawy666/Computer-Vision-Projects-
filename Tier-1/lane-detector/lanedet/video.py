"""Run the detector over a video file and write an annotated copy + CSV log."""

from __future__ import annotations

import csv
import logging
import time
from pathlib import Path
from typing import Dict, Optional

import cv2

from .config import Config
from .overlay import render
from .pipeline import LaneDetector

log = logging.getLogger("lanedet")

CSV_FIELDS = ["frame", "left_found", "right_found", "tracked_both", "offset_m",
              "warning", "side", "night", "brightness", "status"]


def process_video(src: str | Path, dst: Optional[str | Path] = None, cfg: Optional[Config] = None,
                  csv_path: Optional[str | Path] = None, pip: bool = False,
                  max_frames: Optional[int] = None, show: bool = False) -> Dict[str, float]:
    """Process ``src``; returns a summary dict (detection rates, warning frames, speed)."""
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {src}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    cfg = cfg or Config()
    det = LaneDetector(cfg)

    writer = None
    if dst:
        Path(dst).parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    csv_file = csv_writer = None
    if csv_path:
        Path(csv_path).parent.mkdir(parents=True, exist_ok=True)
        csv_file = open(csv_path, "w", newline="")
        csv_writer = csv.DictWriter(csv_file, CSV_FIELDS)
        csv_writer.writeheader()

    n = raw_both = tracked_both = warn_frames = night_frames = 0
    proc_time = 0.0
    try:
        while max_frames is None or n < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            t0 = time.perf_counter()
            res = det.process(frame)
            proc_time += time.perf_counter() - t0

            raw_both += res.left_raw is not None and res.right_raw is not None
            both = res.left is not None and res.right is not None
            tracked_both += both
            warn_frames += res.warning
            night_frames += res.night

            if csv_writer:
                csv_writer.writerow({
                    "frame": n, "left_found": int(res.left_raw is not None),
                    "right_found": int(res.right_raw is not None), "tracked_both": int(both),
                    "offset_m": "" if res.offset_m is None else f"{res.offset_m:.3f}",
                    "warning": int(res.warning), "side": res.departure.side or "",
                    "night": int(res.night), "brightness": f"{res.brightness:.1f}",
                    "status": res.departure.status})
            if writer or show:
                vis = render(frame, res, n, pip=pip, warn_limit_m=cfg.warn_offset_m)
                if writer:
                    writer.write(vis)
                if show:
                    cv2.imshow("lanedet (q to quit)", vis)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
            n += 1
    finally:
        cap.release()
        if writer:
            writer.release()
        if csv_file:
            csv_file.close()
        if show:
            cv2.destroyAllWindows()

    n = max(n, 1)
    return {
        "frames": n,
        "raw_both_lanes_rate": raw_both / n,
        "tracked_both_lanes_rate": tracked_both / n,
        "warning_frames": warn_frames,
        "night_frame_rate": night_frames / n,
        "ms_per_frame": 1000 * proc_time / n,
        "fps_processing": n / proc_time if proc_time else 0.0,
    }
