"""Command line:  python -m lanedet INPUT [options]"""

from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import replace
from pathlib import Path

import cv2

from .config import PRESETS, Config
from .explain import montage, stage_panels
from .overlay import draw_roi, render
from .pipeline import LaneDetector
from .video import process_video

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_roi(text: str):
    """'0.04,0.95 0.40,0.64 0.60,0.64 0.96,0.95' -> ((x, y), ...)"""
    pts = tuple(tuple(float(v) for v in p.split(",")) for p in text.split())
    if len(pts) != 4 or any(len(p) != 2 for p in pts):
        raise argparse.ArgumentTypeError("ROI needs 4 'x,y' fractions: BL TL TR BR")
    return pts


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="lanedet", description="Classical lane detector + lane-departure warning.")
    p.add_argument("input", help="video file, or a single image")
    p.add_argument("-o", "--output", help="annotated output (video or image)")
    p.add_argument("--csv", help="per-frame log (video only)")
    p.add_argument("--pip", action="store_true", help="show the edge / Hough view in a corner")
    p.add_argument("--show", action="store_true", help="live preview window (needs a display)")
    p.add_argument("--max-frames", type=int)
    p.add_argument("--preset", choices=sorted(PRESETS), default="default",
                   help="parameter set from config.py: 'default' (synthetic clips) or 'real' (real dashcam footage)")
    p.add_argument("--roi", type=parse_roi,
                   help='ROI trapezoid as "BLx,BLy TLx,TLy TRx,TRy BRx,BRy" fractions (overrides the preset)')
    p.add_argument("--roi-preview", action="store_true", help="save the first frame with the ROI drawn, then exit")
    p.add_argument("--explain", metavar="IMG", help="save a stage-by-stage audit image of the first frame")
    p.add_argument("--warn-m", type=float, default=Config.warn_offset_m, help="warning threshold (metres)")
    p.add_argument("--lane-width-m", type=float, default=Config.lane_width_m, help="real lane width (metres)")
    p.add_argument("--camera-offset-px", type=float, default=0.0, help="camera mounting offset in pixels")
    p.add_argument("-v", "--verbose", action="store_true")
    return p


def first_frame(path: Path):
    if path.suffix.lower() in IMAGE_EXTS:
        return cv2.imread(str(path))
    cap = cv2.VideoCapture(str(path))
    ok, frame = cap.read()
    cap.release()
    return frame if ok else None


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format="%(message)s")
    log = logging.getLogger("lanedet")

    src = Path(args.input)
    if not src.exists():
        log.error("Input not found: %s", src)
        return 2

    cfg = Config(**PRESETS[args.preset])
    if args.roi:
        cfg = replace(cfg, roi=args.roi)
    cfg = replace(cfg, warn_offset_m=args.warn_m,
                  clear_offset_m=min(Config.clear_offset_m, args.warn_m * 0.7),
                  lane_width_m=args.lane_width_m, camera_offset_px=args.camera_offset_px)

    frame = first_frame(src)
    if frame is None:
        log.error("Could not read a frame from %s", src)
        return 2

    if args.roi_preview:
        out = args.output or "output/roi_preview.jpg"
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(out, draw_roi(frame, cfg))
        log.info("ROI preview saved to %s", out)
        return 0

    if args.explain:
        det = LaneDetector(cfg)
        res = det.process(frame)
        Path(args.explain).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(args.explain, montage(stage_panels(frame, res, det)))
        log.info("Audit image saved to %s", args.explain)
        if src.suffix.lower() not in IMAGE_EXTS and not args.output:
            return 0

    if src.suffix.lower() in IMAGE_EXTS:                       # single image
        det = LaneDetector(cfg)
        res = det.process(frame)
        out = args.output or f"output/{src.stem}_lanes.jpg"
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(out, render(frame, res, pip=args.pip, warn_limit_m=cfg.warn_offset_m))
        log.info("Saved %s  (offset: %s)", out, "n/a" if res.offset_m is None else f"{res.offset_m:+.2f} m")
        return 0

    out = args.output or f"output/{src.stem}_lanes.mp4"
    summary = process_video(src, out, cfg, args.csv, args.pip, args.max_frames, args.show)
    log.info("Saved %s", out)
    log.info("frames=%d  both lanes (raw)=%.0f%%  both lanes (tracked)=%.0f%%  warning frames=%d  night=%.0f%%  %.1f ms/frame (%.0f fps)",
             summary["frames"], 100 * summary["raw_both_lanes_rate"], 100 * summary["tracked_both_lanes_rate"],
             summary["warning_frames"], 100 * summary["night_frame_rate"], summary["ms_per_frame"], summary["fps_processing"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
