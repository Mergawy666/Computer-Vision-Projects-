"""Command line:  python -m fruitsizer photo.jpg -o annotated.jpg"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from .camera import focal_35mm_from_exif
from .config import PROFILES, Config
from .pipeline import CalibrationError, FruitSizer, SizeResult
from .viz import annotate, three_step_grid


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="fruitsizer", description="Measure fruit and produce in cm, and grade ripeness, from one photo.")
    p.add_argument("photo")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--ref", choices=["card", "a4"], default="card",
                   help="reference object of known size in the photo: card (85.6x54 mm bank/ID card) or a4 sheet (default: card)")
    g.add_argument("--px-per-mm", type=float, help="skip the reference and give the scale directly")
    p.add_argument("--produce", choices=sorted(PROFILES), default="default",
                   help="ripeness colours: default (green to red/orange), yellow (banana, lemon: yellow is ripe), none (size only)")
    p.add_argument("--method", choices=["otsu", "grabcut"], default=Config.method, help="segmentation (default: otsu)")
    c = p.add_mutually_exclusive_group()
    c.add_argument("--camera-height", type=float, metavar="CM", help="measured distance from the camera to the table")
    c.add_argument("--focal-35mm", type=float, metavar="MM", help="35 mm equivalent focal length (default: from EXIF, else 26)")
    c.add_argument("--no-height-correction", action="store_true", help="report sizes as if the produce were as flat as the card")
    p.add_argument("--height-ratio", type=float, default=Config.height_ratio, help="height / width of the produce (default: %(default)s)")
    p.add_argument("-o", "--output", default="output/annotated.jpg")
    p.add_argument("--grid", metavar="FILE", help="also save the original / mask / result grid")
    p.add_argument("--json", metavar="FILE", help="save the full result as JSON")
    p.add_argument("-v", "--verbose", action="store_true")
    return p


def to_dict(res: SizeResult) -> dict:
    c = res.calibration

    def num(v, n):
        return None if v is None or not np.isfinite(v) else round(float(v), n)
    return {
        "calibration": {"reference": c.source, "px_per_mm": num(c.px_per_mm / res.scale, 4), "camera_height_cm": num(c.camera_height_mm / 10, 1) if c.camera_height_mm else None,
                        "camera_tilt_deg": num(c.tilt_deg, 1), "focal_length_from": c.focal_source},
        "items": [{"id": k, "x": num(i.centre_px[0] / res.scale, 1), "y": num(i.centre_px[1] / res.scale, 1),
                   "length_cm": num(i.length_cm, 2) if i.measured else None, "width_cm": num(i.width_cm, 2) if i.measured else None,
                   "length_on_table_plane_cm": num(i.size.raw_length_mm / 10, 2), "width_on_table_plane_cm": num(i.size.raw_width_mm / 10, 2),
                   "grade": i.grade.label, "ripeness_index": num(i.grade.index, 3),
                   "colours": {n: num(v, 3) for n, v in i.grade.fractions.items()}, "flags": i.flags} for k, i in enumerate(res.items, 1)],
    }


def _save(path: str, img: np.ndarray) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(path, img, [cv2.IMWRITE_JPEG_QUALITY, 92]):
        raise OSError(f"could not write {path}")


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format="%(message)s")
    log = logging.getLogger("fruitsizer")

    img = cv2.imread(args.photo)
    if img is None:
        log.error("Could not read image: %s (HEIC photos must be converted to JPEG first)", args.photo)
        return 2
    cfg = replace(Config(), method=args.method, height_ratio=args.height_ratio, correct_height=not args.no_height_correction,
                  camera_height_mm=args.camera_height * 10 if args.camera_height else None)
    focal, source = (args.focal_35mm, "given") if args.focal_35mm else (focal_35mm_from_exif(args.photo), "exif")
    try:
        res = FruitSizer(cfg, args.produce).measure(img, args.ref, args.px_per_mm, focal, source)
    except CalibrationError as e:
        log.error("Calibration failed: %s", e)
        return 1

    c = res.calibration
    log.info("scale: %.3f px/mm (from %s)", c.px_per_mm / res.scale, c.source)
    if c.camera_height_mm:
        log.info("camera: %.0f cm above the table%s (focal length: %s)", c.camera_height_mm / 10,
                 f", tilted {c.tilt_deg:.0f} degrees" if c.tilt_deg is not None else "", c.focal_source)
    if c.focal_source == "assumed":
        log.info("  note: no focal length in the photo, assuming a %g mm phone camera. Send photos as files, or pass --camera-height",
                 cfg.default_focal_35mm)
    if c.tilt_deg is not None and c.tilt_deg > 20:
        log.warning("  warning: strong tilt. Check on the annotated image that the outlined rectangle really is the card")
    for k, i in enumerate(res.items, 1):
        if i.measured:
            log.info("  #%d  %.1f x %.1f cm  %s%s", k, i.length_cm, i.width_cm, i.grade.label, f"  [{', '.join(i.flags)}]" if i.flags else "")
        else:
            log.info("  #%d  not measured  [%s]", k, ", ".join(i.flags))
    if not res.items:
        log.warning("No produce found.")
    _save(args.output, annotate(res))
    log.info("Saved %s", args.output)
    if args.grid:
        _save(args.grid, three_step_grid(res))
        log.info("Saved %s", args.grid)
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(to_dict(res), indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
