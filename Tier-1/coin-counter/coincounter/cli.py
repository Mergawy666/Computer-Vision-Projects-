"""Command line:  python -m coincounter photo.jpg --ref card -o annotated.jpg"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import replace
from pathlib import Path

import cv2

from .coins import DEFAULT_TABLE, load_table
from .config import Config
from .pipeline import CalibrationError, CoinCounter
from .viz import annotate


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="coincounter", description="Count and sort Egyptian coins from an overhead photo.")
    p.add_argument("photo")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--ref", choices=["card", "a4"], default="card",
                   help="reference object of known size in the photo: card (85.6x54 mm bank/ID card) or a4 sheet (default: card)")
    g.add_argument("--px-per-mm", type=float, help="skip the reference and give the scale directly")
    p.add_argument("-o", "--output", default="output/annotated.jpg")
    p.add_argument("--json", metavar="FILE", help="save the full result as JSON")
    p.add_argument("--no-color", action="store_true", help="size-only classification (disable the colour check)")
    p.add_argument("--coin-table", metavar="FILE", help="JSON list of coin types to use instead of the built-in table")
    p.add_argument("--param2", type=float, default=Config.hough_param2, help="HoughCircles accumulator threshold")
    p.add_argument("-v", "--verbose", action="store_true")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format="%(message)s")
    log = logging.getLogger("coincounter")

    img = cv2.imread(args.photo)
    if img is None:
        log.error("Could not read image: %s", args.photo)
        return 2
    cfg = replace(Config(), use_color=not args.no_color, hough_param2=args.param2)
    table = load_table(args.coin_table) if args.coin_table else DEFAULT_TABLE
    try:
        res = CoinCounter(cfg, table).count(img, args.ref, args.px_per_mm)
    except CalibrationError as e:
        log.error("Calibration failed: %s", e)
        return 1

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), annotate(res), [cv2.IMWRITE_JPEG_QUALITY, 92])

    log.info("scale: %.3f px/mm (from %s)", res.calibration.px_per_mm / res.scale if res.scale else res.calibration.px_per_mm,
             res.calibration.source)
    for name, n in sorted(res.counts.items()):
        log.info("  %2d x %s", n, name)
    flagged = [c for c in res.coins if c.flags and c.kind is not None]
    log.info("TOTAL: %.2f EGP  (%d coins, %d unknown objects)", res.total, res.n_coins, res.counts.get("unknown", 0))
    for c in flagged:
        log.info("  note: coin at (%d, %d) %.1f mm -> %s [%s]", c.x, c.y, c.diameter_mm, c.kind.name, ", ".join(c.flags))
    log.info("Saved %s", out)

    if args.json:
        data = {
            "total_egp": res.total, "px_per_mm": res.calibration.px_per_mm, "reference": res.calibration.source,
            "counts": res.counts,
            "coins": [{"x": round(c.x, 1), "y": round(c.y, 1), "diameter_mm": round(c.diameter_mm, 2),
                       "denomination": c.kind.name if c.kind else None, "value": c.value, "look": c.look,
                       "confidence": round(c.confidence, 3), "flags": c.flags} for c in res.coins],
        }
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(data, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
