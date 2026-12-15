"""Command line:  python -m stitcher PHOTOS... -o panorama.jpg"""

from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import replace
from pathlib import Path
from typing import List

import cv2

from .config import Config
from .stitch import StitchError, Stitcher
from .viz import draw_graph, edge_image, seam_map

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="stitcher", description="Stitch overlapping photos into a panorama.")
    p.add_argument("inputs", nargs="+", help="photo files and/or a folder of photos (any order)")
    p.add_argument("-o", "--output", default="output/panorama.jpg")
    p.add_argument("--detector", choices=["sift", "orb"], default=Config.detector)
    p.add_argument("--ransac", choices=["opencv", "numpy"], default=Config.ransac,
                   help="numpy = the from-scratch DLT + RANSAC implementation")
    p.add_argument("--projection", choices=["auto", "planar", "cylindrical"], default=Config.projection)
    p.add_argument("--blend", choices=["multiband", "feather", "none"], default=Config.blend)
    p.add_argument("--crop", choices=["inner", "bbox", "none"], default=Config.crop)
    p.add_argument("--no-gain", action="store_true", help="disable exposure compensation")
    p.add_argument("--ratio", type=float, default=Config.ratio, help="Lowe ratio-test threshold")
    p.add_argument("--max-dim", type=int, default=Config.max_input_dim, help="resize photos to this longest side")
    p.add_argument("--debug", metavar="DIR", help="save match, graph and seam images here")
    p.add_argument("-v", "--verbose", action="store_true")
    return p


def collect(inputs) -> List[Path]:
    paths: List[Path] = []
    for item in inputs:
        p = Path(item)
        if p.is_dir():
            paths += sorted(f for f in p.iterdir() if f.suffix.lower() in IMAGE_EXTS)
        elif p.exists():
            paths.append(p)
        else:
            raise FileNotFoundError(item)
    return paths


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format="%(message)s")
    log = logging.getLogger("stitcher")

    try:
        paths = collect(args.inputs)
    except FileNotFoundError as e:
        log.error("Not found: %s", e)
        return 2
    images = [cv2.imread(str(p)) for p in paths]
    bad = [str(p) for p, im in zip(paths, images) if im is None]
    if bad:
        log.error("Could not read: %s", ", ".join(bad))
        return 2
    if len(images) < 2:
        log.error("Need at least two photos.")
        return 2

    cfg = replace(Config(), detector=args.detector, ransac=args.ransac, projection=args.projection,
                  blend=args.blend, crop=args.crop, gain=not args.no_gain, ratio=args.ratio,
                  max_input_dim=args.max_dim)
    try:
        res = Stitcher(cfg).stitch(images)
    except StitchError as e:
        log.error("Stitching failed: %s", e)
        return 1

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), res.pano, [cv2.IMWRITE_JPEG_QUALITY, 95])

    names = [p.name for p in paths]
    log.info("Left-to-right order: %s", "  ->  ".join(names[i] for i in res.order))
    for i in res.dropped:
        log.warning("Left out (no overlap): %s", names[i])
    for w in res.warnings:
        if "left out" not in w:
            log.warning("Warning: %s", w)
    log.info("projection=%s  focal=%.0f px  canvas=%dx%d  output=%dx%d (%.0f%% of canvas kept)",
             res.projection, res.focal, *res.canvas_size, res.pano.shape[1], res.pano.shape[0], 100 * res.kept_fraction)
    log.info("links used: %s", ", ".join(f"{names[e.i]}~{names[e.j]} ({e.inliers} inliers)" for e in res.tree))
    log.info("time: %s", "  ".join(f"{k}={v:.2f}s" for k, v in res.timings.items()))
    log.info("Saved %s", out)

    if args.debug:
        d = Path(args.debug)
        d.mkdir(parents=True, exist_ok=True)
        for e in res.tree:
            cv2.imwrite(str(d / f"matches_{names[e.i]}_{names[e.j]}.jpg"), edge_image(res, e))
        cv2.imwrite(str(d / "graph.jpg"), draw_graph(res, names))
        cv2.imwrite(str(d / "seams.jpg"), seam_map(res))
        log.info("Debug images saved to %s", d)
    return 0


if __name__ == "__main__":
    sys.exit(main())
