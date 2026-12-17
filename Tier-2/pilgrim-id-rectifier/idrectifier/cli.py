"""Command-line interface:  python -m idrectifier INPUT [options]"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from .ocr import INSTALL_HINT, tesseract_available
from .pipeline import METHODS, rectify_file, write_image
from .warp import resolve_aspect
from .whitebalance import METHODS as WB_METHODS

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="idrectifier",
        description="Flatten and clean up photos of ID cards / luggage tags taken in harsh sunlight.",
    )
    p.add_argument("input", help="an image file, or a folder of images (batch mode)")
    p.add_argument("-o", "--output", default="output",
                   help="output folder (or a single image path for one input). Default: output/")
    p.add_argument("--method", choices=METHODS, default="auto",
                   help="corner detection: auto = contour and Hough propose, best score wins; "
                        "strip = paper region, for tags cut off by the frame (auto falls back to it)")
    p.add_argument("--aspect", default=None,
                   help="force output aspect: id | badge | passport | <long/short ratio>")
    p.add_argument("--wb", choices=WB_METHODS, default=None, help="white balance (default: see config.py)")
    p.add_argument("--no-flatten", action="store_true",
                   help="skip shading correction: white balance + CLAHE only")
    p.add_argument("--rotate", choices=("0", "90", "180", "270", "auto"), default="0",
                   help="turn the result clockwise; auto lets OCR pick the direction")
    p.add_argument("--ocr", action="store_true", help="read the text and save it as .txt (needs tesseract)")
    p.add_argument("--lang", default=None, help="tesseract language, e.g. ara+eng")
    p.add_argument("--debug", action="store_true",
                   help="save intermediate images (edges, outline, every stage)")
    p.add_argument("-v", "--verbose", action="store_true")
    return p


def collect_inputs(path: Path):
    if path.is_dir():
        return sorted(f for f in path.iterdir() if f.suffix.lower() in IMAGE_EXTS)
    return [path]


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format="%(message)s")
    log = logging.getLogger("idrectifier")

    src = Path(args.input)
    if not src.exists():
        log.error("Input not found: %s", src)
        return 2
    files = collect_inputs(src)
    if not files:
        log.error("No images found in %s", src)
        return 2

    if (args.ocr or args.rotate == "auto") and not tesseract_available():
        log.warning(INSTALL_HINT)
        args.ocr = False  # the images are still produced

    out = Path(args.output)
    single_file_out = len(files) == 1 and out.suffix.lower() in IMAGE_EXTS
    out_dir = out.parent if single_file_out else out
    out_dir.mkdir(parents=True, exist_ok=True)

    aspect = resolve_aspect(args.aspect)
    rotation = args.rotate if args.rotate == "auto" else int(args.rotate)
    done, failures = 0, 0

    for f in files:
        try:
            res = rectify_file(f, method=args.method, aspect=aspect, wb=args.wb,
                               flatten=False if args.no_flatten else None,
                               rotation=rotation, ocr=args.ocr, lang=args.lang)
            dest = out if single_file_out else out_dir / f"{f.stem}_enhanced.png"
            write_image(dest, res.enhanced)
            if not single_file_out:
                write_image(out_dir / f"{f.stem}_rectified.png", res.rectified)
        except Exception as e:  # keep batch runs going
            log.error("[FAIL] %s: %s", f.name, e)
            failures += 1
            continue

        done += 1
        status = "ok" if res.found else "NO OUTLINE (full frame used)"
        log.info("[%s] %s -> %s  (%s, %dx%d)", status, f.name, dest.name, res.method,
                 res.enhanced.shape[1], res.enhanced.shape[0])

        if res.ocr_after:
            dest.with_suffix(".txt").write_text(res.ocr_after.text + "\n", encoding="utf-8")
            log.info("     OCR confidence %.0f -> %.0f after enhancement",
                     res.ocr_before.confidence, res.ocr_after.confidence)

        if args.debug:
            dbg = out_dir / "debug"
            dbg.mkdir(exist_ok=True)
            for name, img in res.debug.items():
                write_image(dbg / f"{f.stem}_{name}.jpg", img)

    log.info("Done: %d rectified, %d failed.", done, failures)
    return 0 if done else 1


if __name__ == "__main__":
    sys.exit(main())
