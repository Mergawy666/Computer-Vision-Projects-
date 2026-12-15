"""Command-line interface:  python -m docscan INPUT [options]"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import cv2

from .enhance import MODES
from .pdf import save_pdf
from .pipeline import METHODS, scan_file
from .warp import resolve_aspect

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="docscan",
        description="Turn angled photos of documents / ID cards into flat, clean scans.",
    )
    p.add_argument("input", help="an image file, or a folder of images (batch mode)")
    p.add_argument("-o", "--output", default="output",
                   help="output folder (or a single image path for one input). Default: output/")
    p.add_argument("--mode", choices=MODES, default="bw", help="scan style (default: bw)")
    p.add_argument("--method", choices=METHODS, default="auto",
                   help="corner detection: auto = contour then Hough fallback (default)")
    p.add_argument("--aspect", default=None,
                   help="force output aspect: a4 | letter | id | <long/short ratio>")
    p.add_argument("--pdf", metavar="FILE", help="also write all pages into one PDF")
    p.add_argument("--ocr", action="store_true", help="make the PDF searchable (needs tesseract)")
    p.add_argument("--lang", default="eng", help="tesseract language, e.g. ara+eng (default: eng)")
    p.add_argument("--debug", action="store_true",
                   help="save intermediate images (edges, outline, warped)")
    p.add_argument("-v", "--verbose", action="store_true")
    return p


def collect_inputs(path: Path):
    if path.is_dir():
        return sorted(f for f in path.iterdir() if f.suffix.lower() in IMAGE_EXTS)
    return [path]


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format="%(message)s")
    log = logging.getLogger("docscan")

    src = Path(args.input)
    if not src.exists():
        log.error("Input not found: %s", src)
        return 2
    files = collect_inputs(src)
    if not files:
        log.error("No images found in %s", src)
        return 2

    out = Path(args.output)
    single_file_out = len(files) == 1 and out.suffix.lower() in IMAGE_EXTS
    out_dir = out.parent if single_file_out else out
    out_dir.mkdir(parents=True, exist_ok=True)

    aspect = resolve_aspect(args.aspect)
    pages, failures = [], 0

    for f in files:
        try:
            res = scan_file(f, mode=args.mode, method=args.method, aspect=aspect)
        except Exception as e:  # keep batch runs going
            log.error("[FAIL] %s: %s", f.name, e)
            failures += 1
            continue

        dest = out if single_file_out else out_dir / f"{f.stem}_scan.png"
        cv2.imwrite(str(dest), res.final)
        pages.append(res.final)
        status = "ok" if res.found else "NO OUTLINE (full frame used)"
        log.info("[%s] %s -> %s  (%s, %dx%d)", status, f.name, dest.name, res.method,
                 res.final.shape[1], res.final.shape[0])

        if args.debug:
            dbg = out_dir / "debug"
            dbg.mkdir(exist_ok=True)
            for name, img in res.debug.items():
                cv2.imwrite(str(dbg / f"{f.stem}_{name}.jpg"), img)

    if args.pdf and pages:
        pdf_path = save_pdf(pages, args.pdf, ocr=args.ocr, lang=args.lang)
        log.info("PDF written: %s (%d pages%s)", pdf_path, len(pages), ", searchable" if args.ocr else "")

    log.info("Done: %d scanned, %d failed.", len(pages), failures)
    return 0 if pages else 1


if __name__ == "__main__":
    sys.exit(main())
