"""Build the comparison grids: photo -> rectified -> enhanced -> OCR before / after.

    python scripts/make_demo.py                  # synthetic samples -> results/
    python scripts/make_demo.py data/real        # your photos -> results/real/
    python scripts/make_demo.py data/real --publish   # -> results/real_*.jpg (committed by git!)
    python scripts/make_demo.py photo.jpg --rotate auto --lang ara+eng

A text file next to a photo (photo.jpg + photo.txt) is used as the true text.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from idrectifier.cli import collect_inputs  # noqa: E402
from idrectifier.ocr import INSTALL_HINT, tesseract_available  # noqa: E402
from idrectifier.pipeline import enhance, rectify_file, write_image  # noqa: E402
from idrectifier.viz import comparison_row, tile  # noqa: E402
from idrectifier.warp import resolve_aspect  # noqa: E402
from idrectifier.whitebalance import white_balance  # noqa: E402

SAMPLES = ROOT / "data/samples"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("input", nargs="?", default=str(SAMPLES), help="photo or folder (default: data/samples)")
    p.add_argument("--rotate", default="0", choices=("0", "90", "180", "270", "auto"))
    p.add_argument("--aspect", default=None)
    p.add_argument("--lang", default=None)
    p.add_argument("--publish", action="store_true",
                   help="save real results where git commits them; only for photos you may show publicly")
    args = p.parse_args()

    src = Path(args.input)
    files = collect_inputs(src) if src.exists() else []
    if not files:
        raise SystemExit(f"No images found in {src}. Put .jpg or .png photos there first.")
    is_samples = src.resolve() == SAMPLES.resolve()
    out = ROOT / "results" if is_samples else ROOT / "results/real"  # results/real/ is git-ignored
    prefix = ""
    if args.publish and not is_samples:
        out, prefix = ROOT / "results", "real_"
    out.mkdir(parents=True, exist_ok=True)
    if not tesseract_available():
        print(INSTALL_HINT)

    rotation = args.rotate if args.rotate == "auto" else int(args.rotate)
    rows, stages = [], []
    for f in files:
        try:
            res = rectify_file(f, aspect=resolve_aspect(args.aspect), rotation=rotation, ocr=True, lang=args.lang)
        except Exception as e:
            print(f"[FAIL] {f.name}: {e}")
            continue
        txt = f.with_suffix(".txt")
        row = comparison_row(res, f.stem, txt.read_text(encoding="utf-8") if txt.exists() else None)
        rows.append(row)
        write_image(out / f"{prefix}demo_{f.stem}.jpg", row)
        size = (500, 330)
        stages.append(np.hstack([
            tile(res.rectified, *size, f"{f.stem}: rectified"[:44]),
            tile(white_balance(res.rectified), *size, "+ white balance"),
            tile(enhance(res.rectified, flatten=False), *size, "+ white balance + CLAHE"),
            tile(res.enhanced, *size, "+ white balance + shading + CLAHE")]))
        print(f"{f.name}: {res.method}{'' if res.found else ' (no outline, full frame used)'}")
    if not rows:
        raise SystemExit("None of the photos could be processed.")
    write_image(out / f"{prefix}comparison_grid.jpg", np.vstack(rows[:12]))
    write_image(out / f"{prefix}stages_grid.jpg", np.vstack(stages[:4]))
    print(f"Saved {out.relative_to(ROOT)}/{prefix}comparison_grid.jpg and {prefix}stages_grid.jpg")


if __name__ == "__main__":
    main()
