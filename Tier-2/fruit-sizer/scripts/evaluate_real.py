"""Compare your own photos with ruler measurements.

    python scripts/evaluate_real.py data/private/measurements.csv

The CSV has one line per item (see data/measurements_template.csv). `item` is the
number (#1, #2, ...) shown on the annotated photo, `grade` may be left empty, and
photo paths are relative to the CSV file. Writes results/real_photos.md.
"""

import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fruitsizer import CalibrationError, FruitSizer  # noqa: E402
from fruitsizer.camera import focal_35mm_from_exif  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("-o", "--output", default=str(ROOT / "results/real_photos.md"))
    args = ap.parse_args()
    base = Path(args.csv).resolve().parent
    with open(args.csv, newline="", encoding="utf-8-sig") as f:
        rows = [{k.strip(): (v or "").strip() for k, v in r.items() if k} for r in csv.DictReader(f)]

    cache, md, errors, grades, missing = {}, [], [], [], 0
    for r in rows:
        key = (r["photo"], r.get("produce") or "default")
        if key not in cache:
            img = cv2.imread(str(base / key[0]))
            if img is None:
                sys.exit(f"cannot read {base / key[0]}")
            try:
                cache[key] = FruitSizer(profile=key[1]).measure(img, focal_35mm=focal_35mm_from_exif(base / key[0]), focal_source="exif")
            except CalibrationError as e:
                print(f"{key[0]}: {e}")
                cache[key] = None
        res, k = cache[key], int(r["item"])
        if not r["length_cm"] or not r["width_cm"]:
            print(f"{r['photo']} #{k}: no ruler values filled in yet, skipped")
            continue
        true = (float(r["length_cm"]), float(r["width_cm"]))
        if res is None or not 1 <= k <= len(res.items) or not res.items[k - 1].measured:
            missing += 1
            md.append(f"| {r['photo']} | #{k} | {true[0]:.1f} x {true[1]:.1f} | not measured | - | - |")
            continue
        it = res.items[k - 1]
        e = [100 * (it.length_cm - true[0]) / true[0], 100 * (it.width_cm - true[1]) / true[1]]
        errors += e
        want = r.get("grade", "")
        if want:
            grades.append(want == it.grade.label)
        md.append(f"| {r['photo']} | #{k} | {true[0]:.1f} x {true[1]:.1f} | {it.length_cm:.1f} x {it.width_cm:.1f} | {e[0]:+.1f}% / {e[1]:+.1f}% | "
                  f"{it.grade.label}{f' (expected {want})' if want else ''} |")
    head = ["# Real photos against a ruler", ""]
    if errors:
        head.append(f"{len(errors) // 2} items in {len(cache)} photos. Mean absolute error {np.abs(errors).mean():.1f}%, bias {np.mean(errors):+.1f}%."
                    + (f" Grade correct: {sum(grades)} of {len(grades)}." if grades else "") + (f" Not measured: {missing}." if missing else ""))
    head += ["", "| Photo | Item | Ruler (cm) | Measured (cm) | Error (length / width) | Grade |", "|---|---|---|---|---|---|"]
    text = "\n".join(head + md) + "\n"
    Path(args.output).write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
