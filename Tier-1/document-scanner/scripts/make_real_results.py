"""Rebuild every real-photo figure in results/ from data/samples/real/.

    python scripts/make_real_results.py
"""

import sys
from contextlib import contextmanager
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from docscan import config  # noqa: E402
from docscan.enhance import enhance  # noqa: E402
from docscan.pipeline import draw_outline, scan_image  # noqa: E402
from docscan.warp import resolve_aspect  # noqa: E402

PHOTOS = ROOT / "data/samples/real"
OUT = ROOT / "results"
A4 = resolve_aspect("a4")
JPG = [cv2.IMWRITE_JPEG_QUALITY, 92]

# The pipeline does not detect text direction. These photos were shot with the
# page lying on its side, so their finished scans are turned upright here.
TURN_CLOCKWISE = {"real_photo_02", "real_photo_03", "real_photo_04"}

# Values used before the pipeline was tuned on these photos.
OLD = dict(WORK_HEIGHT=800, EDGE_KERNEL=5, CROP_INSET=0.0,
           PRE_BLUR_FRAC=0.0, ADAPTIVE_C=12, MIN_SPECK_FRAC=0.0)
OLD_BLOCK = 31  # was a fixed pixel size


@contextmanager
def settings(**values):
    saved = {k: getattr(config, k) for k in values}
    try:
        for k, v in values.items():
            setattr(config, k, v)
        yield
    finally:
        for k, v in saved.items():
            setattr(config, k, v)


def upright(img, name):
    return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE) if name in TURN_CLOCKWISE else img


def tile(img, w, h, text, bg=40):
    """Fit ``img`` inside a w x h cell with a caption bar on top."""
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    s = min((w - 16) / img.shape[1], (h - 16) / img.shape[0])
    img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    cell = np.full((h + 36, w, 3), bg, np.uint8)
    y, x = 36 + (h - img.shape[0]) // 2, (w - img.shape[1]) // 2
    cell[y:y + img.shape[0], x:x + img.shape[1]] = img
    cv2.rectangle(cell, (0, 0), (w, 36), (0, 0, 0), -1)
    cv2.putText(cell, text, (12, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    return cell


def title_crop(scan):
    h, w = scan.shape
    return scan[0:int(0.34 * h), 0:int(0.62 * w)]


def main():
    OUT.mkdir(exist_ok=True)
    columns, tuning = [], []
    for path in sorted(PHOTOS.glob("*.jpg")):
        name, n = path.stem, path.stem[-2:]
        photo = cv2.imread(str(path))
        res = scan_image(photo, aspect=A4)
        if not res.found:
            raise SystemExit(f"no page outline found in {path.name}")
        scan = upright(res.final, name)
        cv2.imwrite(str(OUT / f"real_scan_{n}.jpg"), scan, JPG)
        cv2.imwrite(str(OUT / f"real_rectified_{n}.jpg"), upright(res.warped, name), JPG)
        columns.append(np.vstack([
            tile(photo, 560, 420, f"{n}  Before: phone photo"),
            tile(draw_outline(photo, res.corners), 560, 420, f"{n}  Detected corners"),
            tile(scan, 560, 780, f"{n}  After: scan"),
        ]))
        if n in ("01", "03"):  # the two photos with soft focus
            with settings(**OLD):
                old = enhance(scan_image(photo, aspect=A4).warped, "bw", OLD_BLOCK)
                old = upright(old, name)
            tuning.append(np.hstack([tile(title_crop(old), 900, 660, f"{n}  Old settings"),
                                     tile(title_crop(scan), 900, 660, f"{n}  Tuned settings")]))
        print(f"{path.name}: {res.method}, corners {res.corners.round().astype(int).tolist()}")
    cv2.imwrite(str(OUT / "real_comparison_grid.jpg"), np.hstack(columns), JPG)
    cv2.imwrite(str(OUT / "real_tuning.jpg"), np.vstack(tuning), JPG)


if __name__ == "__main__":
    main()
