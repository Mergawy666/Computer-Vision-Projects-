"""Build the side-by-side figure used in the README.

    python scripts/make_demo.py                       # synthetic sample
    python scripts/make_demo.py data/samples/my.jpg   # one of your own photos
"""

import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from docscan.pipeline import draw_outline, scan_image  # noqa: E402
from docscan.synthetic import make_photo  # noqa: E402


def fit(img, height=600):
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    s = height / img.shape[0]
    return cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)


def label(img, text):
    img = cv2.copyMakeBorder(img, 36, 0, 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    cv2.putText(img, text, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    return img


def main():
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    if len(sys.argv) > 1:
        photo = cv2.imread(sys.argv[1])
        name = Path(sys.argv[1]).stem
    else:
        photo, _ = make_photo()
        name = "synthetic"
        cv2.imwrite(str(ROOT / "data/samples/synthetic_page.jpg"), photo)
        card, _ = make_photo(kind="id", seed=1)
        cv2.imwrite(str(ROOT / "data/samples/synthetic_id.jpg"), card)

    res = scan_image(photo, mode="bw")
    panels = [label(fit(photo), "1. Input photo"),
              label(fit(draw_outline(photo, res.corners)), f"2. Detected corners ({res.method})"),
              label(fit(res.final), "3. Rectified + thresholded")]
    cv2.imwrite(str(out / f"demo_{name}.jpg"), np.hstack(panels))
    cv2.imwrite(str(out / f"scan_{name}.png"), res.final)
    print("Saved results/demo_%s.jpg" % name)


if __name__ == "__main__":
    main()
