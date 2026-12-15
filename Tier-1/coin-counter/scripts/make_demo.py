"""Create the sample photos and the README figures.

    python scripts/make_demo.py                 # synthetic sample photos (default)
"""

import sys
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from coincounter import CoinCounter, Config  # noqa: E402
from coincounter.coins import diameter_range  # noqa: E402
from coincounter.detect import hough_circles  # noqa: E402
from coincounter.synthetic import Scene, make_scene  # noqa: E402
from coincounter.viz import annotate  # noqa: E402


def title(img, text):
    img = img.copy()
    cv2.rectangle(img, (0, 0), (min(img.shape[1], 16 * len(text) + 24), 40), (0, 0, 0), -1)
    cv2.putText(img, text, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    return img


def main():
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    samples = ROOT / "data/samples"
    samples.mkdir(parents=True, exist_ok=True)

    sets = [
        ("sample_01_card.jpg", Scene(n_coins=16, weights=(1, 1, 1, 0.4), distractors=2, seed=5), "card"),
        ("sample_02_a4.jpg", Scene(n_coins=12, weights=(1, 1, 1, 0), reference="a4", seed=11), "a4"),
        ("sample_03_dark_confusable.jpg", Scene(n_coins=10, weights=(0, 0, 1, 1), background="dark", seed=4), "card"),
    ]
    first = None
    for name, scene, ref in sets:
        img, truth = make_scene(scene)
        cv2.imwrite(str(samples / name), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        res = CoinCounter().count(img, ref)
        print(f"{name}: counted {res.total:.2f} EGP (true {truth.total:.2f})")
        cv2.imwrite(str(out / f"annotated_{Path(name).stem}.jpg"), annotate(res), [cv2.IMWRITE_JPEG_QUALITY, 88])
        if first is None:
            first = (img, res)

    # pipeline stages for the first photo
    img, res = first
    cfg = Config()
    gray = cv2.cvtColor(res.image, cv2.COLOR_BGR2GRAY)
    ppm = res.calibration.px_per_mm
    d_lo, d_hi = diameter_range(res.table)
    cand = hough_circles(gray, d_lo / 2 * ppm * (1 - cfg.radius_margin), d_hi / 2 * ppm * (1 + cfg.radius_margin), cfg)
    s1 = title(res.image, "1. photo + reference scale")
    cv2.polylines(s1, [res.calibration.polygon.astype(np.int32)], True, (200, 60, 200), 4, cv2.LINE_AA)
    blur = cv2.GaussianBlur(gray, (0, 0), cfg.blur_sigma)
    s2 = title(cv2.cvtColor(blur, cv2.COLOR_GRAY2BGR), "2. Gaussian blur + HoughCircles")
    for x, y, r in cand:
        cv2.circle(s2, (int(x), int(y)), int(r), (0, 200, 255), 2, cv2.LINE_AA)
    s3 = title(res.image.copy(), "3. refined rims -> diameter in mm")
    for c in res.coins:
        cv2.circle(s3, (int(c.x), int(c.y)), int(c.r_px), (0, 255, 0), 2, cv2.LINE_AA)
        cv2.putText(s3, f"{c.diameter_mm:.1f}", (int(c.x) - 28, int(c.y) + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(s3, f"{c.diameter_mm:.1f}", (int(c.x) - 28, int(c.y) + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    s4 = title(annotate(res)[: res.image.shape[0]], "4. size + colour -> denomination")
    top = np.hstack([s1, s2])
    bot = np.hstack([s3, s4])
    cv2.imwrite(str(out / "pipeline_stages.jpg"), cv2.resize(np.vstack([top, bot]), None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA),
                [cv2.IMWRITE_JPEG_QUALITY, 88])

    # colour check: the same photo with and without it (same-size £1 vs old 50 PT)
    img2, truth2 = make_scene(Scene(n_coins=10, weights=(0, 0, 1, 1), seed=21))
    a = CoinCounter(replace(cfg, use_color=False)).count(img2, "card")
    b = CoinCounter(cfg).count(img2, "card")
    pa = title(annotate(a), f"size only: {a.total:.2f} EGP (true {truth2.total:.2f})")
    pb = title(annotate(b), f"size + colour: {b.total:.2f} EGP (true {truth2.total:.2f})")
    hh = max(pa.shape[0], pb.shape[0])
    pa, pb = (np.vstack([p, np.full((hh - p.shape[0], p.shape[1], 3), 30, np.uint8)]) for p in (pa, pb))
    cv2.imwrite(str(out / "colour_check.jpg"), cv2.resize(np.hstack([pa, pb]), None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA),
                [cv2.IMWRITE_JPEG_QUALITY, 88])
    print("done")


if __name__ == "__main__":
    main()
