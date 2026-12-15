"""Create the real-photo figures at the top of the README.

    python scripts/make_real_demo.py a.jpg b.jpg c.jpg      # any order

Writes results/real_panorama_3img.jpg (the panorama), results/real_matches.jpg
(keypoint matches of every link used) and results/real_before_after.jpg
(plain paste vs the default settings).
"""

import sys
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from stitcher import Config, Stitcher  # noqa: E402
from stitcher.viz import draw_matches  # noqa: E402

PANEL_H = 960      # height of one photo in the match figure


def label(img, text):
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
    cv2.rectangle(img, (0, 0), (tw + 24, th + 24), (0, 0, 0), -1)
    cv2.putText(img, text, (12, th + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    return img


def matches_figure(res):
    """One panel per alignment link, left photo on the left, scaled down so the lines stay visible."""
    pos = {i: k for k, i in enumerate(res.order)}
    s = PANEL_H / res.images[0].shape[0]
    small = [cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) for im in res.images]
    panels = []
    for e in sorted(res.tree, key=lambda e: min(pos[e.i], pos[e.j])):
        a, b, ia, ib = (e.i, e.j, e.ia, e.ib) if pos[e.i] < pos[e.j] else (e.j, e.i, e.ib, e.ia)
        panel = draw_matches(small[a], small[b], res.features[a].pts[ia] * s, res.features[b].pts[ib] * s, e.mask)
        text = f"photo {pos[a] + 1} - photo {pos[b] + 1}: {e.inliers} inliers / {e.matches} matches"
        panels.append(label(panel, text))
    return np.vstack(panels)


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    images = [cv2.imread(p) for p in sys.argv[1:]]
    if any(im is None for im in images):
        sys.exit("could not read every photo")
    out = ROOT / "results"
    out.mkdir(exist_ok=True)

    cfg = Config()
    res = Stitcher(cfg).stitch(images)
    cv2.imwrite(str(out / "real_panorama_3img.jpg"), res.pano, [cv2.IMWRITE_JPEG_QUALITY, 92])
    cv2.imwrite(str(out / "real_matches.jpg"), matches_figure(res), [cv2.IMWRITE_JPEG_QUALITY, 88])

    raw = Stitcher(replace(cfg, blend="none", gain=False)).stitch(images)
    pair = [cv2.resize(r.pano, (900, round(r.pano.shape[0] * 900 / r.pano.shape[1])), interpolation=cv2.INTER_AREA)
            for r in (raw, res)]
    label(pair[0], "plain paste")
    label(pair[1], "gain compensation + multi-band")
    cv2.imwrite(str(out / "real_before_after.jpg"), np.hstack(pair), [cv2.IMWRITE_JPEG_QUALITY, 88])

    print("order:", " -> ".join(Path(sys.argv[1 + i]).name for i in res.order))
    print(f"projection={res.projection}  focal={res.focal:.0f} px  size={res.pano.shape[1]}x{res.pano.shape[0]}"
          f"  canvas kept={res.kept_fraction:.0%}  time={res.timings['total']:.1f}s")
    print("links:", [(e.inliers, e.matches) for e in res.tree], "warnings:", res.warnings)


if __name__ == "__main__":
    main()
