"""Create the sample photos and every figure used in the README.

    python scripts/make_demo.py                  # synthetic landmark series (default)
    python scripts/make_demo.py my_photos/       # your own photos
"""

import sys
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from stitcher import Config, Stitcher  # noqa: E402
from stitcher.blend import apply_gains, blend, gain_compensation  # noqa: E402
from stitcher.synthetic import make_scene, make_series  # noqa: E402
from stitcher.viz import draw_graph, edge_image, seam_map  # noqa: E402


def title(img, text):
    img = img.copy()
    cv2.rectangle(img, (0, 0), (min(img.shape[1], 14 * len(text) + 20), 34), (0, 0, 0), -1)
    cv2.putText(img, text, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    return img


def main():
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    samples = ROOT / "data/samples"
    samples.mkdir(parents=True, exist_ok=True)

    if len(sys.argv) > 1:
        paths = sorted(p for p in Path(sys.argv[1]).iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        images = [cv2.imread(str(p)) for p in paths]
        names = [p.name for p in paths]
    else:
        series = make_series(6, overlap=0.4, scene=make_scene(0), seed=0, shuffle=True)
        images = series.images
        names = [f"IMG_{k + 1:02d}.jpg" for k in range(len(images))]
        for nm, im in zip(names, images):
            cv2.imwrite(str(samples / nm), im, [cv2.IMWRITE_JPEG_QUALITY, 90])

    # contact sheet of the inputs, in the (shuffled) file order
    thumbs = [title(cv2.resize(im, (320, int(im.shape[0] * 320 / im.shape[1])), interpolation=cv2.INTER_AREA), nm)
              for im, nm in zip(images, names)]
    rows_ = []
    for r in range(0, len(thumbs), 3):
        row = thumbs[r:r + 3]
        row += [np.zeros_like(thumbs[0])] * (3 - len(row))
        rows_.append(np.hstack(row))
    cv2.imwrite(str(out / "input_photos.jpg"), np.vstack(rows_), [cv2.IMWRITE_JPEG_QUALITY, 88])

    cfg = Config()
    res = Stitcher(cfg).stitch(images)
    print("order:", [names[i] for i in res.order], "projection:", res.projection, "f=%.0f" % res.focal)
    cv2.imwrite(str(out / "panorama.jpg"), res.pano, [cv2.IMWRITE_JPEG_QUALITY, 92])
    cv2.imwrite(str(out / "graph.jpg"), draw_graph(res, names), [cv2.IMWRITE_JPEG_QUALITY, 90])
    cv2.imwrite(str(out / "seams.jpg"), cv2.resize(seam_map(res), None, fx=0.5, fy=0.5), [cv2.IMWRITE_JPEG_QUALITY, 90])
    best = max(res.tree, key=lambda e: e.inliers)
    cv2.imwrite(str(out / "matches.jpg"), edge_image(res, best), [cv2.IMWRITE_JPEG_QUALITY, 88])

    # blending comparison: raw paste (no exposure fix) / feather / multi-band
    plist_raw = [res.patches[i] for i in res.used]
    rows = []
    for label, c in (("1. no exposure fix, no blending", replace(cfg, blend="none", gain=False)),
                     ("2. feather blending", replace(cfg, blend="feather")),
                     ("3. gain compensation + multi-band", cfg)):
        r = Stitcher(c).stitch(images)
        rows.append(title(r.pano, label))
    cv2.imwrite(str(out / "blend_comparison.jpg"), cv2.resize(np.vstack(rows), None, fx=0.5, fy=0.5),
                [cv2.IMWRITE_JPEG_QUALITY, 88])

    # build-up animation: photos appear one by one in left-to-right order
    ordered = [res.patches[i] for i in res.order]
    frames = []
    x0, y0, x1, y1 = res.crop_box
    for k in range(1, len(ordered) + 1):
        sub = ordered[:k]
        sub_img, sub_mask = blend(sub, res.canvas_size, "multiband", cfg.bands)
        frame = sub_img[y0:y1, x0:x1].copy()
        cv2.putText(frame, f"{k}/{len(ordered)} photos", (14, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(frame, f"{k}/{len(ordered)} photos", (14, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 1, cv2.LINE_AA)
        frames.append(cv2.resize(frame, (900, int(frame.shape[0] * 900 / frame.shape[1])), interpolation=cv2.INTER_AREA))
    frames += [frames[-1]] * 3
    pil = [Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)).convert("P", palette=Image.ADAPTIVE, colors=128) for f in frames]
    pil[0].save(out / "buildup.gif", save_all=True, append_images=pil[1:], duration=700, loop=0, optimize=True)
    print("done")


if __name__ == "__main__":
    main()
