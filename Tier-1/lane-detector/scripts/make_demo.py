"""Create the sample clips and every figure used in the README.

    python scripts/make_demo.py                   # synthetic clips (default)
    python scripts/make_demo.py day.mp4 night.mp4 # your own day / night footage
"""

import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lanedet import Config, LaneDetector  # noqa: E402
from lanedet.explain import montage, stage_panels  # noqa: E402
from lanedet.overlay import render  # noqa: E402
from lanedet.synthetic import SCENARIOS, Scene, frames  # noqa: E402

N = 240          # frames analysed per clip
GIF_FRAMES, GIF_STEP, GIF_W = 30, 3, 400


def synthetic_clip(name, width=960, height=540):
    from dataclasses import replace
    scene = replace(SCENARIOS[name], width=width, height=height)
    return [img for img, _ in frames(scene, N)]


def read_clip(path):
    cap, out = cv2.VideoCapture(str(path)), []
    while len(out) < N:
        ok, f = cap.read()
        if not ok:
            break
        out.append(f)
    return out


def analyse(clip):
    det, results = LaneDetector(Config()), []
    for f in clip:
        results.append(det.process(f))
    return det, results


def best_window(results, length):
    """Start index of the window with the most warning frames."""
    w = np.array([r.warning for r in results], dtype=int)
    if len(w) <= length:
        return 0
    sums = np.convolve(w, np.ones(length, dtype=int), mode="valid")
    return int(np.argmax(sums))


def main():
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    (ROOT / "data/samples").mkdir(parents=True, exist_ok=True)

    if len(sys.argv) >= 3:
        clips = {"day": read_clip(sys.argv[1]), "night": read_clip(sys.argv[2])}
    else:
        clips = {"day": synthetic_clip("day_clutter"), "night": synthetic_clip("night_glare")}
        # small sample videos for people who want to try the CLI immediately
        for key, name in (("day", "day_clutter"), ("night", "night_glare")):
            scene = Scene(**{**SCENARIOS[name].__dict__, "width": 640, "height": 360})
            w = cv2.VideoWriter(str(ROOT / f"data/samples/synthetic_{key}.mp4"),
                                cv2.VideoWriter_fourcc(*"mp4v"), 30, (640, 360))
            for img, _ in frames(scene, 150):
                w.write(img)
            w.release()

    gif_cols, stills = [], []
    for key, clip in clips.items():
        det, results = analyse(clip)
        start = best_window(results, GIF_FRAMES * GIF_STEP)
        idx = list(range(start, min(start + GIF_FRAMES * GIF_STEP, len(clip)), GIF_STEP))
        vis = [render(clip[i], results[i], i, pip=True) for i in idx]
        gif_cols.append([cv2.resize(v, (GIF_W, int(v.shape[0] * GIF_W / v.shape[1])), interpolation=cv2.INTER_AREA) for v in vis])

        warn_idx = next((i for i in idx if results[i].warning), idx[len(idx) // 2])
        stills.append(cv2.resize(render(clip[warn_idx], results[warn_idx], warn_idx, pip=True),
                                 (GIF_W * 2, int(clip[0].shape[0] * GIF_W * 2 / clip[0].shape[1]))))
        # audit image for this clip
        det2 = LaneDetector(Config())
        for f in clip[:warn_idx + 1]:
            r2 = det2.process(f)
        cv2.imwrite(str(out / f"pipeline_stages_{key}.jpg"),
                    montage(stage_panels(clip[warn_idx], r2, det2), cols=4, width=400),
                    [cv2.IMWRITE_JPEG_QUALITY, 88])

    cv2.imwrite(str(out / "demo_day_night.jpg"), np.vstack(stills), [cv2.IMWRITE_JPEG_QUALITY, 88])

    n = min(len(c) for c in gif_cols)
    pil = [Image.fromarray(cv2.cvtColor(np.hstack([c[i] for c in gif_cols]), cv2.COLOR_BGR2RGB)) for i in range(n)]
    pil = [p.convert("P", palette=Image.ADAPTIVE, colors=96) for p in pil]
    pil[0].save(out / "demo.gif", save_all=True, append_images=pil[1:], duration=100, loop=0, optimize=True)
    print("Wrote results/demo.gif, demo_day_night.jpg, pipeline_stages_{day,night}.jpg")


if __name__ == "__main__":
    main()
