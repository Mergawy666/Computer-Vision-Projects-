"""Create the sample photos and the README figures.

    python scripts/make_demo.py                                   # synthetic samples -> data/samples, results
    python scripts/make_demo.py --photos data/private/*.jpg       # grids for your own photos -> results
"""

import argparse
import glob
import sys
from dataclasses import replace
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fruitsizer import PROFILES, CalibrationError, Config, FruitSizer  # noqa: E402
from fruitsizer.camera import focal_35mm_from_exif  # noqa: E402
from fruitsizer.grade import white_balance  # noqa: E402
from fruitsizer.segment import background_model  # noqa: E402
from fruitsizer.synthetic import Scene, make_scene, save_photo  # noqa: E402
from fruitsizer.viz import (annotate, calibration_view, distance_view, grid, hue_view, mask_view, three_step_grid,  # noqa: E402
                            title)

OUT = ROOT / "results"
JPEG = [cv2.IMWRITE_JPEG_QUALITY, 88]

SAMPLES = [
    # file, scene, --produce
    ("sample_01_tomato_orange.jpg", Scene(seed=41, n_items=5, kinds=("tomato", "orange")), "default"),
    ("sample_02_banana_lemon.jpg", Scene(seed=42, kinds=("banana", "lemon"), grades=("unripe", "ripe", "overripe")), "yellow"),
    ("sample_03_wood_tilted.jpg", Scene(seed=44, kinds=("mango", "tomato"), background="wood", tilt_deg=12), "default"),
    ("sample_04_dark.jpg", Scene(seed=44, kinds=("orange", "mango", "tomato"), background="dark",
                                 grades=("unripe", "half-ripe", "ripe")), "default"),
]


REAL = [
    # my own photos (file, --produce); the grid is saved under the same name in results/
    ("real_fruit_01.jpg", "yellow"),         # yellow apple: yellow is its ripe colour
    ("real_fruit_02.jpg", "default"),        # red apple
    ("real_fruit_03.jpg", "yellow"),         # banana
]


def load(path: Path, produce: str, cfg: Config = None):
    return FruitSizer(cfg, produce).measure(cv2.imread(str(path)), focal_35mm=focal_35mm_from_exif(path), focal_source="exif")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--photos", nargs="+", help="make grids for these photos instead of the synthetic samples")
    ap.add_argument("--produce", choices=sorted(PROFILES), default="default")
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)

    if args.photos:
        for pattern in args.photos:
            for p in sorted(glob.glob(pattern)) or [pattern]:             # Windows shells do not expand *.jpg
                try:
                    res = load(Path(p), args.produce)
                except (CalibrationError, AttributeError) as e:
                    print(f"{p}: skipped ({'cannot read the file' if isinstance(e, AttributeError) else e})")
                    continue
                cv2.imwrite(str(OUT / f"grid_{Path(p).stem}.jpg"), three_step_grid(res), JPEG)
                print(f"{p}: {len(res.measured)} items -> results/grid_{Path(p).stem}.jpg")
        return

    folder = ROOT / "data/samples"
    folder.mkdir(parents=True, exist_ok=True)
    for name, scene, produce in SAMPLES:
        img, truth = make_scene(scene)
        save_photo(folder / name, img, scene.focal_35mm)
        res = load(folder / name, produce)
        cv2.imwrite(str(OUT / f"grid_{Path(name).stem}.jpg"), three_step_grid(res), JPEG)
        print(name)
        for k, it in enumerate(res.measured, 1):
            t = min(truth.items, key=lambda t: abs(t.centre_px - it.centre_px).sum())
            print(f"  #{k} {t.kind:8s} measured {it.length_cm:4.1f} x {it.width_cm:4.1f} cm {it.grade.label:9s}"
                  f" | true {t.length_mm / 10:4.1f} x {t.width_mm / 10:4.1f} cm {t.grade}")

    for name, produce in REAL:
        res = load(folder / name, produce)
        cv2.imwrite(str(OUT / name), three_step_grid(res), JPEG)
        c = res.calibration
        print(f"{name}  (camera {c.camera_height_mm / 10:.0f} cm above the table, focal length: {c.focal_source})")
        for k, it in enumerate(res.measured, 1):
            print(f"  #{k} measured {it.length_cm:4.1f} x {it.width_cm:4.1f} cm {it.grade.label}")

    # every stage of the pipeline, on the tilted photo
    cfg = Config()
    res = load(folder / SAMPLES[2][0], "default")
    balanced = white_balance(res.image, background_model(res.image), cfg)
    cv2.imwrite(str(OUT / "pipeline_stages.jpg"), grid([
        title(res.image, "1. Photo"),
        title(calibration_view(res), "2. Card corners -> homography (5 cm grid)"),
        title(distance_view(res), "3. Colour distance to the background"),
        title(mask_view(res), "4. Otsu + morphology -> mask"),
        title(hue_view(res, balanced, cfg), "5. HSV colour classes"),
        title(annotate(res, panel=False), "6. Size in cm + ripeness grade")], 3), JPEG)

    # what the height correction changes
    flat = load(folder / SAMPLES[0][0], "default", replace(cfg, correct_height=False, use_homography=False))
    full = load(folder / SAMPLES[0][0], "default")
    cv2.imwrite(str(OUT / "height_correction.jpg"), grid([
        title(annotate(flat, panel=False), "Card scale only: sizes too large"),
        title(annotate(full, panel=False), "With height correction")], 2), JPEG)


if __name__ == "__main__":
    main()
