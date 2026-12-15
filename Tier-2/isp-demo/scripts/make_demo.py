"""Generate data/samples/ and the static README figures in results/.

python scripts/make_demo.py
python scripts/make_demo.py --image photo.NEF     # also run your own photo
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from minisp import STAGES, ISPParams, RawFrame, config, run_isp  # noqa: E402
from minisp.figures import crop, label_grid  # noqa: E402
from minisp.io import load_any, load_real_example, save_mosaic, simulate_frame  # noqa: E402
from minisp.metrics import match_size, psnr, ssim  # noqa: E402
from minisp.pipeline import auto_gains  # noqa: E402
from minisp.scenes import SCENES  # noqa: E402


def save_rgb(path: Path, image: np.ndarray, quality: int = 92) -> None:
    options = [cv2.IMWRITE_JPEG_QUALITY, quality] if path.suffix == ".jpg" else []
    ok, data = cv2.imencode(path.suffix, image[..., ::-1], options)
    if not ok:
        raise RuntimeError(f"Could not encode {path}")
    data.tofile(path)
    print(f"  wrote {path.relative_to(config.ROOT_DIR)}")


def make_samples() -> None:
    """Write the drawn scenes, plus one scene as a 12-bit mosaic and a JPEG."""
    for name, draw in SCENES.items():
        save_rgb(config.SAMPLES_DIR / f"{name}.png", draw())
    scene = SCENES["landscape"]()
    save_rgb(config.SAMPLES_DIR / "landscape_reference.jpg", scene, quality=90)
    path = config.SAMPLES_DIR / "landscape_bayer12.png"
    save_mosaic(path, simulate_frame(scene))
    print(f"  wrote {path.relative_to(config.ROOT_DIR)}")


def format_gains(gains: tuple[float, float, float]) -> str:
    return " / ".join(f"{g:.2f}" for g in gains)


def params_for(frame: RawFrame, gains: tuple[float, float, float]) -> ISPParams:
    return ISPParams(black_level=frame.black_level, gains=gains)


def stages_figure(frame: RawFrame, heading: str, center: tuple[float, float]) -> np.ndarray:
    """Top row: every stage. Bottom row: the same small patch, enlarged."""
    gains = auto_gains(frame, frame.black_level)
    result = run_isp(frame, params_for(frame, gains))
    images = list(result.images.values())
    notes = [
        f"{frame.pattern} samples, one colour per pixel",
        f"subtract {frame.black_level:.0f} DN, scale to 0-1",
        f"{config.DEFAULT_DEMOSAIC} interpolation to full RGB",
        f"Gray-World gains {format_gains(gains)}",
        f"out = in ^ (1 / {config.DEFAULT_GAMMA})",
    ]
    patches = [crop(image, center, 24) for image in images]
    return label_grid(
        [images, patches],
        [list(STAGES), ["24 x 24 px detail"] * len(images)],
        [notes, ["enlarged, no smoothing"] * len(images)],
        heading,
    )


def comparison_row(frame: RawFrame) -> tuple[list, list, list]:
    """Our ISP with two white balances next to the reference image."""
    options = [("Custom ISP, Gray-World WB", auto_gains(frame, frame.black_level))]
    if frame.as_shot_gains:
        options.append(("Custom ISP, as-shot WB", frame.as_shot_gains))
    images, titles, notes = [], [], []
    for title, gains in options:
        final = run_isp(frame, params_for(frame, gains)).final
        reference = match_size(frame.reference, final.shape)
        images.append(final)
        titles.append(title)
        notes.append(f"PSNR {psnr(final, reference):.1f} dB, SSIM {ssim(final, reference):.3f}")
    return images + [reference], titles + [frame.reference_label], notes + ["reference"]


def comparison_figure(frames: list[RawFrame]) -> np.ndarray:
    images, titles, notes = zip(*(comparison_row(f) for f in frames))
    return label_grid(
        list(images), list(titles), list(notes), "Custom ISP vs. reference JPEG", cell_width=640
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--image", type=Path, help="also build both figures for this file")
    args = parser.parse_args()
    config.SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("Sample images")
    make_samples()

    print("Figures")
    simulated = load_any(config.SAMPLES_DIR / "landscape.png")
    simulated.reference = load_any(config.SAMPLES_DIR / "landscape_reference.jpg").reference
    simulated.reference_label = "Original JPEG (simulated scene)"
    real = load_real_example()

    figure = stages_figure(simulated, "ISP stages on a simulated Bayer frame", (0.42, 0.93))
    save_rgb(config.RESULTS_DIR / "pipeline_stages.jpg", figure)
    figure = stages_figure(real, "ISP stages on real Nikon RAW data (NASA, ISS)", (0.64, 0.52))
    save_rgb(config.RESULTS_DIR / "pipeline_stages_real.jpg", figure)
    save_rgb(config.RESULTS_DIR / "jpeg_comparison.jpg", comparison_figure([simulated, real]))

    if args.image:
        frame = load_any(args.image)
        stem = args.image.stem
        figure = stages_figure(frame, f"ISP stages: {args.image.name}", (0.5, 0.5))
        save_rgb(config.RESULTS_DIR / f"{stem}_stages.jpg", figure)
        if frame.reference is not None:
            save_rgb(config.RESULTS_DIR / f"{stem}_comparison.jpg", comparison_figure([frame]))


if __name__ == "__main__":
    main()
