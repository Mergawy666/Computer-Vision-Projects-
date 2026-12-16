"""Command line: ``python -m medscreen <command>``.

PyTorch is imported only by the commands that need it.
"""

from __future__ import annotations

import argparse
import sys

from medscreen.config import Config


def _run(args) -> None:
    from medscreen.pipeline import run

    names = (
        "data_dir",
        "results_dir",
        "arch",
        "weights",
        "epochs",
        "batch_size",
        "image_size",
        "target_recall",
        "seed",
    )
    run(Config.from_env(**{name: getattr(args, name) for name in names}))


def _predict(args) -> None:
    import math

    import torch

    from medscreen import explain, plots
    from medscreen.data import load_image
    from medscreen.model import load_head

    model, saved = load_head(args.head)
    threshold = args.threshold if args.threshold is not None else saved["threshold"]
    image = torch.from_numpy(load_image(args.image, saved["image_size"]).copy()).float().div(255).unsqueeze(0)
    with torch.no_grad():
        p = torch.sigmoid(model(image.unsqueeze(0))).item()
    label = "PNEUMONIA (flag for review)" if p >= threshold else "NORMAL (not flagged)"
    print(f"{args.image}: {label}  P(pneumonia)={p:.3f}  threshold={threshold:.3f}")
    if args.explain:
        clipped = min(max(threshold, 1e-7), 1 - 1e-7)
        cut = math.log(clipped / (1 - clipped))
        heat = {
            "image": image[0].numpy(),
            "cam": explain.grad_cam(model, image.unsqueeze(0), cut)[0].numpy(),
            "occlusion": explain.occlusion_map(model, image, cut).numpy(),
        }
        plots.prediction_figure(heat, f"{label}\nP(pneumonia) = {p:.3f}", args.explain)
        print(f"heatmaps saved to {args.explain}")
    print("Coursework model. Not for medical use.")


def _synth(args) -> None:
    from medscreen.synthetic import write_dataset

    print(f"synthetic dataset written to {write_dataset(args.out, args.train, args.test)}")


def _update_readme(args) -> None:
    from medscreen.report import update_readme

    update_readme(args.readme, args.metrics, args.allow_synthetic)
    print(f"{args.readme} updated from {args.metrics}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="medscreen", description="Chest X-ray pneumonia screening coursework.")
    commands = parser.add_subparsers(dest="command", required=True)

    p = commands.add_parser("run", help="train, evaluate, explain and write results/")
    p.add_argument("--data-dir", help="folder to search for train/ and test/ (default: /kaggle/input, then data/)")
    p.add_argument("--results-dir")
    p.add_argument("--arch", choices=("resnet18", "mobilenet_v2"))
    p.add_argument("--weights", help="imagenet (default), none, or a .pth file")
    p.add_argument("--epochs", type=int)
    p.add_argument("--batch-size", type=int)
    p.add_argument("--image-size", type=int)
    p.add_argument("--target-recall", type=float, help="validation recall the threshold must reach (default 0.95)")
    p.add_argument("--seed", type=int)
    p.set_defaults(handler=_run)

    p = commands.add_parser("predict", help="score one image with the trained head")
    p.add_argument("image")
    p.add_argument("--head", default="results/head.pt")
    p.add_argument("--threshold", type=float, help="override the saved screening threshold")
    p.add_argument("--explain", metavar="PNG", help="also save Grad-CAM and occlusion heatmaps")
    p.set_defaults(handler=_predict)

    p = commands.add_parser("synth", help="write a small synthetic dataset for a dry run")
    p.add_argument("--out", default="data/synthetic")
    p.add_argument("--train", type=int, default=40, help="images per class")
    p.add_argument("--test", type=int, default=20, help="images per class")
    p.set_defaults(handler=_synth)

    p = commands.add_parser("update-readme", help="copy results/metrics.json into the README table")
    p.add_argument("--readme", default="README.md")
    p.add_argument("--metrics", default="results/metrics.json")
    p.add_argument("--allow-synthetic", action="store_true", help=argparse.SUPPRESS)
    p.set_defaults(handler=_update_readme)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        args.handler(args)
    except (FileNotFoundError, ValueError, RuntimeError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0
