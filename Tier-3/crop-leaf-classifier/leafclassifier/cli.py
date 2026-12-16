"""Command line: ``python -m leafclassifier {train,predict,import-results}``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import Config


def build_parser() -> argparse.ArgumentParser:
    defaults = Config()
    parser = argparse.ArgumentParser(prog="leafclassifier", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    train = commands.add_parser("train", help="run the baseline and the CNN, then write results/")
    train.add_argument("--data", required=True, help="folder containing PlantVillage, at any depth")
    train.add_argument("--crop", default=defaults.crop, help="Tomato, Potato, ...")
    train.add_argument("--arch", default=defaults.arch, choices=["mobilenet_v2", "resnet18"])
    train.add_argument("--epochs", type=int, default=defaults.epochs)
    train.add_argument("--batch-size", type=int, default=defaults.batch_size)
    train.add_argument("--max-per-class", type=int, default=defaults.max_per_class,
                       help="0 uses every image")
    train.add_argument("--image-size", type=int, default=defaults.image_size)
    train.add_argument("--workers", type=int, default=defaults.num_workers)
    train.add_argument("--no-pretrained", action="store_true",
                       help="random backbone, for offline smoke tests only")
    train.add_argument("--out", default=".", help="where results/ and models/ are written")

    predict = commands.add_parser("predict", help="diagnose one leaf photo")
    predict.add_argument("image")
    predict.add_argument("--model", default="models/cnn.pt")
    predict.add_argument("--top-k", type=int, default=3)
    predict.add_argument("--gradcam", metavar="PNG", help="also save a Grad-CAM overlay here")
    predict.add_argument("--json", action="store_true", help="print machine-readable output")

    importer = commands.add_parser("import-results", help="unpack the Kaggle zip into this repo")
    importer.add_argument("zip")
    importer.add_argument("--repo", default=".")
    return parser


def _train(args: argparse.Namespace) -> None:
    from . import cnn, pipeline
    from .data import discover_dataset, make_splits

    cfg = Config(
        crop=args.crop,
        arch=args.arch,
        epochs=args.epochs,
        batch_size=args.batch_size,
        max_per_class=args.max_per_class or None,
        image_size=args.image_size,
        num_workers=args.workers,
        pretrained=not args.no_pretrained,
    )
    out = Path(args.out)
    root, files = discover_dataset(args.data, cfg.crop)
    splits = make_splits(files, cfg)
    print(f"Using {root}: {len(splits.classes)} classes, "
          f"{len(splits.train)}/{len(splits.val)}/{len(splits.test)} train/val/test images")
    device = cnn.pick_device()
    baseline = pipeline.run_classical(splits, cfg, out / "models")
    deep = pipeline.run_cnn(splits, cfg, out / "models", device)
    pipeline.write_results(splits, cfg, baseline, deep, device, out / "results")
    print((out / "results" / "evaluation.md").read_text(encoding="utf-8"))


def _predict(args: argparse.Namespace) -> None:
    from .inference import LeafPredictor

    result = LeafPredictor(args.model).predict(args.image, args.top_k)
    heatmap = result.pop("gradcam")
    if args.gradcam:
        Path(args.gradcam).parent.mkdir(parents=True, exist_ok=True)
        heatmap.save(args.gradcam)
    if args.json:
        print(json.dumps(result, indent=2))
        return
    print(f"{result['crop']}: {result['disease']} ({result['confidence']:.1%} confidence)")
    for name, probability in result["top"][1:]:
        print(f"  otherwise {name} ({probability:.1%})")
    if result["low_confidence"]:
        print("Low confidence: treat this as unknown and retake the photo on a plain background.")
    if args.gradcam:
        print(f"Grad-CAM saved to {args.gradcam}")


def _import(args: argparse.Namespace) -> None:
    from .repo import import_results

    for name in import_results(args.zip, args.repo):
        print(f"wrote {name}")
    print("updated README.md")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        {"train": _train, "predict": _predict, "import-results": _import}[args.command](args)
    except (OSError, ValueError, RuntimeError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0
