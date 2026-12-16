"""Command line: python -m arabicocr {segment,predict,train,sample}."""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")

import numpy as np

from .config import DEFAULT_CHECKPOINT, LETTER_NAMES, LETTERS, RESULTS_DIR, TRAIN


def _read(path: str) -> np.ndarray:
    # imdecode instead of imread: Windows paths may contain Arabic characters.
    try:
        image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    except (cv2.error, FileNotFoundError) as err:
        raise SystemExit(f"cannot read {path}: {err}") from err
    if image is None:
        raise SystemExit(f"{path} is not an image OpenCV can read")
    return image


def _segment(args: argparse.Namespace, checkpoint: str | None) -> None:
    from . import plots
    from .segment import segment_image

    result = segment_image(_read(args.image), method=args.method, cursive=args.cursive)
    print(f"{len(result.glyphs)} letters, stroke width {result.stroke_width:.1f} px")
    probs = None
    if checkpoint and result.glyphs:
        from .model import load_checkpoint, predict_proba

        model = load_checkpoint(checkpoint)
        probs = predict_proba(model, np.array([g.tile for g in result.glyphs]))
        for i, (g, p) in enumerate(zip(result.glyphs, probs), 1):
            top = p.argsort()[::-1][:3]
            guesses = "  ".join(f"{LETTERS[k]} {LETTER_NAMES[k]} {p[k]:.0%}" for k in top)
            print(f"{i:3d}. line {g.line + 1}  marks {g.n_marks}  {guesses}")
        for line in range(result.glyphs[-1].line + 1):
            picked = [LETTERS[p.argmax()] for g, p in zip(result.glyphs, probs) if g.line == line]
            print(f"line {line + 1}: {' '.join(picked)}")
    out = args.out or RESULTS_DIR / f"{Path(args.image).stem}_annotated.png"
    plots.save(plots.annotated_page(result, probs), out)
    print(f"saved {out}")


def _train(args: argparse.Namespace) -> None:
    from .pipeline import run_experiment

    cfg = replace(TRAIN, arch=args.arch, epochs=args.epochs, seed=args.seed)
    run_experiment(
        args.data, args.out, args.checkpoint, cfg, writer_folds_run=args.writer_folds,
    )  # fmt: skip
    print(f"results in {args.out}, checkpoint in {args.checkpoint}")


def _sample(args: argparse.Namespace) -> None:
    from .compose import random_line
    from .data import load_ahcd

    data = load_ahcd(args.data)
    line = random_line(data.x_test, data.y_test, np.random.default_rng(args.seed), gap=args.gap)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.out), line.image)
    print(f"saved {args.out}; truth, right to left: {' '.join(LETTERS[k] for k in line.labels)}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="arabicocr", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name, text in (
        ("segment", "segment an image without classifying it"),
        ("predict", "segment an image and read every letter"),
    ):
        p = sub.add_parser(name, help=text)
        p.add_argument("image")
        p.add_argument("--method", choices=("cc", "projection"), default="cc")
        p.add_argument("--cursive", action="store_true", help="also cut joined letters (experimental)")
        p.add_argument("--out", type=Path, help="annotated figure (default: results/<name>_annotated.png)")
        if name == "predict":
            p.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    p = sub.add_parser("train", help="train, evaluate and write all result files")
    p.add_argument("--data", required=True, help="folder that contains AHCD (searched recursively)")
    p.add_argument("--out", type=Path, default=RESULTS_DIR)
    p.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    p.add_argument("--arch", choices=("cnn", "resnet18"), default=TRAIN.arch)
    p.add_argument("--epochs", type=int, default=TRAIN.epochs)
    p.add_argument("--seed", type=int, default=TRAIN.seed)
    p.add_argument("--writer-folds", type=int, default=1, choices=range(6),
                   help="writer-held-out folds to run, out of 5 (0 skips)")  # fmt: skip
    p = sub.add_parser("sample", help="compose a test line from AHCD letters")
    p.add_argument("--data", required=True)
    p.add_argument("--out", type=Path, default=Path("samples/line.png"))
    p.add_argument("--gap", type=float, default=0.10)
    p.add_argument("--seed", type=int, default=0)
    return parser


def main(argv: list[str] | None = None) -> None:
    for stream in (sys.stdout, sys.stderr):  # Arabic output on Windows consoles
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    args = build_parser().parse_args(argv)
    if args.command == "train":
        _train(args)
    elif args.command == "sample":
        _sample(args)
    else:
        _segment(args, getattr(args, "checkpoint", None))


if __name__ == "__main__":
    main()
