"""The complete experiment: train, evaluate, write every result file."""

from __future__ import annotations

import json
import platform
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch

from . import evaluate, plots
from .compose import compose_line
from .config import LETTERS, TRAIN, TrainConfig
from .data import load_ahcd, test_blocks, to_tiles, train_blocks, writer_overlap
from .model import pick_device, predict_proba, save_checkpoint
from .segment import segment_image
from .train import fit

DEMO_WORDS = ("مدرسه", "شجره")  # spelled with AHCD's 28 letters, written unjoined


def demo_line(data, rng: np.random.Generator):
    """Spell the demo words with random *test* letters."""
    labels = [LETTERS.index(ch) for word in DEMO_WORDS for ch in word]
    rows = [int(rng.choice(np.flatnonzero(data.y_test == c))) for c in labels]
    return compose_line(data.x_test[rows], labels, rng, gap=0.08)


def held_out_writers(data, tiles, cfg: TrainConfig, folds: int, run: int, log=print):
    """Train without some writer blocks, test on everything they wrote.
    The last epoch is used, so the held-out writers never influence training."""
    a, b = train_blocks(data), test_blocks(data)
    if a is None or b is None:
        return None
    order = np.random.default_rng(cfg.seed).permutation(a.max() + 1)
    scores, correct, total = [], 0, 0
    for k in range(run):
        out = order[k::folds]
        in_a, in_b = np.isin(a, out), np.isin(b, out)
        log(f"writer-held-out fold {k + 1}/{run}: testing on {len(out)} unseen writer blocks")
        model, _ = fit(tiles[0][~in_a], data.y_train[~in_a], cfg=replace(cfg, seed=cfg.seed + k),
                       log=lambda s: None)  # fmt: skip
        x = np.concatenate([tiles[0][in_a], tiles[1][in_b]])
        y = np.concatenate([data.y_train[in_a], data.y_test[in_b]])
        hits = predict_proba(model, x).argmax(1) == y
        scores.append(float(hits.mean()))
        correct, total = correct + int(hits.sum()), total + len(y)
        log(f"  accuracy {scores[-1]:.4f}")
    detail = f"{run} of {folds} folds, {correct} / {total} letters"
    if run > 1:
        detail += f", folds {min(scores):.2%} to {max(scores):.2%}"
    return {"mean": correct / total, "detail": detail, "folds": scores}


def run_experiment(
    data_dir: str | Path,
    out_dir: str | Path,
    checkpoint: str | Path,
    cfg: TrainConfig = TRAIN,
    writer_folds: int = 5,
    writer_folds_run: int = 1,
    lines_per_gap: int = 100,
    log=print,
) -> dict:
    out_dir = Path(out_dir)
    data = load_ahcd(data_dir)
    log(f"AHCD from {data.source}: {len(data.x_train)} train, {len(data.x_test)} test letters")
    tiles = (to_tiles(data.x_train), to_tiles(data.x_test))

    # Validation = whole writer blocks, so checkpoint choice favours new writers.
    blocks = train_blocks(data)
    rng = np.random.default_rng(cfg.seed)
    if blocks is not None:
        val = np.isin(blocks, rng.permutation(blocks.max() + 1)[: cfg.val_writers])
    else:
        val = rng.random(len(data.y_train)) < 0.1
    model, history = fit(
        tiles[0][~val], data.y_train[~val], tiles[0][val], data.y_train[val], cfg, log=log
    )
    cm = evaluate.confusion_matrix(data.y_test, predict_proba(model, tiles[1]).argmax(1))
    accuracy = float(np.trace(cm) / cm.sum())
    log(f"official test accuracy: {accuracy:.4f}")
    save_checkpoint(checkpoint, model, cfg.arch, test_accuracy=accuracy, config=asdict(cfg))
    plots.save(plots.training_curves(history), out_dir / "training_curves.png")
    plots.save(plots.confusion_heatmap(cm), out_dir / "confusion_matrix_28class.png")

    bench = evaluate.segmentation_benchmark(data.x_test, data.y_test, lines_per_gap)
    plots.save(plots.benchmark_plot(bench, evaluate.GAPS), out_dir / "segmentation_benchmark.png")
    e2e = evaluate.end_to_end(model, data.x_test, data.y_test, lines=3 * lines_per_gap)
    log(f"end to end: {e2e}")
    result = segment_image(demo_line(data, np.random.default_rng(3)).image)
    probs = predict_proba(model, np.array([g.tile for g in result.glyphs]))
    plots.save(plots.annotated_page(result, probs), out_dir / "segmentation_demo.png")

    overlap = writer_overlap(data)
    held_out = None
    if writer_folds_run:
        held_out = held_out_writers(data, tiles, cfg, writer_folds, writer_folds_run, log)
    device = pick_device()
    name = torch.cuda.get_device_name() if device.type == "cuda" else "CPU"
    parameters = sum(p.numel() for p in model.parameters())
    info = {
        "Data": f"AHCD ({data.source} files), {len(data.x_train)} train / {len(data.x_test)} test",
        "Model": f"{cfg.arch}, {parameters:,} parameters",
        "Training": f"{cfg.epochs} epochs in {history.seconds:.0f} s on {name}, "
        f"epoch {history.best_epoch} kept (best on {int(val.sum())} validation letters)",
        "Best validation accuracy (unseen writers)": f"{max(history.val_acc):.2%}",
        "Software": f"Python {platform.python_version()}, PyTorch {torch.__version__}",
    }
    text = evaluate.report_markdown(cm, bench, e2e, info, overlap, held_out)
    evaluate.write_report(out_dir / "evaluation.md", text)
    metrics = {
        "test_accuracy": accuracy, "segmentation": bench, "end_to_end": e2e,
        "writer_overlap": overlap, "writer_held_out": held_out, "history": asdict(history),
    }  # fmt: skip
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics
