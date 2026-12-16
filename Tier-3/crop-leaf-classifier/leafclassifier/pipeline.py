"""The experiment, in stages shared by the CLI and the Kaggle notebook."""

from __future__ import annotations

import json
import time
import zipfile
from pathlib import Path

import joblib
import numpy as np
import torch

from . import classical, cnn, evaluate
from .config import Config
from .data import Splits, load_rgb
from .gradcam import grad_cam, overlay

RESULT_FILES = (
    "baseline_vs_cnn.png",
    "confusion_matrix.png",
    "gradcam_leaves.png",
    "evaluation.md",
    "metrics.json",
)


def _labels(samples) -> np.ndarray:
    return np.array([s.label for s in samples])


def run_classical(splits: Splits, cfg: Config, models_dir: str | Path) -> dict:
    """Fit both baselines; return metrics, test predictions and feature time."""
    start = time.perf_counter()
    x_train, x_val, x_test = (
        classical.extract_many(part, cfg) for part in (splits.train, splits.val, splits.test)
    )
    feature_seconds = time.perf_counter() - start
    print(f"{x_train.shape[1]} features per image, extracted in {feature_seconds:.1f}s")

    n = len(splits.classes)
    metrics, predictions, fitted = {}, {}, {}
    for name, model in classical.build_baselines(cfg).items():
        start = time.perf_counter()
        fitted[name] = model.fit(x_train, _labels(splits.train))
        seconds = time.perf_counter() - start
        val = evaluate.compute_metrics(_labels(splits.val), model.predict(x_val), n)
        predictions[name] = model.predict(x_test)
        metrics[name] = evaluate.compute_metrics(_labels(splits.test), predictions[name], n)
        metrics[name] |= {"val_macro_f1": val["macro_f1"], "fit_seconds": seconds}
        print(f"{name:<14} val macro-F1 {val['macro_f1']:.4f}")

    best = evaluate.best_baseline(metrics)
    Path(models_dir).mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {"model": fitted[best], "name": best, "classes": splits.classes, "config": cfg.to_dict()},
        Path(models_dir) / "classical.joblib",
        compress=3,
    )
    return {"metrics": metrics, "predictions": predictions, "feature_seconds": feature_seconds}


def run_cnn(
    splits: Splits, cfg: Config, models_dir: str | Path, device: torch.device, model=None
) -> dict:
    cnn.seed_everything(cfg.seed)
    if model is None:
        model = cnn.LeafNet(
            len(splits.classes), cfg.arch, cfg.pretrained, cfg.hidden_units, cfg.dropout
        )
    start = time.perf_counter()
    history = cnn.fit(model, splits.train, splits.val, cfg, device)
    seconds = time.perf_counter() - start
    predicted = cnn.predict_proba(
        model, cnn.make_loader(splits.test, cfg, train=False), device
    ).argmax(1)
    metrics = evaluate.compute_metrics(_labels(splits.test), predicted, len(splits.classes))
    metrics |= {"val_macro_f1": max(h["val_macro_f1"] for h in history), "fit_seconds": seconds}
    cnn.save_checkpoint(model, splits.classes, cfg, Path(models_dir) / "cnn.pt")
    return {"model": model, "metrics": metrics, "predictions": predicted, "history": history}


def gradcam_panels(model, splits: Splits, cfg: Config, device, limit: int = 10) -> list[dict]:
    """One random test leaf per class. Not hand-picked, so mistakes can appear."""
    rng = np.random.default_rng(cfg.seed)
    chosen = []
    for label in range(min(limit, len(splits.classes))):
        options = [s for s in splits.test if s.label == label]
        chosen.append(options[rng.integers(len(options))])
    images = [load_rgb(s.path) for s in chosen]
    transform = cnn.eval_transform(cfg.image_size)
    heatmaps, probabilities = grad_cam(
        model, torch.stack([transform(i) for i in images]).to(device)
    )
    panels = []
    for sample, image, heatmap, probs in zip(chosen, images, heatmaps, probabilities):
        view = cnn.view_transform(cfg.image_size)(image)
        panels.append(
            {
                "view": view,
                "overlay": overlay(view, heatmap),
                "true": splits.classes[sample.label],
                "predicted": splits.classes[int(probs.argmax())],
                "confidence": float(probs.max()),
            }
        )
    return panels


def write_results(
    splits: Splits, cfg: Config, baseline: dict, deep: dict, device, results_dir: str | Path
) -> dict:
    """Write the three figures, evaluation.md and metrics.json."""
    results = Path(results_dir)
    results.mkdir(parents=True, exist_ok=True)
    metrics = {**baseline["metrics"], "CNN": deep["metrics"]}
    truth = _labels(splits.test)
    cnn_right = deep["predictions"] == truth
    base_right = baseline["predictions"][evaluate.best_baseline(metrics)] == truth
    name = torch.cuda.get_device_name(0) if torch.device(device).type == "cuda" else "CPU"
    run = {
        "crop": cfg.crop,
        "classes": splits.classes,
        "config": cfg.to_dict(),
        "device": name,
        "n_train": len(splits.train),
        "n_val": len(splits.val),
        "n_test": len(splits.test),
        "feature_seconds": baseline["feature_seconds"],
        "only_cnn_right": int((cnn_right & ~base_right).sum()),
        "only_baseline_right": int((base_right & ~cnn_right).sum()),
        "metrics": metrics,
        "history": deep["history"],
    }
    evaluate.plot_comparison(metrics, splits.classes, cfg.crop, results / "baseline_vs_cnn.png")
    evaluate.plot_confusion(metrics, splits.classes, cfg.crop, results / "confusion_matrix.png")
    evaluate.plot_gradcam(
        gradcam_panels(deep["model"], splits, cfg, device), results / "gradcam_leaves.png"
    )
    evaluate.write_report(run, results / "evaluation.md")
    (results / "metrics.json").write_text(json.dumps(run, indent=2), encoding="utf-8")
    return run


def package_outputs(results_dir: str | Path, models_dir: str | Path, zip_path: str | Path) -> Path:
    """Zip results/ and models/cnn.pt with the paths they have in the repository."""
    zip_path = Path(zip_path)
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as archive:
        for name in RESULT_FILES:
            archive.write(Path(results_dir) / name, f"results/{name}")
        archive.write(Path(models_dir) / "cnn.pt", "models/cnn.pt")
    return zip_path
