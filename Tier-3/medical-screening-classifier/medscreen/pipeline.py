"""The full experiment, as steps the notebook and the CLI both call."""

from __future__ import annotations

import csv
import json
import time
from collections import Counter
from dataclasses import dataclass, field

import numpy as np
import torch

from medscreen import explain, plots, report
from medscreen.config import Config
from medscreen.data import DataBundle, ImageSet, load_data
from medscreen.metrics import (
    bootstrap_intervals,
    classification_metrics,
    outcomes,
    predictive_values,
    ranking_metrics,
    threshold_for_recall,
)
from medscreen.model import ScreeningModel, build_model, pick_device, save_head
from medscreen.train import History, predict_logits, sigmoid, train_head

PREVALENCES = (0.01, 0.05, 0.10, 0.30)


@dataclass
class Experiment:
    cfg: Config
    data: DataBundle
    model: ScreeningModel
    device: torch.device
    started: float
    history: History = field(default_factory=History)
    probabilities: np.ndarray | None = None
    metrics: dict = field(default_factory=dict)

    @property
    def threshold_logit(self) -> float:
        t = float(np.clip(self.metrics["operating"]["threshold"], 1e-7, 1 - 1e-7))
        return float(np.log(t / (1 - t)))

    @property
    def outcome(self) -> np.ndarray:
        return outcomes(_labels(self.data.test), self.probabilities, self.metrics["operating"]["threshold"])


def _labels(data: ImageSet) -> np.ndarray:
    return data.labels.numpy().astype(int)


def _describe(data: ImageSet) -> dict:
    positives = int(data.labels.sum())
    return {
        "normal": len(data) - positives,
        "pneumonia": positives,
        "total": len(data),
        "patients": len({s.patient for s in data.samples}),
    }


def setup(cfg: Config, log=print) -> Experiment:
    """Load the data and build the model."""
    started = time.time()
    device = pick_device()
    data = load_data(cfg)
    log(f"dataset: {data.root}")
    for name in ("train", "val", "test"):
        d = _describe(getattr(data, name))
        log(f"  {name:5s} {d['normal']:5d} NORMAL {d['pneumonia']:5d} PNEUMONIA from {d['patients']} patient IDs")
    log(f"loaded in {time.time() - started:.0f} s; device: {device}")
    return Experiment(cfg, data, build_model(cfg).to(device), device, started)


def train(exp: Experiment, log=print) -> None:
    exp.history = train_head(exp.model, exp.data, exp.cfg, log)
    log(f"kept epoch {exp.history.best_epoch} (lowest validation loss)")


def evaluate(exp: Experiment) -> dict:
    """Pick the threshold on validation, then score the test set once."""
    cfg, data = exp.cfg, exp.data
    y_val, p_val = _labels(data.val), sigmoid(predict_logits(exp.model, data.val, cfg.batch_size))
    threshold = threshold_for_recall(y_val, p_val, cfg.target_recall)

    y, p = _labels(data.test), sigmoid(predict_logits(exp.model, data.test, cfg.batch_size))
    exp.probabilities = p
    operating = classification_metrics(y, p, threshold)
    at_val = classification_metrics(y_val, p_val, threshold)
    operating |= {
        "target_recall": cfg.target_recall,
        "val_recall": at_val["recall"],
        "val_specificity": at_val["specificity"],
    }
    kinds = outcomes(y, p, threshold)
    wrong = np.isin(kinds, ("FP", "FN"))
    subtypes = np.array([s.subtype for s in data.test.samples])
    patients = [s.patient for s in data.test.samples]

    shared = data.shared_patients
    repeated = np.array([name in shared for name in patients])
    clean = None
    if repeated.any() and (~repeated).any():
        clean = classification_metrics(y[~repeated], p[~repeated], threshold)
        clean |= ranking_metrics(y[~repeated], p[~repeated]) | {"total": int((~repeated).sum())}

    def worst(kind: str) -> list[dict]:
        idx = np.flatnonzero(kinds == kind)
        idx = idx[np.argsort(-p[idx] if kind == "FP" else p[idx], kind="stable")][:8]
        return [_case(data.test, p, i) for i in idx]

    exp.metrics = {
        "run": {
            "synthetic": data.is_synthetic,
            "arch": cfg.arch,
            "weights": cfg.weights,
            "image_size": cfg.image_size,
            "epochs": cfg.epochs,
            "best_epoch": exp.history.best_epoch,
            "seed": cfg.seed,
            "bootstrap_samples": cfg.bootstrap_samples,
            "border_fraction": cfg.border_fraction,
            "device": torch.cuda.get_device_name() if exp.device.type == "cuda" else "CPU",
            "torch": torch.__version__,
        },
        "data": {name: _describe(getattr(data, name)) for name in ("train", "val", "test")},
        "default": classification_metrics(y, p, 0.5),
        "operating": operating,
        "ranking": ranking_metrics(y, p),
        "intervals": bootstrap_intervals(y, p, patients, threshold, cfg.bootstrap_samples, cfg.seed),
        "predictive_values": [predictive_values(operating["recall"], operating["specificity"], q) for q in PREVALENCES],
        "by_subtype": {
            name: {
                "total": int((subtypes == name).sum()),
                "errors": int(wrong[subtypes == name].sum()),
                "correct_rate": float(1 - wrong[subtypes == name].mean()),
            }
            for name in ("normal", "bacteria", "virus", "unknown")
            if (subtypes == name).any()
        },
        "overlap": {"patient_ids": len(shared), "test_images": int(repeated.sum()), "clean": clean},
        "worst_errors": {"FN": worst("FN"), "FP": worst("FP")},
    }
    return exp.metrics


def _case(data: ImageSet, p: np.ndarray, i: int) -> dict:
    sample = data.samples[i]
    name = "/".join(sample.path.replace("\\", "/").split("/")[-2:])
    return {"file": name, "subtype": sample.subtype, "p": float(p[i])}


def explain_predictions(exp: Experiment) -> list[dict]:
    """Grad-CAM on every test image, occlusion on the few shown in the figure."""
    cfg, test, kinds = exp.cfg, exp.data.test, exp.outcome
    cams = torch.cat(
        [
            explain.grad_cam(exp.model, x.to(exp.device), exp.threshold_logit).cpu()
            for x, _ in test.batches(cfg.batch_size)
        ]
    )
    shares = explain.border_share(cams, cfg.border_fraction).numpy()
    by_outcome = {}
    for kind in ("TP", "FP", "FN", "TN"):
        values = shares[(kinds == kind) & ~np.isnan(shares)]
        by_outcome[kind] = {"count": len(values), "mean_border_share": float(values.mean()) if len(values) else None}
    exp.metrics["saliency"] = {
        "by_outcome": by_outcome,
        "uniform_border_share": explain.uniform_border_share(cfg.border_fraction),
    }
    examples = []
    for i in explain.pick_examples(kinds, exp.probabilities, cfg.examples_per_outcome):
        image = test.images[i].float().to(exp.device) / 255
        examples.append(
            {
                "kind": str(kinds[i]),
                "probability": float(exp.probabilities[i]),
                "subtype": test.samples[i].subtype,
                "image": image[0].cpu().numpy(),
                "cam": cams[i].numpy(),
                "occlusion": explain.occlusion_map(exp.model, image, exp.threshold_logit).cpu().numpy(),
            }
        )
    return examples


def write_results(exp: Experiment, examples: list[dict]) -> None:
    """Save every figure, table and the trained head to ``results_dir``."""
    out, m, kinds = exp.cfg.results_path, exp.metrics, exp.outcome
    out.mkdir(parents=True, exist_ok=True)
    note = "SYNTHETIC DATA - NOT X-RAYS" if m["run"]["synthetic"] else ""
    plots.training_curves(exp.history, out / "training_curves.png", note)
    plots.confusion_matrices(m["default"], m["operating"], out / "confusion_matrix.png", note)
    plots.threshold_tradeoff(
        _labels(exp.data.test), exp.probabilities, m["operating"]["threshold"], out / "threshold_tradeoff.png", note
    )
    plots.explanation_grid(examples, out / "gradcam_grid.png", note)
    save_head(exp.model, exp.cfg, m["operating"]["threshold"], out / "head.pt")

    header = ["file", "actual", "subtype", "patient", "p_pneumonia", "outcome"]
    rows = []
    for i, sample in enumerate(exp.data.test.samples):
        case = _case(exp.data.test, exp.probabilities, i)
        actual = "PNEUMONIA" if sample.label else "NORMAL"
        rows.append([case["file"], actual, sample.subtype, sample.patient, f"{case['p']:.6f}", str(kinds[i])])
    for name, keep in (("predictions.csv", rows), ("misclassified.csv", [r for r in rows if r[-1] in ("FP", "FN")])):
        with open(out / name, "w", newline="", encoding="utf-8") as handle:
            csv.writer(handle).writerows([header, *keep])

    m["run"]["seconds"] = time.time() - exp.started
    m["history"] = exp.history.rows
    (out / "metrics.json").write_text(json.dumps(m, indent=2), encoding="utf-8")
    (out / "evaluation.md").write_text(report.evaluation_markdown(m), encoding="utf-8")


def run(cfg: Config, log=print) -> Experiment:
    exp = setup(cfg, log)
    train(exp, log)
    evaluate(exp)
    write_results(exp, explain_predictions(exp))
    log(f"outcomes at the screening threshold: {dict(Counter(exp.outcome.tolist()))}")
    log(f"results written to {cfg.results_path}/")
    return exp
