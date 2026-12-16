"""The figures saved to results/."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from matplotlib import colormaps
from matplotlib.figure import Figure  # no pyplot: nothing pops up, nothing leaks

from medscreen.config import CLASSES
from medscreen.metrics import classification_metrics

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
OUTCOME_NAMES = {"TP": "True positive", "FP": "False positive", "FN": "False negative", "TN": "True negative"}


def _style(ax, title: str, xlabel: str) -> None:
    ax.set_title(title, loc="left", fontsize=11, color=INK, fontweight="bold")
    ax.set_xlabel(xlabel, color=MUTED)
    ax.grid(True, axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, length=0)
    for side, spine in ax.spines.items():
        spine.set_visible(side == "bottom")
        spine.set_color(GRID)


def _legend(ax, columns: int) -> None:
    """Below the plot, where it can never cover a line."""
    style = {"frameon": False, "fontsize": 9, "labelcolor": INK, "handlelength": 1.6, "columnspacing": 1.2}
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncols=columns, **style)


def _save(fig: Figure, path: str | Path, note: str = "") -> None:
    if note:
        fig.text(0.995, 0.005, note, ha="right", va="bottom", fontsize=9, color="#c0392b", fontweight="bold")
    fig.savefig(path, dpi=150, facecolor="white")


def training_curves(history, path, note: str = "") -> None:
    epochs = history.column("epoch")
    fig = Figure(figsize=(11, 4.2), layout="constrained")
    left, right = fig.subplots(1, 2)
    for name, label, color in (("train_loss", "Training", BLUE), ("val_loss", "Validation", ORANGE)):
        left.plot(epochs, history.column(name), color=color, linewidth=2, marker="o", markersize=4, label=label)
    _style(left, "Weighted BCE loss", "Epoch")
    left.set_ylim(bottom=0)
    for name, label, color in (
        ("val_roc_auc", "ROC-AUC", BLUE),
        ("val_recall", "Recall", ORANGE),
        ("val_specificity", "Specificity", AQUA),
    ):
        right.plot(epochs, history.column(name), color=color, linewidth=2, marker="o", markersize=4, label=label)
    _style(right, "Validation scores (threshold 0.5)", "Epoch")
    for ax in (left, right):
        ax.axvline(history.best_epoch, color=MUTED, linewidth=1, linestyle=":", label="Epoch kept")
        ax.xaxis.get_major_locator().set_params(integer=True)
        _legend(ax, columns=4)
    _save(fig, path, note)


def confusion_matrices(default: dict, operating: dict, path, note: str = "") -> None:
    fig = Figure(figsize=(10, 4.6), layout="constrained")
    panels = ((default, "Default threshold 0.50"), (operating, f"Screening threshold {operating['threshold']:.2f}"))
    for ax, (m, title) in zip(fig.subplots(1, 2), panels):
        counts = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
        share = counts / np.maximum(counts.sum(axis=1, keepdims=True), 1)
        ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
        for (r, c), n in np.ndenumerate(counts):
            kind = (("TN", "FP"), ("FN", "TP"))[r][c]
            ax.text(
                c, r, f"{n}\n{OUTCOME_NAMES[kind]}\n{share[r, c]:.1%} of row",
                ha="center", va="center", fontsize=11, color="white" if share[r, c] > 0.55 else INK,
            )  # fmt: skip
        ax.set_xticks([0, 1], CLASSES)
        ax.set_yticks([0, 1], CLASSES, rotation=90, va="center")
        ax.set_xlabel("Predicted", color=MUTED)
        ax.set_ylabel("Actual", color=MUTED)
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        precision = "n/a" if np.isnan(m["precision"]) else f"{m['precision']:.3f}"  # nothing was flagged
        ax.set_title(f"{title}\nrecall {m['recall']:.3f}, precision {precision}", fontsize=11, color=INK)
    _save(fig, path, note)


def threshold_tradeoff(y, p, chosen: float, path, note: str = "") -> None:
    grid = np.linspace(0.01, 0.99, 99)
    rows = [classification_metrics(y, p, t) for t in grid]
    fig = Figure(figsize=(8, 4.4), layout="constrained")
    ax = fig.subplots()
    for name, color in (("recall", ORANGE), ("precision", BLUE), ("specificity", AQUA)):
        ax.plot(grid, [r[name] for r in rows], color=color, linewidth=2, label=name.capitalize())
    ax.axvline(0.5, color=MUTED, linewidth=1, linestyle=":", label="Default (0.50)")
    ax.axvline(chosen, color=INK, linewidth=1.2, linestyle="--", label=f"Screening ({chosen:.2f})")
    _style(ax, "Test scores at every threshold", "Flag as PNEUMONIA when P is at least")
    ax.set_ylim(0, 1.02)
    _legend(ax, columns=5)
    _save(fig, path, note)


def blend(image: np.ndarray, heat: np.ndarray) -> np.ndarray:
    """Tint a greyscale image with heat. Returns RGB; places without heat stay untouched.

    Blended here because matplotlib 3.10.0 (used on Kaggle) ignores a per-pixel ``alpha``
    at some image sizes, which hides the X-ray behind an opaque heatmap.
    """
    heat = np.maximum(heat, 0)
    heat = heat / heat.max() if heat.max() > 0 else heat
    alpha = (0.65 * np.sqrt(heat))[..., None]
    return np.clip((1 - alpha) * image[..., None] + alpha * colormaps["inferno"](heat)[..., :3], 0, 1)


def _overlay(ax, image: np.ndarray, heat: np.ndarray | None) -> None:
    """Draw the X-ray, with heat on top if given."""
    ax.imshow(image if heat is None else blend(image, heat), cmap="gray", vmin=0, vmax=1)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def prediction_figure(example: dict, title: str, path) -> None:
    fig = Figure(figsize=(9, 3.9), layout="constrained")
    panels = (("X-ray", None), ("Grad-CAM", example["cam"]), ("Occlusion", example["occlusion"]))
    for ax, (name, heat) in zip(fig.subplots(1, 3), panels):
        _overlay(ax, example["image"], heat)
        ax.set_title(name, fontsize=10, color=INK)
    fig.suptitle(title, fontsize=11, color=INK)
    _save(fig, path)


def explanation_grid(examples: list[dict], path, note: str = "") -> None:
    """One column per case: X-ray, Grad-CAM, occlusion.

    Each example holds ``kind``, ``probability``, ``subtype``, ``image``, ``cam`` and ``occlusion``.
    """
    n = max(len(examples), 1)
    fig = Figure(figsize=(2.5 * n + 0.6, 8.6), layout="constrained")
    axes = fig.subplots(3, n, squeeze=False)
    for row, name in zip(axes, ("X-ray", "Grad-CAM", "Occlusion")):
        row[0].set_ylabel(name, fontsize=12, color=INK)
    for column, ex in zip(axes.T, examples):
        subtype = "" if ex["subtype"] == "unknown" else f"actual: {ex['subtype']}\n"
        column[0].set_title(
            f"{OUTCOME_NAMES[ex['kind']]}\n{subtype}P(pneumonia) = {ex['probability']:.3f}", fontsize=10, color=INK
        )
        for ax, heat in zip(column, (None, ex["cam"], ex["occlusion"])):
            _overlay(ax, ex["image"], heat)
    fig.supxlabel(
        "Bright = supports the predicted class. Each map is scaled on its own, so compare places, not brightness.",
        fontsize=9, color=MUTED,
    )  # fmt: skip
    _save(fig, path, note)
