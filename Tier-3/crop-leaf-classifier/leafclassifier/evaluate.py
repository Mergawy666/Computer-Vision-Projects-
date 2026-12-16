"""Metrics, figures and the written comparison."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
# Colour-blind-safe, and fixed per model in every figure.
MODEL_COLORS = {"KNN": "#257de0", "Random Forest": "#f47230", "CNN": "#00b894"}
BLUES = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#84b9f3", "#257de0", "#0e3d7e"])


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> dict:
    labels = range(n_classes)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "per_class_f1": f1_score(
            y_true, y_pred, labels=labels, average=None, zero_division=0
        ).tolist(),
        "confusion": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def _clean(ax, grid_axis: str) -> None:
    ax.spines[["top", "right", "left", "bottom"]].set_visible(False)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, colors=MUTED)


def _save(fig: Figure, path: str | Path) -> None:
    fig.savefig(path, dpi=150, facecolor="white", bbox_inches="tight")


def plot_comparison(metrics: dict[str, dict], classes: list[str], crop: str, path) -> None:
    """Left: overall scores for all models. Right: per-class F1, baseline vs CNN."""
    baseline = best_baseline(metrics, on="macro_f1")
    height = max(4.2, 0.45 * len(classes) + 1.8)
    fig = Figure(figsize=(13, height), layout="constrained")
    left, right = fig.subplots(1, 2, width_ratios=[1, 1.35])

    width = 0.24
    for i, (name, m) in enumerate(metrics.items()):
        x = np.arange(2) + (i - (len(metrics) - 1) / 2) * (width + 0.02)
        bars = left.bar(x, [m["accuracy"], m["macro_f1"]], width, color=MODEL_COLORS[name], label=name)
        left.bar_label(bars, fmt=lambda v: f"{v:.1%}", padding=3, fontsize=9, color=INK)
    left.set_xticks([0, 1], ["Accuracy", "Macro-F1"], fontsize=11, color=INK)
    left.set_ylim(0, 1.0)
    left.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    left.set_title("Overall, test set", loc="left", color=INK, fontsize=12, pad=24)
    _clean(left, "y")

    cnn, base = np.array(metrics["CNN"]["per_class_f1"]), np.array(metrics[baseline]["per_class_f1"])
    order = np.argsort(cnn - base)
    y = np.arange(len(classes))
    right.hlines(y, base[order], cnn[order], color="#c9c9c9", linewidth=2, zorder=1)
    for name, values in ((baseline, base), ("CNN", cnn)):
        right.scatter(values[order], y, s=80, color=MODEL_COLORS[name], edgecolor="white",
                      linewidth=1.5, zorder=2)
    right.set_yticks(y, [classes[i] for i in order], color=INK)
    low = min(0.9, np.floor(min(cnn.min(), base.min()) * 10) / 10)
    right.set_xticks(np.linspace(low, 1, 6))
    right.set_xlim(low - 0.02 * (1 - low), 1 + 0.02 * (1 - low))
    right.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    right.set_title(f"F1 per class: CNN vs {baseline}, largest gain on top", loc="left", color=INK,
                    fontsize=12, pad=24)
    _clean(right, "x")

    fig.legend(*left.get_legend_handles_labels(), loc="outside lower center", ncols=len(metrics),
               frameon=False)
    fig.suptitle(f"{crop} leaf disease: classical features vs transfer learning", x=0.01, ha="left",
                 fontsize=14, color=INK)
    _save(fig, path)


def plot_confusion(metrics: dict[str, dict], classes: list[str], crop: str, path) -> None:
    baseline = best_baseline(metrics, on="macro_f1")
    side = max(4.5, 0.62 * len(classes))
    fig = Figure(figsize=(2 * side + 2.5, side + 1.6), layout="constrained")
    axes = fig.subplots(1, 2, sharey=True)
    for ax, name in zip(axes, (baseline, "CNN")):
        counts = np.array(metrics[name]["confusion"], dtype=float)
        rows = counts / np.maximum(counts.sum(1, keepdims=True), 1)
        image = ax.imshow(rows, cmap=BLUES, vmin=0, vmax=1)
        for i, j in zip(*np.nonzero(counts)):
            ax.text(j, i, f"{rows[i, j] * 100:.0f}", ha="center", va="center", fontsize=9,
                    color="white" if rows[i, j] > 0.5 else INK)
        ax.set_xticks(range(len(classes)), classes, rotation=45, ha="right", color=INK)
        ax.set_yticks(range(len(classes)), classes, color=INK)
        ax.set_xlabel("Predicted", color=MUTED)
        ax.set_title(f"{name} (accuracy {metrics[name]['accuracy']:.1%})", loc="left", color=INK)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
    axes[0].set_ylabel("True", color=MUTED)
    bar = fig.colorbar(image, ax=axes, shrink=0.8, format=lambda v, _: f"{v:.0%}")
    bar.outline.set_visible(False)
    fig.suptitle(f"{crop}: where each true class ends up (% of row)", x=0.01, ha="left",
                 fontsize=14, color=INK)
    _save(fig, path)


def plot_gradcam(panels: list[dict], path) -> None:
    """Each panel: view, overlay (PIL images), true, predicted, confidence."""
    columns = min(5, len(panels))
    rows = int(np.ceil(len(panels) / columns))
    fig = Figure(figsize=(2.9 * columns, 6.4 * rows), layout="constrained")
    axes = fig.subplots(2 * rows, columns, squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for i, panel in enumerate(panels):
        row, column = 2 * (i // columns), i % columns
        axes[row][column].imshow(panel["view"])
        axes[row][column].set_title(f"True: {panel['true']}", fontsize=9, color=INK, wrap=True)
        axes[row + 1][column].imshow(panel["overlay"])
        mark = "correct" if panel["true"] == panel["predicted"] else "WRONG"
        axes[row + 1][column].set_title(
            f"{panel['predicted']}\n{panel['confidence']:.0%}, {mark}", fontsize=9, color=INK)
    fig.suptitle("Grad-CAM: regions that pushed the CNN toward its prediction (bright = stronger)",
                 x=0.01, ha="left", fontsize=13, color=INK)
    _save(fig, path)


def best_baseline(metrics: dict[str, dict], on: str = "val_macro_f1") -> str:
    """Strongest classical model. Figures and report use its *validation* score if present."""
    names = [n for n in metrics if n != "CNN"]
    if all("val_macro_f1" in metrics[n] for n in names):
        on = "val_macro_f1"
    return max(names, key=lambda n: metrics[n][on])


def write_report(run: dict, path: str | Path) -> None:
    """Markdown report. Every claim is computed from this run, including who won."""
    metrics, classes = run["metrics"], run["classes"]
    baseline = best_baseline(metrics)
    base, cnn = metrics[baseline], metrics["CNN"]
    gap = 100 * (cnn["macro_f1"] - base["macro_f1"])
    if abs(gap) < 0.05:
        verdict = f"The CNN and {baseline} tie on macro-F1."
    elif gap > 0:
        verdict = f"The CNN beats the best classical baseline ({baseline}) by {gap:.1f} macro-F1 points."
    else:
        verdict = f"The best classical baseline ({baseline}) beats the CNN by {-gap:.1f} macro-F1 points."

    lines = [f"# {run['crop']} leaf disease: evaluation", "", f"**{verdict}**", ""]
    lines += ["| Model | Accuracy | Macro-F1 | Training time (s) |", "|---|---:|---:|---:|"]
    for name, m in metrics.items():
        label = f"CNN ({run['config']['arch']}, frozen)" if name == "CNN" else name
        lines.append(f"| {label} | {m['accuracy']:.2%} | {m['macro_f1']:.4f} | {m['fit_seconds']:.1f} |")
    lines += [
        "",
        f"All models were scored on the same {run['n_test']} held-out images. "
        f"Only the CNN was right on {run['only_cnn_right']}; "
        f"only {baseline} was right on {run['only_baseline_right']}.",
        f"KNN and Random Forest times exclude {run['feature_seconds']:.1f} s of shared feature "
        f"extraction. Device for the CNN: {run['device']}.",
        "",
        "## F1 per class",
        "",
        f"| Class | Test images | {baseline} | CNN | Change |",
        "|---|---:|---:|---:|---:|",
    ]
    support = np.array(cnn["confusion"]).sum(1)
    for i, name in enumerate(classes):
        b, c = base["per_class_f1"][i], cnn["per_class_f1"][i]
        lines.append(f"| {name} | {support[i]} | {b:.3f} | {c:.3f} | {c - b:+.3f} |")

    lines += ["", "## Most frequent CNN mistakes", ""]
    errors = np.array(cnn["confusion"])
    np.fill_diagonal(errors, 0)
    ranked = [np.unravel_index(k, errors.shape) for k in np.argsort(-errors, axis=None)[:5]]
    ranked = [(i, j) for i, j in ranked if errors[i, j] > 0]
    lines += [f"- {classes[i]} predicted as {classes[j]}: {errors[i, j]}" for i, j in ranked]
    if not ranked:
        lines.append("None on this test set.")

    cfg = run["config"]
    cap = cfg["max_per_class"]
    lines += [
        "",
        "## Protocol",
        "",
        f"- Split: {run['n_train']} train / {run['n_val']} validation / {run['n_test']} test images, "
        f"stratified by class, seed {cfg['seed']}.",
        f"- Blocks of {cfg['frames_per_group']} consecutive camera frames stay in one split, to limit "
        "leakage between photos of the same leaf.",
        "- The baseline and the CNN epoch were chosen on validation macro-F1. The test set was used once.",
        f"- ImageNet-pretrained backbone: {'yes' if cfg['pretrained'] else 'NO (random weights)'}; "
        f"{cfg['epochs']} epochs; "
        + (f"about {cap} images per class at most." if cap else "all images used."),
        "- PlantVillage photos are single leaves on plain backgrounds. "
        "These scores do not predict accuracy on field photos.",
        "",
    ]
    Path(path).write_text("\n".join(lines), encoding="utf-8")
