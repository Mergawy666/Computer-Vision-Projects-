"""Figures: training curves, confusion matrix, benchmark and annotated pages."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from .config import LETTERS, NUM_CLASSES
from .segment import SegmentationResult

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SEQUENTIAL = LinearSegmentedColormap.from_list("blues", ["#cce3fd", "#338ced", "#0e3d7e"])
STYLE = {
    "font.family": "DejaVu Sans",  # ships with matplotlib and covers Arabic
    "axes.edgecolor": AXIS, "axes.labelcolor": MUTED, "axes.titlecolor": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left",
    "axes.grid": True, "grid.color": GRID, "axes.axisbelow": True,
    "xtick.color": MUTED, "ytick.color": MUTED, "legend.frameon": False,
    "figure.facecolor": "white",
}  # fmt: skip


def save(fig: Figure, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def training_curves(history) -> Figure:
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
        epochs = range(1, len(history.train_loss) + 1)
        panels = (
            ("Loss", history.train_loss, history.val_loss),
            ("Accuracy", history.train_acc, history.val_acc),
        )
        for ax, (title, train, val) in zip(axes, panels):
            ax.plot(epochs, train, color=BLUE, lw=2, label="train (augmented)")
            if val:
                ax.plot(epochs, val, color=ORANGE, lw=2, label="validation (unseen writers)")
                ax.axvline(history.best_epoch, color=MUTED, lw=1, ls=":", label="kept epoch")
            ax.set(title=title, xlabel="epoch")
            ax.legend()
        axes[1].set_ylim(max(0.0, min(history.train_acc[1:] or [0.0]) - 0.02), 1.0)
        fig.tight_layout()
    return fig


def confusion_heatmap(cm: np.ndarray) -> Figure:
    """Counts; empty cells stay white so that single errors remain visible."""
    with plt.rc_context(STYLE | {"axes.grid": False}):
        fig, ax = plt.subplots(figsize=(11, 10.5))
        share = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
        ax.imshow(np.ma.masked_where(cm == 0, np.sqrt(share)), cmap=SEQUENTIAL, vmin=0, vmax=1)
        for i, j in zip(*np.nonzero(cm)):
            dark = np.sqrt(share[i, j]) > 0.45
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=7.5,
                    color="white" if dark else INK)  # fmt: skip
        ax.set_xticks(range(NUM_CLASSES), LETTERS, fontsize=13, color=INK)
        ax.set_yticks(range(NUM_CLASSES), LETTERS, fontsize=13, color=INK)
        ax.set_xticks(np.arange(-0.5, NUM_CLASSES), minor=True)
        ax.set_yticks(np.arange(-0.5, NUM_CLASSES), minor=True)
        ax.grid(which="minor", color=GRID, lw=0.5)
        ax.tick_params(which="both", length=0)
        ax.set(xlabel="predicted letter", ylabel="true letter")
        ax.set_title(
            f"AHCD official test split: {np.trace(cm) / cm.sum():.2%} accuracy, "
            f"{int(cm.sum() - np.trace(cm))} errors in {int(cm.sum())} letters"
        )
    return fig


def benchmark_plot(scores: dict[str, list[float]], gaps: tuple[float, ...]) -> Figure:
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(7.5, 4))
        for (name, values), color in zip(scores.items(), (AQUA, ORANGE, BLUE)):
            ax.plot(gaps, values, color=color, lw=2, marker="o", ms=7, label=name)
        ax.invert_xaxis()
        ax.set_ylim(0, 1.02)
        ax.set_xticks(gaps, [f"{g:+.0%}" for g in gaps])
        ax.set(xlabel="gap between letters (negative = overhanging)")
        ax.set_title("Letters isolated with all their dots")
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
        ax.legend(loc="lower left")
    return fig


def annotated_page(result: SegmentationResult, probs: np.ndarray | None = None) -> Figure:
    """Three rows: boxes on the page, the binary image coloured by letter, and
    the strip of CNN inputs with predictions, all in right-to-left order."""
    glyphs = result.glyphs
    h, w = result.gray.shape
    per_row = min(14, max(6, len(glyphs)))
    strip_rows = max(1, -(-len(glyphs) // per_row))
    page_height = min(6.0, 11 * h / w)
    palette = (BLUE, ORANGE, AQUA)
    with plt.rc_context(STYLE | {"axes.grid": False}):
        fig = plt.figure(figsize=(11, 2 * page_height + 1.5 * strip_rows + 1), layout="constrained")
        grid = fig.add_gridspec(
            2 + strip_rows, per_row, height_ratios=[page_height] * 2 + [1.5] * strip_rows
        )
        top = fig.add_subplot(grid[0, :])
        top.imshow(result.gray, cmap="gray", vmin=0, vmax=255)
        top.set_title("Input with segmented letters, numbered in reading order")
        middle = fig.add_subplot(grid[1, :])
        colored = np.full((h, w, 3), 255, np.uint8)
        for i, g in enumerate(glyphs):
            color = palette[i % 3]
            colored[result.owner == i] = [int(color[k : k + 2], 16) for k in (1, 3, 5)]
            x, y, bw, bh = g.bbox
            top.add_patch(Rectangle((x - 2, y - 2), bw + 4, bh + 4, fill=False, ec=color, lw=1.8))
            top.text(x + bw, y - 4, i + 1, color=INK, fontsize=9, ha="right", va="bottom")
        middle.imshow(colored)
        middle.set_title("Dot grouping: strokes and dots of one letter share a colour")
        for ax in (top, middle):
            ax.axis("off")
        for i, g in enumerate(glyphs):
            row, col = divmod(i, per_row)
            ax = fig.add_subplot(grid[2 + row, per_row - 1 - col])
            ax.imshow(g.tile, cmap="gray", vmin=0, vmax=255)
            ax.axis("off")
            if probs is not None:
                k = int(probs[i].argmax())
                ax.set_title(f"{LETTERS[k]}", fontsize=20, loc="center", color=INK)
                ax.text(0.5, -0.06, f"{i + 1}: {probs[i, k]:.0%}", transform=ax.transAxes,
                        ha="center", va="top", fontsize=9, color=MUTED)  # fmt: skip
        if not glyphs:
            fig.text(0.5, 0.1, "no letters found", ha="center", color=MUTED)
    return fig
