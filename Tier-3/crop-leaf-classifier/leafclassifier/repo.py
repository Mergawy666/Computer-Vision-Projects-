"""Bring the Kaggle output zip into the repository and refresh the README."""

from __future__ import annotations

import json
import re
import zipfile
from pathlib import Path

from .evaluate import best_baseline
from .pipeline import RESULT_FILES

START, END = "<!-- results:start -->", "<!-- results:end -->"


def results_block(run: dict) -> str:
    metrics = run["metrics"]
    best = max(metrics, key=lambda name: metrics[name]["macro_f1"])
    rows = []
    for name, m in metrics.items():
        label = f"CNN ({run['config']['arch']}, frozen)" if name == "CNN" else name
        cells = [label, f"{m['accuracy']:.2%}", f"{m['macro_f1']:.4f}"]
        if name == best:
            cells = [f"**{cell}**" for cell in cells]
        rows.append("| " + " | ".join(cells) + " |")
    gap = 100 * (metrics["CNN"]["macro_f1"] - metrics[best_baseline(metrics)]["macro_f1"])
    return "\n".join(
        [
            f"{run['crop']}, {len(run['classes'])} classes, {run['n_test']} held-out test images, "
            f"trained on {run['device']}.",
            "",
            "| Model | Accuracy | Macro-F1 |",
            "|---|---:|---:|",
            *rows,
            "",
            f"CNN minus best classical baseline ({best_baseline(metrics)}): {gap:+.1f} macro-F1 "
            "points. Full report: [results/evaluation.md](results/evaluation.md).",
            "",
            "![Accuracy, macro-F1 and per-class F1](results/baseline_vs_cnn.png)",
            "",
            "![Confusion matrices](results/confusion_matrix.png)",
            "",
            "![Grad-CAM on test leaves](results/gradcam_leaves.png)",
        ]
    )


def import_results(zip_path: str | Path, repo: str | Path = ".") -> list[str]:
    """Copy the known files out of the zip and rewrite the README results section."""
    repo = Path(repo)
    wanted = [f"results/{n}" for n in RESULT_FILES] + ["models/cnn.pt"]
    with zipfile.ZipFile(zip_path) as archive:
        missing = sorted(set(wanted) - set(archive.namelist()))
        if missing:
            raise ValueError(f"{zip_path} is not a results zip; missing {', '.join(missing)}")
        for name in wanted:
            target = repo / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(archive.read(name))

    readme = repo / "README.md"
    text = readme.read_text(encoding="utf-8")
    if START not in text or END not in text:
        raise ValueError(f"README.md has lost its {START} / {END} markers")
    run = json.loads((repo / "results/metrics.json").read_text(encoding="utf-8"))
    block = f"{START}\n{results_block(run)}\n{END}"
    pattern = re.escape(START) + ".*?" + re.escape(END)
    readme.write_text(re.sub(pattern, lambda _: block, text, flags=re.S), encoding="utf-8")
    return wanted
