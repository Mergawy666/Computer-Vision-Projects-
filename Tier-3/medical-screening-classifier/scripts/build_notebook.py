"""Build notebooks/train_and_eval_kaggle.ipynb from the package source.

The notebook has to run on Kaggle without this repository, so it carries a copy of each
module. Generating it keeps that copy identical to the tested code.

    python scripts/build_notebook.py
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "notebooks" / "train_and_eval_kaggle.ipynb"

MODULES = (
    ("__init__", ""),
    ("config", "Every setting in one place."),
    ("data", "Find the dataset, split by patient, decode once, augment on the GPU."),
    ("model", "Frozen backbone plus a new one-logit head."),
    ("metrics", "Recall, precision, threshold choice and patient-level bootstrap."),
    ("train", "Train the head, keep the epoch with the lowest validation loss."),
    ("explain", "Grad-CAM and occlusion sensitivity."),
    ("plots", "Figures."),
    ("report", "`evaluation.md` and the README table."),
    ("pipeline", "The steps that the cells below call."),
)

INTRO = """# Chest X-ray pneumonia screening

Transfer learning on [Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia):
a frozen ImageNet backbone with a new classification head, judged on **recall** and **precision**, with Grad-CAM and
occlusion maps of its hits and mistakes.

**Before you run**

1. **Add Input**: search for `chest-xray-pneumonia` and attach the one by *Paul Mooney*.
2. **Settings > Accelerator**: choose **GPU T4 x2**. Not P100, which current PyTorch builds no longer support.
3. **Settings > Internet**: **On**, to download the ImageNet weights.

Then **Run All**. The last cell writes `medical-screening-results.zip`.

Source: [github.com/Mergawy666/medical-screening-classifier](https://github.com/Mergawy666/medical-screening-classifier).
Coursework. Not a medical device."""

WORKDIR = """import os
import sys
import tempfile
from pathlib import Path

kaggle = Path("/kaggle/working")
WORK = Path(os.environ.get("MEDSCREEN_WORKDIR") or (kaggle if kaggle.is_dir() else tempfile.mkdtemp()))
(WORK / "medscreen").mkdir(parents=True, exist_ok=True)
os.chdir(WORK)
sys.path.insert(0, str(WORK))
print("working in", WORK)"""

CONFIG = """from medscreen.config import KAGGLE_DATASET, Config

cfg = Config.from_env(
    arch="resnet18",  # or "mobilenet_v2"
    target_recall=0.95,  # recall the threshold must reach on the validation images
)
cfg"""

FIND = """from medscreen.data import find_dataset_root

try:
    root = find_dataset_root(cfg.data_dir)
except FileNotFoundError as error:
    if not kaggle.is_dir():
        raise
    print(error)
    print("Trying to fetch it with kagglehub instead...")
    import dataclasses

    import kagglehub

    cfg = dataclasses.replace(cfg, data_dir=kagglehub.dataset_download(KAGGLE_DATASET))
    root = find_dataset_root(cfg.data_dir)
print("dataset:", root)"""

SETUP = """from medscreen import pipeline

exp = pipeline.setup(cfg)
if exp.device.type != "cuda":
    print("WARNING: no usable GPU. This will work but take much longer. Choose GPU T4 x2 and restart.")"""

ZIP = """import shutil

archive = shutil.make_archive("medical-screening-results", "zip", root_dir=".", base_dir=cfg.results_dir)
print(f"{archive}  ({os.path.getsize(archive) / 1e6:.1f} MB)")

from IPython.display import FileLink

FileLink("medical-screening-results.zip")"""

NEXT = """## Put the results in the repository

Download `medical-screening-results.zip` from the link above (or from **Output** in the right-hand panel) and unzip it in
the repository root. It contains a `results/` folder that replaces the placeholders. Then run:

```bash
python -m medscreen update-readme
```

That copies the numbers into the README table."""


def _cell(kind: str, source: str) -> dict:
    cell = {"cell_type": kind, "metadata": {}, "source": source.splitlines(keepends=True)}
    if kind == "code":
        cell |= {"execution_count": None, "outputs": []}
    return cell


def build() -> dict:
    cells = [("markdown", INTRO), ("code", WORKDIR)]
    cells.append(
        ("markdown", "## The code\n\nThese cells write the same `medscreen` package that is tested in the repository.")
    )
    for name, purpose in MODULES:
        if purpose:
            cells.append(("markdown", f"**`medscreen/{name}.py`**: {purpose}"))
        source = (ROOT / "medscreen" / f"{name}.py").read_text(encoding="utf-8")
        cells.append(("code", f"%%writefile medscreen/{name}.py\n{source}"))
    show = "from IPython.display import Image, Markdown, display\n\n"
    cells += [
        ("markdown", "## Settings"),
        ("code", CONFIG),
        ("markdown", "## Data\n\nThe official test folder stays untouched. The 16-image `val` folder is too small to use, so "
                     "`train` and `val` are pooled and split again, keeping each patient on one side."),
        ("code", FIND),
        ("code", SETUP),
        ("markdown", "## Train the head\n\nThe backbone stays frozen, including its BatchNorm statistics."),
        ("code", "pipeline.train(exp)"),
        ("markdown", "## Evaluate\n\nThe threshold is chosen on validation images. The test set is scored once."),
        ("code", "metrics = pipeline.evaluate(exp)\nmetrics[\"default\"], metrics[\"operating\"]"),
        ("markdown", "## Explain and save\n\nGrad-CAM runs on every test image; occlusion runs on the cases in the figure."),
        ("code", "examples = pipeline.explain_predictions(exp)\npipeline.write_results(exp, examples)\n"
                 "sorted(p.name for p in cfg.results_path.iterdir())"),
        ("code", show + "for name in (\"training_curves\", \"confusion_matrix\", \"threshold_tradeoff\", \"gradcam_grid\"):\n"
                        "    display(Image(filename=str(cfg.results_path / f\"{name}.png\")))"),
        ("code", "import re\n\nreport = (cfg.results_path / \"evaluation.md\").read_text(encoding=\"utf-8\")\n"
                 "display(Markdown(re.sub(r\"!\\[.*?\\]\\(.*?\\)\", \"\", report)))  # the figures are shown above"),
        ("markdown", "## Download"),
        ("code", ZIP),
        ("markdown", NEXT),
    ]  # fmt: skip
    built = [_cell(kind, source) | {"id": f"cell-{i:02d}"} for i, (kind, source) in enumerate(cells)]
    return {
        "cells": built,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
            "kaggle": {
                "accelerator": "nvidiaTeslaT4",
                "isGpuEnabled": True,
                "isInternetEnabled": True,
                "language": "python",
                "sourceType": "notebook",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


if __name__ == "__main__":
    OUTPUT.write_text(json.dumps(build(), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("wrote", OUTPUT.relative_to(ROOT))
