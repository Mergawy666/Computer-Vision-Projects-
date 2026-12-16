"""Regenerate notebooks/train_and_eval_kaggle.ipynb from the package source."""

from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

ROOT = Path(__file__).resolve().parents[1]
MODULES = {
    "config": "Configuration: classes, dataset layout and every tunable value.",
    "segment": "Classical OpenCV preprocessing, segmentation and dot grouping.",
    "model": "The CNN, the ResNet18 variant and checkpoints.",
    "data": "AHCD loading (CSV or PNG) and writer-block bookkeeping.",
    "train": "Training loop with GPU-side augmentation.",
    "compose": "Text lines with ground truth, composed from AHCD letters.",
    "evaluate": "Metrics, segmentation benchmark and report.",
    "plots": "Figures.",
    "pipeline": "The complete experiment.",
}

INTRO = """# Arabic OCR: classical segmentation + CNN on AHCD

Repository: https://github.com/Mergawy666/arabic-ocr-classifier

**Before running**

1. *Add Input*, search **Arabic Handwritten Characters Dataset** (`mloey1/ahcd1`).
2. *Session options, Accelerator*: **GPU T4 x2** (one GPU is used). Avoid P100: recent PyTorch
   builds may not support it, in which case the notebook falls back to the slower CPU.
3. *Run All*. Internet access is not needed.

The notebook is self-contained: the next cells write the `arabicocr` package to disk, exactly as it
is in the repository. Results are collected in `/kaggle/working/arabic_ocr_outputs.zip`."""

SETUP = """import os, sys
from pathlib import Path

ON_KAGGLE = Path("/kaggle/working").is_dir()
WORK = Path("/kaggle/working") if ON_KAGGLE else Path.cwd()
DATA = Path(os.environ.get("AHCD_DIR", "/kaggle/input"))
os.chdir(WORK)
Path("arabicocr").mkdir(exist_ok=True)
Path("arabicocr/__init__.py").write_text("")
sys.path.insert(0, str(WORK))"""

LOAD = """%matplotlib inline
import cv2, matplotlib.pyplot as plt, numpy as np, torch
from IPython.display import FileLink, Image, Markdown, display

from arabicocr.config import LETTERS, TRAIN
from arabicocr.data import load_ahcd, to_tiles
from arabicocr.model import pick_device

data = load_ahcd(DATA)
device = pick_device()
print("source:", data.source, "| train", data.x_train.shape, "| test", data.x_test.shape)
print("device:", torch.cuda.get_device_name() if device.type == "cuda" else "CPU (slow: use a GPU)")

fig, axes = plt.subplots(2, 14, figsize=(14, 2.6))
for k, ax in enumerate(axes.flat):
    ax.imshow(data.x_train[np.flatnonzero(data.y_train == k)[0]], cmap="gray")
    ax.set_title(LETTERS[k])
    ax.axis("off")
plt.show()"""

STAGES = """from arabicocr.compose import random_line
from arabicocr.segment import segment_image

line = random_line(data.x_test, data.y_test, np.random.default_rng(4), gap=0.0)
stages = segment_image(line.image)
fig, axes = plt.subplots(4, 1, figsize=(11, 10))
axes[0].imshow(stages.gray, cmap="gray"); axes[0].set_title("1. grayscale page with uneven light")
axes[1].imshow(stages.ink, cmap="gray"); axes[1].set_title("2. ink map after illumination flattening")
axes[2].imshow(stages.binary, cmap="gray"); axes[2].set_title("3. Gaussian blur, Otsu, closing")
axes[3].fill_between(range(stages.binary.shape[1]), (stages.binary > 0).sum(0), color="#257de0")
axes[3].set_xlim(0, stages.binary.shape[1]); axes[3].set_title("4. vertical projection profile")
for ax in axes[:3]:
    ax.axis("off")
plt.tight_layout(); plt.show()
print("truth, right to left:", " ".join(LETTERS[k] for k in line.labels))
print("letters found:", len(stages.glyphs), "| marks per letter:", [g.n_marks for g in stages.glyphs])"""

TRAIN_CELL = """from dataclasses import replace
from arabicocr.pipeline import run_experiment

# WRITER_FOLDS: extra trainings that test only on writers never seen in training (0 to 5).
WRITER_FOLDS = int(os.environ.get("WRITER_FOLDS", 5 if device.type == "cuda" else 0))
cfg = replace(TRAIN, epochs=int(os.environ.get("EPOCHS", TRAIN.epochs)))
metrics = run_experiment(DATA, "results", "models/ahcd_cnn.pt", cfg, writer_folds_run=WRITER_FOLDS)"""

SHOW = """for name in ("training_curves", "confusion_matrix_28class",
             "segmentation_benchmark", "segmentation_demo"):
    display(Image(f"results/{name}.png", width=900))
display(Markdown(Path("results/evaluation.md").read_text(encoding="utf-8")))"""

OWN = """# Optional: upload a photo of separated Arabic letters as a Kaggle dataset and set its path.
MY_IMAGE = ""
if MY_IMAGE:
    from arabicocr import plots
    from arabicocr.model import load_checkpoint, predict_proba

    page = segment_image(cv2.imread(MY_IMAGE))
    probs = predict_proba(load_checkpoint("models/ahcd_cnn.pt"), np.array([g.tile for g in page.glyphs]))
    plots.save(plots.annotated_page(page, probs), "results/my_image_annotated.png")
    display(Image("results/my_image_annotated.png", width=900))"""

PACK = """import zipfile

with zipfile.ZipFile("arabic_ocr_outputs.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for path in sorted([*Path("results").glob("*"), Path("models/ahcd_cnn.pt")]):
        z.write(path)
        print(path)
display(FileLink("arabic_ocr_outputs.zip"))"""


def main() -> None:
    cells = [new_markdown_cell(INTRO), new_code_cell(SETUP), new_markdown_cell("## 1. Package source")]
    for name, text in MODULES.items():
        source = (ROOT / "arabicocr" / f"{name}.py").read_text(encoding="utf-8").rstrip()
        cells.append(new_markdown_cell(f"**`{name}.py`** {text}"))
        cells.append(new_code_cell(f"%%writefile arabicocr/{name}.py\n{source}"))
    cells += [
        new_markdown_cell("## 2. Load AHCD\nIf the letters below look rotated or mirrored, stop: the "
                          "CSV files are stored transposed and the loader must undo that."),
        new_code_cell(LOAD),
        new_markdown_cell("## 3. Segmentation, stage by stage"),
        new_code_cell(STAGES),
        new_markdown_cell("## 4. Train and evaluate\nThe first training gives the checkpoint and the "
                          "official test result. The writer-held-out trainings follow."),
        new_code_cell(TRAIN_CELL),
        new_markdown_cell("## 5. Results"),
        new_code_cell(SHOW),
        new_markdown_cell("## 6. Your own image"),
        new_code_cell(OWN),
        new_markdown_cell("## 7. Download\nUse the link, or the *Output* panel after *Save Version*. "
                          "Copy `results/` and `models/` into the repository."),
        new_code_cell(PACK),
    ]  # fmt: skip
    for i, cell in enumerate(cells):
        cell["id"] = f"cell-{i:02d}"
    notebook = new_notebook(cells=cells)
    notebook.metadata = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
        "accelerator": "GPU",
    }
    nbformat.validate(notebook)
    out = ROOT / "notebooks" / "train_and_eval_kaggle.ipynb"
    nbformat.write(notebook, out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
