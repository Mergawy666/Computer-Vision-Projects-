#!/usr/bin/env python3
"""Generate the self-contained Kaggle notebook from the package source.

Run after every change in leafclassifier/; a test fails if the two differ.
"""

from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

REPO = Path(__file__).resolve().parents[1]
TARGET = REPO / "notebooks" / "train_and_eval_kaggle.ipynb"
MODULES = {  # embedded in this order
    "__init__": "Package marker.",
    "config": "Every tunable number.",
    "data": "Finds PlantVillage and splits it without leaking near-duplicates.",
    "classical": "Colour histograms, LBP and GLCM texture, KNN and Random Forest.",
    "cnn": "Frozen backbone, trainable head, training loop, checkpoints.",
    "gradcam": "Grad-CAM heatmaps.",
    "evaluate": "Metrics, figures and the written report.",
    "pipeline": "The experiment stages called below.",
    "inference": "Single-photo prediction.",
}

INTRO = """\
# Crop leaf-disease classifier: classical baseline vs transfer learning

Compares **colour histograms + texture features** (KNN, Random Forest) with a **frozen ImageNet
MobileNetV2 and a trained head** on PlantVillage, then packages everything for
[the repository](https://github.com/Mergawy666/crop-leaf-classifier).

**Before running, in the right-hand panel:**
1. **Add Input** and attach a PlantVillage dataset, for example
   [abdallahalidev/plantvillage-dataset](https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset)
   or [emmarex/plantdisease](https://www.kaggle.com/datasets/emmarex/plantdisease).
2. **Accelerator:** GPU T4 x2 (one GPU is used).
3. **Internet:** On, to download the ImageNet weights.

Then **Run All**. The last cell writes `crop-leaf-results.zip` to the Output tab."""

SETTINGS = """\
from pathlib import Path

INPUT_ROOT = Path("/kaggle/input")
WORK_DIR = Path("/kaggle/working")

SETTINGS = dict(
    crop="Tomato",         # "Potato" is a quicker 3-class run
    arch="mobilenet_v2",   # or "resnet18"
    epochs=6,
    max_per_class=800,     # None uses every image
)"""

PREFLIGHT = """\
import sys
sys.path.insert(0, str(WORK_DIR))

import torch
from leafclassifier import cnn, pipeline
from leafclassifier.config import Config
from leafclassifier.data import discover_dataset, make_splits

cfg = Config(**SETTINGS)
device = cnn.pick_device()
print("Device:", torch.cuda.get_device_name(0) if device.type == "cuda"
      else "CPU. Training will be slow: set Accelerator to GPU T4 x2.")

DATA_ROOT, class_files = discover_dataset(INPUT_ROOT, cfg.crop)
print("Dataset:", DATA_ROOT)
splits = make_splits(class_files, cfg)

# Build the model now, so a missing internet connection fails here and not after the baseline.
cnn.seed_everything(cfg.seed)
model = cnn.LeafNet(len(splits.classes), cfg.arch, cfg.pretrained, cfg.hidden_units, cfg.dropout)

print(f"\\n{'class':<42}{'train':>7}{'val':>6}{'test':>6}")
for name, train, val, test in splits.counts():
    print(f"{name:<42}{train:>7}{val:>6}{test:>6}")"""

SAMPLES = """\
import matplotlib.pyplot as plt
from leafclassifier.data import load_rgb

n = len(splits.classes)
fig, axes = plt.subplots((n + 4) // 5, 5, figsize=(14, 3 * ((n + 4) // 5)), squeeze=False)
for ax in axes.flat:
    ax.axis("off")
for label, ax in zip(range(n), axes.flat):
    ax.imshow(load_rgb(next(s.path for s in splits.train if s.label == label)))
    ax.set_title(splits.classes[label], fontsize=9)
plt.tight_layout()
plt.show()"""

RESULTS = """\
from IPython.display import Image, Markdown, display

run = pipeline.write_results(splits, cfg, baseline, deep, device, WORK_DIR / "results")
display(Markdown((WORK_DIR / "results" / "evaluation.md").read_text()))"""

PREDICT = """\
from leafclassifier.inference import LeafPredictor

predictor = LeafPredictor(WORK_DIR / "models" / "cnn.pt")
photo = splits.test[0]
result = predictor.predict(photo.path)
print(f"True: {splits.classes[photo.label]}")
print(f"Predicted: {result['disease']} ({result['confidence']:.1%})")
display(result["gradcam"])"""

PACKAGE = """\
import zipfile

bundle = pipeline.package_outputs(
    WORK_DIR / "results", WORK_DIR / "models", WORK_DIR / "crop-leaf-results.zip"
)
for item in zipfile.ZipFile(bundle).infolist():
    print(f"{item.file_size / 1e6:8.2f} MB  {item.filename}")
print("\\nDownload crop-leaf-results.zip from the Output tab, then in your repository run:")
print("python -m leafclassifier import-results crop-leaf-results.zip")"""


def build() -> nbformat.NotebookNode:
    md, code = new_markdown_cell, new_code_cell
    cells = [md(INTRO), md("## 1. Settings"), code(SETTINGS, metadata={"tags": ["parameters"]})]
    cells += [
        md("## 2. Project code\n\nThese cells write the `leafclassifier` package to disk, so the "
           "notebook needs nothing but the dataset."),
        code('(WORK_DIR / "leafclassifier").mkdir(parents=True, exist_ok=True)'),
    ]
    for name, purpose in MODULES.items():
        source = (REPO / "leafclassifier" / f"{name}.py").read_text(encoding="utf-8")
        cells.append(md(f"**`{name}.py`**: {purpose}"))
        cells.append(code(f"%%writefile {{WORK_DIR}}/leafclassifier/{name}.py\n{source.rstrip()}"))
    cells += [
        md("## 3. Checks, dataset discovery and split"),
        code(PREFLIGHT),
        code(SAMPLES),
        md("## 4. Classical baseline\n\nHSV and RGB histograms, LBP and GLCM statistics. "
           "None of them records *where* on the leaf something appears."),
        code('baseline = pipeline.run_classical(splits, cfg, WORK_DIR / "models")'),
        md("## 5. Transfer learning\n\nThe ImageNet backbone is frozen; only the head is trained. "
           "The epoch with the best validation macro-F1 is kept."),
        code('deep = pipeline.run_cnn(splits, cfg, WORK_DIR / "models", device, model)'),
        md("## 6. Comparison on the test set"),
        code(RESULTS),
        code('display(Image(str(WORK_DIR / "results" / "baseline_vs_cnn.png")))'),
        code('display(Image(str(WORK_DIR / "results" / "confusion_matrix.png")))'),
        md("## 7. Grad-CAM\n\nOne random test leaf per class. Bright areas pushed the model toward "
           "its prediction. Check that they sit on lesions rather than on the background."),
        code('display(Image(str(WORK_DIR / "results" / "gradcam_leaves.png")))'),
        md("## 8. Single-photo inference from the saved model"),
        code(PREDICT),
        md("## 9. Package the results"),
        code(PACKAGE),
    ]
    for i, cell in enumerate(cells):
        cell["id"] = f"cell-{i:02d}"  # stable ids keep diffs small
    return new_notebook(
        cells=cells,
        metadata={
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
            "kaggle": {"accelerator": "nvidiaTeslaT4", "isGpuEnabled": True,
                       "isInternetEnabled": True, "language": "python", "sourceType": "notebook"},
        },
    )


if __name__ == "__main__":
    TARGET.parent.mkdir(exist_ok=True)
    nbformat.write(build(), TARGET)
    print(f"wrote {TARGET.relative_to(REPO)}")
