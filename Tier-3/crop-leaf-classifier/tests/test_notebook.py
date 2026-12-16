import importlib.util
import zipfile
from pathlib import Path

import pytest
from synthetic import make_dataset

nbformat = pytest.importorskip("nbformat")
nbclient = pytest.importorskip("nbclient")
pytest.importorskip("ipykernel")

REPO = Path(__file__).resolve().parents[1]
NOTEBOOK = REPO / "notebooks" / "train_and_eval_kaggle.ipynb"


def test_notebook_is_in_sync_with_package():
    spec = importlib.util.spec_from_file_location("build", REPO / "scripts/build_notebook.py")
    builder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(builder)
    assert nbformat.read(NOTEBOOK, as_version=4).cells == builder.build().cells, (
        "run: python scripts/build_notebook.py"
    )


def test_notebook_runs_top_to_bottom(tmp_path):
    """Execute every cell in a fake Kaggle layout, away from the repository."""
    data, work = tmp_path / "input", tmp_path / "working"
    work.mkdir()
    for variant in ("color", "grayscale"):
        make_dataset(data / "datasets/owner/plantvillage" / variant, per_class=15)

    notebook = nbformat.read(NOTEBOOK, as_version=4)
    index = next(i for i, c in enumerate(notebook.cells) if "parameters" in c.metadata.get("tags", []))
    overrides = f"INPUT_ROOT, WORK_DIR = Path({str(data)!r}), Path({str(work)!r})\n"
    overrides += "SETTINGS |= dict(pretrained=False, epochs=1, image_size=64, num_workers=2,"
    overrides += " frames_per_group=1, rf_trees=20)"
    notebook.cells.insert(index + 1, nbformat.v4.new_code_cell(overrides))
    nbclient.NotebookClient(
        notebook, timeout=300, resources={"metadata": {"path": str(work)}}
    ).execute()

    printed = "".join(o.get("text", "") for c in notebook.cells for o in c.get("outputs", []))
    assert "plantvillage/color" in printed
    with zipfile.ZipFile(work / "crop-leaf-results.zip") as archive:
        assert {
            "results/baseline_vs_cnn.png", "results/confusion_matrix.png",
            "results/gradcam_leaves.png", "results/evaluation.md", "models/cnn.pt",
        } <= set(archive.namelist())
