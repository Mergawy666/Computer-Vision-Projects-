"""The notebook embeds the package, so it must be rebuilt whenever the package changes."""

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _builder():
    spec = importlib.util.spec_from_file_location("build_notebook", ROOT / "scripts" / "build_notebook.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_notebook_matches_package():
    saved = json.loads((ROOT / "notebooks" / "train_and_eval_kaggle.ipynb").read_text(encoding="utf-8"))
    assert saved == _builder().build(), "run: python scripts/build_notebook.py"


def test_notebook_code_cells_compile():
    for cell in _builder().build()["cells"]:
        source = "".join(cell["source"])
        if cell["cell_type"] == "code":
            body = source.split("\n", 1)[1] if source.startswith("%%") else source
            compile(body, "cell", "exec")
