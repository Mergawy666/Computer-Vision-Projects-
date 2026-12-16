"""The Kaggle notebook embeds the package; it must not drift from it."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_notebook_contains_the_current_package():
    nb = json.loads((ROOT / "notebooks" / "train_and_eval_kaggle.ipynb").read_text(encoding="utf-8"))
    embedded = {}
    for cell in nb["cells"]:
        source = "".join(cell["source"])
        if source.startswith("%%writefile "):
            first, body = source.split("\n", 1)
            embedded[first.split(" ", 1)[1].strip()] = body.strip()
    assert embedded, "no %%writefile cells"
    for name, body in embedded.items():
        current = (ROOT / name).read_text(encoding="utf-8").strip()
        assert body == current, f"{name} changed; run python scripts/build_notebook.py"


def test_notebook_code_cells_compile():
    nb = json.loads((ROOT / "notebooks" / "train_and_eval_kaggle.ipynb").read_text(encoding="utf-8"))
    for cell in nb["cells"]:
        source = "".join(cell["source"]).replace("%matplotlib inline", "")
        if cell["cell_type"] == "code" and not source.startswith("%%"):
            compile(source, "cell", "exec")
