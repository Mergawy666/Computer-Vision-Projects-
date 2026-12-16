import copy
import json

import numpy as np
import pytest
from PIL import Image

from leafclassifier import evaluate
from leafclassifier.cli import main
from leafclassifier.pipeline import RESULT_FILES, package_outputs
from leafclassifier.repo import END, START, import_results, results_block


@pytest.fixture(scope="module")
def results_zip(experiment):
    out = experiment["out"]
    return package_outputs(out / "results", out / "models", out / "bundle.zip")


def test_metrics_match_hand_calculation():
    m = evaluate.compute_metrics(np.array([0, 0, 1, 1]), np.array([0, 1, 1, 1]), 2)
    assert m["accuracy"] == 0.75
    assert m["macro_f1"] == pytest.approx((2 / 3 + 0.8) / 2)
    assert m["confusion"] == [[1, 1], [0, 2]]


def test_results_are_complete(experiment):
    results = experiment["out"] / "results"
    for name in RESULT_FILES:
        assert (results / name).stat().st_size > 500
        if name.endswith(".png"):
            with Image.open(results / name) as image:
                assert min(image.size) > 400


def test_report_verdict_follows_the_numbers(experiment, tmp_path):
    for baseline_f1, cnn_f1, expected in ((0.5, 0.9, "The CNN beats"), (0.9, 0.5, "beats the CNN")):
        run = copy.deepcopy(experiment["run"])
        for name, m in run["metrics"].items():
            m["macro_f1"] = cnn_f1 if name == "CNN" else baseline_f1
        evaluate.write_report(run, tmp_path / "r.md")
        assert expected in (tmp_path / "r.md").read_text()


def test_import_results_updates_readme(results_zip, tmp_path):
    (tmp_path / "README.md").write_text(f"top\n{START}\npending\n{END}\nbottom\n")
    for _ in range(2):  # importing again must not duplicate anything
        import_results(results_zip, tmp_path)
    text = (tmp_path / "README.md").read_text()
    assert text.startswith("top\n") and text.endswith("bottom\n") and "pending" not in text
    assert text.count("baseline_vs_cnn.png") == 1
    assert (tmp_path / "models" / "cnn.pt").is_file()


def test_readme_table_highlights_the_actual_winner(experiment):
    for winner in ("Random Forest", "CNN"):
        run = copy.deepcopy(experiment["run"])
        for name, m in run["metrics"].items():
            m["macro_f1"] = 0.9 if name == winner else 0.5
        bold = [line for line in results_block(run).splitlines() if line.startswith("| **")]
        assert len(bold) == 1 and winner in bold[0]


def test_cli_predict(experiment, splits, tmp_path, capsys):
    model = str(experiment["out"] / "models" / "cnn.pt")
    heatmap = tmp_path / "cam.png"
    args = ["predict", splits.test[0].path, "--model", model, "--gradcam", str(heatmap)]
    assert main([*args, "--json"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["disease"] in splits.classes and 0 < result["confidence"] <= 1
    assert heatmap.is_file()
    assert main(args) == 0
    assert "% confidence)" in capsys.readouterr().out


def test_cli_reports_missing_model(tmp_path, capsys):
    assert main(["predict", "leaf.jpg", "--model", str(tmp_path / "no.pt")]) == 1
    assert "Kaggle notebook" in capsys.readouterr().err


def test_cli_train(dataset, tmp_path):
    args = ["train", "--data", str(dataset), "--out", str(tmp_path), "--no-pretrained"]
    args += ["--epochs", "1", "--image-size", "64", "--workers", "0", "--arch", "resnet18"]
    assert main(args) == 0
    assert all((tmp_path / "results" / name).is_file() for name in RESULT_FILES)
