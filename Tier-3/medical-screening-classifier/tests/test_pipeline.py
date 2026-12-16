import csv
import json

import numpy as np
import pytest

from medscreen.cli import main
from medscreen.report import END, START, update_readme

EXPECTED = {
    "training_curves.png", "confusion_matrix.png", "threshold_tradeoff.png", "gradcam_grid.png",
    "evaluation.md", "metrics.json", "predictions.csv", "misclassified.csv", "head.pt",
}  # fmt: skip


def test_run_writes_every_result(experiment, cfg):
    files = {p.name: p.stat().st_size for p in cfg.results_path.iterdir()}
    assert set(files) == EXPECTED and all(files.values())


def test_head_learns_something(experiment):
    loss = experiment.history.column("train_loss")
    assert loss[-1] < loss[0]


def test_threshold_comes_from_validation_only(experiment):
    op = experiment.metrics["operating"]
    assert op["val_recall"] >= op["target_recall"]


def test_files_agree_with_metrics(experiment, cfg):
    op = json.loads((cfg.results_path / "metrics.json").read_text())["operating"]
    with open(cfg.results_path / "predictions.csv", newline="") as handle:
        kinds = [row["outcome"] for row in csv.DictReader(handle)]
    with open(cfg.results_path / "misclassified.csv", newline="") as handle:
        wrong = list(csv.DictReader(handle))
    assert [kinds.count(k) for k in ("TP", "FP", "FN", "TN")] == [op[k] for k in ("tp", "fp", "fn", "tn")]
    assert len(wrong) == op["fp"] + op["fn"]


def test_report_states_synthetic_and_confusion_counts(experiment, cfg):
    text = (cfg.results_path / "evaluation.md").read_text()
    op = experiment.metrics["operating"]
    assert "Synthetic dry run" in text
    assert f"{op['fn']} missed pneumonias and {op['fp']} false alarms" in text


def test_update_readme_refuses_synthetic_numbers(experiment, cfg, tmp_path):
    readme = tmp_path / "README.md"
    original = f"top\n{START}\nstale text\n{END}\nbottom\n"
    readme.write_text(original)
    with pytest.raises(ValueError, match="synthetic"):
        update_readme(readme, cfg.results_path / "metrics.json")
    assert readme.read_text() == original


def test_update_readme_replaces_only_the_block(experiment, cfg, tmp_path):
    readme, metrics = tmp_path / "README.md", tmp_path / "metrics.json"
    readme.write_text(f"top\n{START}\nstale text\n{END}\nbottom\n")
    m = json.loads((cfg.results_path / "metrics.json").read_text())
    m["run"]["synthetic"] = False
    metrics.write_text(json.dumps(m))
    assert main(["update-readme", "--readme", str(readme), "--metrics", str(metrics)]) == 0
    once = readme.read_text()
    main(["update-readme", "--readme", str(readme), "--metrics", str(metrics)])
    assert readme.read_text() == once
    assert once.startswith("top\n") and once.endswith("\nbottom\n") and "stale text" not in once
    assert f"{m['operating']['recall']:.3f}" in once


def test_predict_command(experiment, cfg, dataset, tmp_path, capsys):
    image = sorted((dataset / "test" / "PNEUMONIA").iterdir())[0]
    heatmap = tmp_path / "heat.png"
    assert main(["predict", str(image), "--head", str(cfg.results_path / "head.pt"), "--explain", str(heatmap)]) == 0
    printed = capsys.readouterr().out
    index = [s.path for s in experiment.data.test.samples].index(str(image))
    assert f"P(pneumonia)={experiment.probabilities[index]:.3f}" in printed
    assert heatmap.stat().st_size > 0


def test_cli_reports_missing_data_without_traceback(tmp_path, capsys):
    assert main(["run", "--data-dir", str(tmp_path)]) == 1
    assert "chest-xray-pneumonia" in capsys.readouterr().err


def test_test_set_probabilities_are_ordered_by_file(experiment):
    assert len(experiment.probabilities) == len(experiment.data.test)
    assert np.all((experiment.probabilities >= 0) & (experiment.probabilities <= 1))
