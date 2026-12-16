import cv2
import numpy as np
import pytest

from arabicocr import cli, evaluate, plots
from arabicocr.compose import compose_line, edit_distance, match_glyphs, random_line
from arabicocr.data import load_ahcd
from arabicocr.model import build_model, save_checkpoint
from arabicocr.segment import segment_image


def test_confusion_matrix_and_metrics():
    cm = evaluate.confusion_matrix(np.array([1, 1, 2, 3]), np.array([1, 2, 2, 3]))
    assert cm[1, 1] == 1 and cm[1, 2] == 1 and cm.sum() == 4
    stats = evaluate.per_class(cm)
    assert stats["recall"][1] == 0.5 and stats["precision"][2] == 0.5 and stats["f1"][3] == 1
    assert evaluate.dot_family_share(cm) == (1, 1)  # beh read as teh


def test_edit_distance():
    assert edit_distance([1, 2, 3], [1, 3]) == 1
    assert edit_distance([], [4, 5]) == 2
    assert edit_distance([1, 2], [1, 2]) == 0


@pytest.fixture
def bowls():
    """Two 32x32 letters: a bowl with two dots, and an alef."""
    teh, alef = np.zeros((2, 32, 32), np.uint8)
    cv2.ellipse(teh, (16, 16), (10, 7), 0, 0, 180, 255, 2)
    cv2.circle(teh, (13, 12), 1, 255, -1)
    cv2.circle(teh, (20, 12), 1, 255, -1)
    cv2.line(alef, (16, 6), (16, 26), 255, 2)
    return np.stack([teh, alef])


def test_scoring_accepts_good_and_rejects_bad_segmentation(bowls):
    line = compose_line(bowls[[0, 1, 0]], [2, 0, 2], np.random.default_rng(0), degrade=False)
    good = segment_image(line.image)
    assert match_glyphs(line, good) == [0, 1, 2]
    merged = segment_image(line.image)
    merged.owner[merged.owner == 1] = 0  # alef glued to its neighbour
    assert match_glyphs(line, merged) == [-1, -1, 2]
    ungrouped = evaluate.SEGMENTERS["components, no grouping"](line.image)
    assert [m >= 0 for m in match_glyphs(line, ungrouped)] == [False, True, False]


def test_composed_letters_never_touch(bowls):
    line = compose_line(bowls[[0, 1, 0]], [2, 0, 2], np.random.default_rng(1), gap=-0.5)
    for i in range(3):
        mine = cv2.dilate((line.owner == i).astype(np.uint8), np.ones((3, 3)))
        assert not np.any((mine > 0) & (line.owner >= 0) & (line.owner != i))


def test_report_and_figures(bowls, tmp_path):
    cm = np.diag(np.full(28, 5))
    cm[1, 2] = 1
    e2e = dict(lines=1, letters=4, isolated=1, accuracy_on_isolated=1,
               character_error_rate=0, lines_fully_correct=1)  # fmt: skip
    bench = {n: [0.5] * len(evaluate.GAPS) for n in evaluate.SEGMENTERS}
    text = evaluate.report_markdown(cm, bench, e2e, {"Data": "x"}, (60, 60), {"mean": 0.9, "detail": "d"})
    assert "99.29%" in text and "60 of 60" in text and "90.00%" in text
    assert sum(line.startswith("| ") for line in text.splitlines()) == 28 + 1 + 3 + 1
    line = random_line(np.repeat(bowls, 5, 0), np.zeros(10, int), np.random.default_rng(0))
    result = segment_image(line.image)
    probs = np.eye(28)[: len(result.glyphs)]
    for name, fig in {
        "cm": plots.confusion_heatmap(cm),
        "bench": plots.benchmark_plot(bench, evaluate.GAPS),
        "page": plots.annotated_page(result, probs),
        "empty": plots.annotated_page(segment_image(np.full((60, 90), 255, np.uint8))),
    }.items():
        plots.save(fig, tmp_path / f"{name}.png")
        assert (tmp_path / f"{name}.png").stat().st_size > 1000


def test_cli_predict_with_arabic_path(page, tmp_path, capsys):
    image = tmp_path / "صورة.png"
    ok, data = cv2.imencode(".png", page().bowl(600, dots=2).alef(500).img)
    image.write_bytes(data.tobytes())
    save_checkpoint(tmp_path / "m.pt", build_model(), "cnn")
    out = tmp_path / "o.png"
    cli.main(["predict", str(image), "--checkpoint", str(tmp_path / "m.pt"), "--out", str(out)])
    assert "2 letters" in capsys.readouterr().out and out.is_file()


def test_cli_reports_unreadable_files(tmp_path):
    (tmp_path / "x.png").write_text("not an image")
    with pytest.raises(SystemExit, match="not an image"):
        cli.main(["segment", str(tmp_path / "x.png")])
    with pytest.raises(SystemExit, match="cannot read"):
        cli.main(["segment", str(tmp_path / "missing.png")])


def test_segmentation_benchmark_prefers_grouping(fake_ahcd):
    data = load_ahcd(fake_ahcd[0])
    keep = np.isin(data.y_test, [1, 5, 9, 13])  # bowls with one dot
    scores = evaluate.segmentation_benchmark(data.x_test[keep], data.y_test[keep], lines_per_gap=4)
    assert np.mean(scores[evaluate.OURS]) > np.mean(scores["components, no grouping"]) + 0.3
