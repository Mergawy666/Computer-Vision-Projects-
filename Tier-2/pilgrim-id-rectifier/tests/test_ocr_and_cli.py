import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from idrectifier import ocr
from idrectifier.cli import main
from idrectifier.metrics import char_accuracy, edit_distance, normalise, word_accuracy
from idrectifier.pipeline import read_image, rectify_image, write_image

SAMPLES = Path(__file__).resolve().parents[1] / "data/samples"
TRUTH = json.loads((SAMPLES / "ground_truth.json").read_text(encoding="utf-8"))

needs_tesseract = pytest.mark.skipif(not ocr.tesseract_available(), reason="Tesseract is not installed")


# --- metrics ----------------------------------------------------------------

def test_edit_distance():
    assert edit_distance("kitten", "sitting") == 3
    assert edit_distance("", "abc") == 3


def test_accuracy_scores():
    assert char_accuracy("ID NO 1234", "id no: 1234") == 1.0
    assert char_accuracy("ABCD", "ABCX") == 0.75
    assert char_accuracy("AB", "completely different text") == 0.0  # floored, never negative
    assert word_accuracy("TAG 12 12", "12 TAG") == pytest.approx(2 / 3)  # repeated words count once each
    assert normalise("  Bag-12 / of\n30 ") == "BAG 12 OF 30"


# --- sample photos ----------------------------------------------------------

@pytest.mark.parametrize("name", sorted(TRUTH))
def test_sample_photo_corners(name):
    res = rectify_image(read_image(SAMPLES / f"{name}.jpg"))
    err = np.linalg.norm(res.corners - np.array(TRUTH[name]["corners"]), axis=1)
    assert err.max() < 8


# --- OCR --------------------------------------------------------------------

@needs_tesseract
@pytest.mark.parametrize("name", ["id_03_band", "tag_04_band"])
def test_enhancement_makes_shadowed_text_readable(name):
    truth = (SAMPLES / f"{name}.txt").read_text(encoding="utf-8")
    res = rectify_image(read_image(SAMPLES / f"{name}.jpg"), ocr=True)
    before = word_accuracy(truth, res.ocr_before.text)
    after = word_accuracy(truth, res.ocr_after.text)
    assert after > 0.8
    assert after > before + 0.3


@needs_tesseract
@pytest.mark.parametrize("turn, expected", [(cv2.ROTATE_90_CLOCKWISE, 270), (cv2.ROTATE_180, 180), (None, 0)])
def test_auto_rotation_finds_upright_text(turn, expected):
    photo = read_image(SAMPLES / "tag_02_diagonal.jpg")
    photo = photo if turn is None else cv2.rotate(photo, turn)
    assert rectify_image(photo, rotation="auto").rotation == expected


def test_pipeline_works_without_tesseract(monkeypatch):
    monkeypatch.setattr(ocr, "tesseract_available", lambda: False)
    res = rectify_image(read_image(SAMPLES / "id_01_diagonal.jpg"), ocr=True, rotation="auto")
    assert res.found and res.rotation == 0
    assert not res.ocr_after.available and res.ocr_after.text == ""


# --- command line -----------------------------------------------------------

def test_cli_batch(tmp_path):
    assert main([str(SAMPLES), "-o", str(tmp_path), "--debug"]) == 0
    assert len(list(tmp_path.glob("*_enhanced.png"))) == len(TRUTH)
    assert (tmp_path / "debug" / "id_01_diagonal_outline.jpg").exists()


def test_cli_without_tesseract_still_writes_images(tmp_path, monkeypatch, caplog):
    monkeypatch.setattr("idrectifier.cli.tesseract_available", lambda: False)
    with caplog.at_level("INFO"):
        assert main([str(SAMPLES / "id_01_diagonal.jpg"), "-o", str(tmp_path / "x.png"), "--ocr"]) == 0
    assert (tmp_path / "x.png").exists() and not (tmp_path / "x.txt").exists()
    assert "OCR skipped" in caplog.text


def test_cli_reports_bad_input(tmp_path):
    assert main([str(tmp_path / "missing.jpg")]) == 2
    assert main([str(tmp_path)]) == 2
    (tmp_path / "broken.jpg").write_bytes(b"not an image")
    assert main([str(tmp_path), "-o", str(tmp_path / "out")]) == 1


def test_image_io_with_non_ascii_path(tmp_path):
    img = np.full((20, 30, 3), 77, np.uint8)
    path = tmp_path / "حاج.png"
    write_image(path, img)
    assert np.array_equal(read_image(path), img)
