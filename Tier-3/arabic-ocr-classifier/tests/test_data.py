import cv2
import numpy as np
import pytest

from arabicocr.config import LETTER_NAMES, LETTERS
from arabicocr.data import load_ahcd, test_blocks, to_tiles, train_blocks, writer_blocks


def test_class_list():
    assert len(LETTERS) == len(LETTER_NAMES) == len(set(LETTERS)) == 28


def test_csv_images_come_out_upright(fake_ahcd):
    csv_dir, _, train, test = fake_ahcd
    data = load_ahcd(csv_dir)
    assert data.source == "csv"
    assert np.array_equal(data.x_train, train) and np.array_equal(data.x_test, test)
    assert data.y_train.min() == 0 and data.y_test.max() == 27
    assert train_blocks(data).max() == test_blocks(data).max() == 59


def test_image_folder_layout(fake_ahcd):
    _, image_dir, train, _ = fake_ahcd
    data = load_ahcd(image_dir)
    assert data.source == "images"
    assert np.array_equal(data.x_train, train[:56])  # numeric, not alphabetic order


def test_unrelated_csv_files_are_ignored(tmp_path):
    (tmp_path / "csvTrainImages 60000x784.csv").write_text(",".join(["0"] * 784) + "\n")
    with pytest.raises(FileNotFoundError, match="AHCD not found"):
        load_ahcd(tmp_path)


def test_writer_blocks_need_dataset_order():
    y = np.tile(np.repeat(np.arange(28), 2), 3)
    assert writer_blocks(y, 2).tolist() == sorted([0, 1, 2] * 56)
    assert writer_blocks(y[::-1], 2) is None


def test_tiles_match_between_dataset_and_segmenter(fake_ahcd):
    """A dataset letter and the same letter found on a page give similar tiles."""
    from arabicocr.segment import segment_image

    letter = np.zeros((32, 32), np.uint8)
    cv2.ellipse(letter, (16, 16), (9, 7), 0, 0, 180, 255, 2, cv2.LINE_AA)
    big = cv2.resize(letter, (128, 128), interpolation=cv2.INTER_CUBIC)
    page = np.full((240, 300), 235, np.uint8)
    page[50:178, 80:208] -= (big * 0.8).astype(np.uint8)
    glyphs = segment_image(page).glyphs
    assert len(glyphs) == 1
    a, b = to_tiles(letter[None])[0].astype(float), glyphs[0].tile.astype(float)
    assert np.corrcoef(a.ravel(), b.ravel())[0, 1] > 0.9
