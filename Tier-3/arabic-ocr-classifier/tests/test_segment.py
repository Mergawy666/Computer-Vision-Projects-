import cv2
import numpy as np
import pytest

from arabicocr.config import GLYPH_BOX
from arabicocr.segment import (
    binarize,
    find_lines,
    ink_map,
    normalize_glyph,
    segment_image,
    stroke_width,
    to_gray,
)


def marks(result):
    return [g.n_marks for g in result.glyphs]


def test_dots_are_grouped_and_letters_read_right_to_left(page):
    p = page().bowl(650, dots=1, below=True).bowl(500, dots=2).bowl(350, dots=3).alef(300).reh(200, dot=True)
    result = segment_image(p.img)
    assert marks(result) == [1, 2, 3, 0, 1]
    centres = [g.bbox[0] + g.bbox[2] / 2 for g in result.glyphs]
    assert centres == sorted(centres, reverse=True)


def test_alef_is_a_letter_not_a_mark(page):
    result = segment_image(page().alef(400).bowl(200).img)
    assert len(result.glyphs) == 2


def test_small_letter_standing_alone_is_kept(page):
    p = page().bowl(600).bowl(450)
    p.curve([(380, 130), (400, 140), (385, 155)])  # about 30 px against 80 px bowls
    assert len(segment_image(p.img).glyphs) == 3


def test_overhanging_tail_components_beat_projection(page):
    # The reh's tail sweeps under the next letter: no empty column between them.
    p = page().reh(400, y=110, dot=True).bowl(335, y=80, dots=2)
    assert marks(segment_image(p.img)) == [1, 2]
    assert len(segment_image(p.img, method="projection").glyphs) == 1


def test_broken_stroke_is_one_letter(page):
    p = page().alef(600).bowl(300).curve([(325, 75), (345, 108)])  # detached bar above
    result = segment_image(p.img)
    assert len(result.glyphs) == 2


@pytest.mark.parametrize("invert", [False, True])
def test_shadow_noise_and_polarity(page, invert):
    p = page().bowl(650, dots=2).alef(560).bowl(400, dots=1, below=True)
    h, w = p.img.shape
    shade = np.tile(np.linspace(0.45, 1.0, w, dtype=np.float32), (h, 1))
    noise = np.random.default_rng(0).normal(0, 4, (h, w))
    img = np.clip(p.img * shade + noise, 0, 255).astype(np.uint8)
    assert marks(segment_image(255 - img if invert else img)) == [2, 0, 1]


@pytest.mark.parametrize("scale", [0.5, 2.0, 3.0])
def test_parameters_scale_with_the_image(page, scale):
    img = page().bowl(650, dots=3).alef(560).bowl(400, dots=1).img
    img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    assert marks(segment_image(img)) == [3, 0, 1]


@pytest.mark.parametrize("invert", [False, True])
def test_polarity_of_a_tight_crowded_crop(page, invert):
    img = page().bowl(300, dots=1).bowl(398, dots=1, below=True).alef(496).img[60:185, 290:508]
    assert marks(segment_image(255 - img if invert else img)) == [0, 1, 1]


def test_lines_keep_their_dots(page):
    top = page(height=200).bowl(600, dots=3).bowl(400, dots=1).img
    bottom = page(height=200).bowl(600, dots=1, below=True).alef(450).img
    result = segment_image(np.vstack([top, bottom]))
    assert [(g.line, g.n_marks) for g in result.glyphs] == [(0, 3), (0, 1), (1, 1), (1, 0)]


def test_blank_and_noisy_pages_have_no_letters():
    assert segment_image(np.full((100, 300), 240, np.uint8)).glyphs == []
    noise = np.random.default_rng(0).normal(200, 5, (200, 400)).clip(0, 255).astype(np.uint8)
    assert segment_image(noise).glyphs == []


def test_cursive_splits_a_joined_word(page):
    # Three teeth on one baseline, one stroke long links between them.
    p = page().curve([(200, 150), (600, 150)])
    for x in (200, 400, 600):
        p.curve([(x, 90), (x, 150)])
    assert len(segment_image(p.img).glyphs) == 1
    assert len(segment_image(p.img, cursive=True).glyphs) == 3


def test_owner_map_covers_exactly_the_ink(page):
    result = segment_image(page().bowl(600, dots=2).alef(500).img)
    assert np.array_equal(result.owner >= 0, result.binary > 0)
    for i, g in enumerate(result.glyphs):
        ys, xs = np.nonzero(result.owner == i)
        assert g.bbox == (xs.min(), ys.min(), np.ptp(xs) + 1, np.ptp(ys) + 1)


def test_normalize_glyph_centres_and_scales():
    ink = np.zeros((200, 90), np.uint8)
    ink[20:150, 30:50] = 200
    tile = normalize_glyph(ink)
    ys, xs = np.nonzero(tile)
    assert tile.shape == (32, 32) and np.ptp(ys) + 1 == GLYPH_BOX
    assert abs((ys.min() + ys.max()) / 2 - 15.5) <= 1 and abs((xs.min() + xs.max()) / 2 - 15.5) <= 1
    assert not normalize_glyph(np.zeros((10, 10), np.uint8)).any()


def test_stroke_width_is_measured(page):
    binary = binarize(ink_map(page().alef(300).bowl(400).img))
    assert 5 <= stroke_width(binary) <= 9


def test_find_lines_on_empty_image():
    assert find_lines(np.zeros((50, 50), np.uint8)) == []


def test_input_formats(page):
    gray = page().bowl(300, dots=1).img
    bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    transparent = np.dstack([np.zeros_like(bgr), 255 - gray])
    for image in (gray, gray[:, :, None], bgr, transparent):
        assert marks(segment_image(image)) == [1]
    with pytest.raises(ValueError):
        to_gray(gray.astype(np.float32))
    with pytest.raises(ValueError):
        segment_image(gray, method="magic")
