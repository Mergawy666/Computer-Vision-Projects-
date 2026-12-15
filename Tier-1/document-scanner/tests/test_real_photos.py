"""Regression tests on the real photos in data/samples/real/."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from docscan import config
from docscan.detect import find_corners_contour
from docscan.enhance import remove_specks
from docscan.geometry import inset_quad
from docscan.pipeline import scan_image

PHOTOS = Path(__file__).resolve().parents[1] / "data/samples/real"

# Paper corners read by eye from enlarged crops (TL, TR, BR, BL), about +-2 px.
TRUTH = {
    "real_photo_01": [[991, 824], [2186, 238], [2868, 2425], [1223, 2778]],
    "real_photo_02": [[575, 418], [3731, 482], [3772, 2731], [530, 2722]],
    "real_photo_03": [[1010, 325], [3468, 782], [2820, 2752], [722, 1840]],
    "real_photo_04": [[1089, 1190], [3102, 1121], [3470, 2748], [548, 2614]],
}


@pytest.mark.parametrize("name", sorted(TRUTH))
def test_real_corners(name):
    photo = cv2.imread(str(PHOTOS / f"{name}.jpg"))
    corners, _ = find_corners_contour(photo)
    assert corners is not None
    err = np.linalg.norm(corners - np.array(TRUTH[name]), axis=1)
    assert err.max() < 10  # on a 4000x3000 photo


@pytest.mark.parametrize("name", sorted(TRUTH))
def test_real_scan_has_no_desk_border(name):
    res = scan_image(cv2.imread(str(PHOTOS / f"{name}.jpg")))
    ink = res.final == 0
    d = 8
    frame = np.ones_like(ink)
    frame[d:-d, d:-d] = False
    assert ink[frame].mean() < 0.02


def test_inset_quad_trims_evenly():
    q = np.array([[0, 0], [100, 0], [100, 200], [0, 200]], dtype="float32")
    assert np.allclose(inset_quad(q, 0.0), q)
    assert np.allclose(inset_quad(q, 0.1), [[10, 10], [90, 10], [90, 190], [10, 190]], atol=1e-3)


def test_remove_specks_keeps_real_marks():
    page = np.full((1000, 1000), 255, np.uint8)
    page[100, 100] = 0            # one-pixel speck
    page[500:512, 500:512] = 0    # a dot over a letter
    out = remove_specks(page, config.MIN_SPECK_FRAC)
    assert out[100, 100] == 255
    assert (out[500:512, 500:512] == 0).all()
