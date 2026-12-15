import numpy as np
import pytest

from docscan.detect import find_corners_contour, find_corners_hough
from docscan.enhance import enhance
from docscan.geometry import line_intersection, order_points
from docscan.pipeline import scan_image
from docscan.synthetic import make_photo
from docscan.warp import four_point_transform, resolve_aspect

TOL = 12  # pixels, on a 1200x1000 photo


def max_err(found, truth):
    return float(np.linalg.norm(order_points(found) - order_points(truth), axis=1).max())


def test_order_points_any_input_order():
    pts = np.array([[10, 10], [100, 12], [98, 90], [8, 88]], dtype="float32")
    expected = order_points(pts)
    rng = np.random.default_rng(0)
    for _ in range(10):
        assert np.allclose(order_points(pts[rng.permutation(4)]), expected)


def test_line_intersection():
    p = line_intersection((0, 0, 10, 10), (0, 10, 10, 0))
    assert p == pytest.approx((5.0, 5.0))
    assert line_intersection((0, 0, 1, 0), (0, 1, 1, 1)) is None


@pytest.mark.parametrize("kind,seed", [("page", 0), ("id", 1)])
def test_contour_detection(kind, seed):
    photo, truth = make_photo(kind=kind, seed=seed)
    found, _ = find_corners_contour(photo)
    assert found is not None
    assert max_err(found, truth) < TOL


def test_hough_detection():
    photo, truth = make_photo()
    found, _ = find_corners_hough(photo)
    assert found is not None
    assert max_err(found, truth) < 25  # Hough is a little looser


def test_warp_output_is_upright_rectangle():
    photo, truth = make_photo()
    out = four_point_transform(photo, truth)
    h, w = out.shape[:2]
    assert h > w  # portrait page stays portrait


def test_aspect_presets():
    photo, truth = make_photo(kind="id", seed=1)
    out = four_point_transform(photo, truth, resolve_aspect("id"))
    h, w = out.shape[:2]
    assert w / h == pytest.approx(85.6 / 53.98, rel=0.02)


@pytest.mark.parametrize("mode", ["color", "gray", "bw"])
def test_enhance_modes(mode):
    photo, truth = make_photo()
    warped = four_point_transform(photo, truth)
    out = enhance(warped, mode)
    assert out.shape[:2] == warped.shape[:2]
    if mode == "bw":
        assert set(np.unique(out)) <= {0, 255}
        assert (out == 255).mean() > 0.8  # mostly white paper


def test_full_pipeline_and_fallback():
    photo, _ = make_photo()
    res = scan_image(photo)
    assert res.found and res.method in {"contour", "hough"}

    blank = np.full((400, 300, 3), 128, np.uint8)
    res = scan_image(blank)
    assert not res.found and res.method == "fullframe"
