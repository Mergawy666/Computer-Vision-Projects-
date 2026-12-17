import cv2
import numpy as np
import pytest

from idrectifier import config
from idrectifier.contrast import clahe_lab, flatten_shading
from idrectifier.detect import find_corners
from idrectifier.geometry import inset_quad, line_intersection, order_points
from idrectifier.metrics import lighting_ratio
from idrectifier.pipeline import enhance, rectify_image
from idrectifier.strip import find_strip
from idrectifier.synthetic import KINDS, SHADOWS, make_scene
from idrectifier.warp import four_point_transform, resolve_aspect
from idrectifier.whitebalance import (apply_gains, estimate_gains, linear_to_srgb, srgb_to_linear,
                                      white_balance)

TOL = 8  # pixels, on a 1600x1200 photo


def max_err(found, truth):
    return float(np.linalg.norm(order_points(found) - order_points(truth), axis=1).max())


def true_card(scene):
    """Rectify with the known corners, so enhancement is tested on its own."""
    card = four_point_transform(scene.photo, inset_quad(scene.corners, config.CROP_INSET))
    return card, cv2.resize(scene.card, card.shape[1::-1], interpolation=cv2.INTER_AREA)


# --- geometry ---------------------------------------------------------------

def test_order_points_any_input_order():
    pts = np.array([[10, 10], [100, 12], [98, 90], [8, 88]], dtype="float32")
    rng = np.random.default_rng(0)
    for _ in range(10):
        assert np.allclose(order_points(pts[rng.permutation(4)]), pts)


def test_order_points_keeps_four_corners_at_45_degrees():
    pts = np.array([[50, 0], [100, 50], [50, 100], [0, 50]], dtype="float32")
    assert len(np.unique(order_points(pts), axis=0)) == 4


def test_line_intersection():
    assert line_intersection((0, 0, 10, 10), (0, 10, 10, 0)) == pytest.approx((5.0, 5.0))
    assert line_intersection((0, 0, 1, 0), (0, 1, 1, 1)) is None


def test_inset_quad_trims_evenly():
    q = np.array([[0, 0], [100, 0], [100, 200], [0, 200]], dtype="float32")
    assert np.allclose(inset_quad(q, 0.0), q)
    assert np.allclose(inset_quad(q, 0.1), [[10, 10], [90, 10], [90, 190], [10, 190]], atol=1e-3)


def test_aspect_presets():
    scene = make_scene("id", seed=1)
    h, w = four_point_transform(scene.photo, scene.corners, resolve_aspect("id")).shape[:2]
    assert w / h == pytest.approx(85.6 / 53.98, rel=0.02)
    assert resolve_aspect("0.5") == 2.0


# --- corner detection -------------------------------------------------------

@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("shadow", SHADOWS)
def test_corners_survive_hard_shadow(kind, shadow):
    scene = make_scene(kind, shadow, seed=3)
    corners, _, _ = find_corners(scene.photo)
    assert corners is not None
    assert max_err(corners, scene.corners) < TOL


def test_hough_detection_alone():
    scene = make_scene("id", "band", seed=3)
    corners, _, used = find_corners(scene.photo, "hough")
    assert used == "hough"
    assert max_err(corners, scene.corners) < TOL


# --- paper strip (tag cut off by the frame) ---------------------------------

def cut_off_tag(angle=8.0):
    """A long striped tag running out of the photo at the top and the bottom."""
    photo = np.full((900, 1200, 3), 38, np.uint8)
    tag = np.full((1400, 420, 3), 235, np.uint8)
    tag[:, :50] = tag[:, -50:] = (20, 200, 110)
    for i in range(12):
        cv2.putText(tag, "BAG 1234", (70, 150 + 100 * i), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (20, 20, 20), 5)
    M = cv2.getRotationMatrix2D((210, 700), angle, 1.0)
    M[:, 2] += (600 - 210, 450 - 700)
    mask = cv2.warpAffine(np.full(tag.shape[:2], 255, np.uint8), M, (1200, 900))
    photo[mask > 127] = cv2.warpAffine(tag, M, (1200, 900))[mask > 127]
    return photo


@pytest.mark.parametrize("angle", [-20, 8, 35])
def test_tag_cut_off_by_the_frame_uses_the_strip(angle):
    res = rectify_image(cut_off_tag(angle))
    assert res.method == "strip" and res.found
    left, top = res.corners[3] - res.corners[0], res.corners[1] - res.corners[0]
    sides = sorted([np.linalg.norm(left), np.linalg.norm(top)])
    assert sides[0] == pytest.approx(420, rel=0.05)  # full width, green edges included
    long = left if np.linalg.norm(left) > np.linalg.norm(top) else top
    tilt = np.degrees(np.arctan2(long[0], long[1]))
    assert abs((tilt - angle + 90) % 180 - 90) < 2
    assert res.rectified.min(axis=(0, 1)).max() < 60  # print is kept
    assert (np.abs(res.rectified.astype(int) - 38).max(axis=2) < 6).mean() < 0.02  # no bag left


def test_strip_never_replaces_a_good_outline():
    for kind in KINDS:
        for shadow in SHADOWS:
            assert rectify_image(make_scene(kind, shadow, seed=3).photo).method != "strip"


def test_strip_returns_none_without_paper():
    assert find_strip(np.full((300, 400, 3), 90, np.uint8)) is None


# --- white balance ----------------------------------------------------------

def test_srgb_round_trip():
    ramp = np.arange(256, dtype=np.uint8).reshape(-1, 1)
    assert np.array_equal(linear_to_srgb(srgb_to_linear(ramp)), ramp)


@pytest.mark.parametrize("method", ["gray-world", "white-patch"])
def test_white_balance_undoes_a_known_cast(method):
    rng = np.random.default_rng(0)
    grey = np.repeat(rng.integers(40, 200, (80, 80, 1), dtype=np.uint8), 3, axis=2)
    cast = np.array([0.55, 1.0, 0.8])  # B, G, R
    tinted = linear_to_srgb(srgb_to_linear(grey) * cast)
    gains = estimate_gains(tinted, method)
    assert gains / gains.min() == pytest.approx(cast.max() / cast, rel=0.03)
    assert np.abs(white_balance(tinted, method).astype(int) - grey).max() <= 3


def test_white_balance_keeps_burnt_out_white():
    white = np.full((4, 4, 3), 255, np.uint8)
    assert (apply_gains(white, np.array([1.8, 1.0, 1.2])) == 255).all()


def test_white_balance_handles_useless_images():
    for level in (0, 255):
        flat = np.full((20, 20, 3), level, np.uint8)
        assert np.array_equal(white_balance(flat), flat)
    with pytest.raises(ValueError):
        estimate_gains(flat, "magic")


# --- contrast ---------------------------------------------------------------

def test_clahe_raises_local_contrast_without_changing_colour():
    # faint stripes (dim print) on a tinted card
    stripes = np.where(np.arange(200) // 5 % 2, 90, 100).astype(np.float32)
    plane = np.tile(stripes, (200, 1))
    img = np.dstack([plane * 0.8, plane, plane * 1.1]).astype(np.uint8)
    out = clahe_lab(img, 4.0, 4)
    lab_in, lab_out = (cv2.cvtColor(i, cv2.COLOR_BGR2LAB).astype(int) for i in (img, out))
    assert lab_out[:, :, 0].std() > 1.3 * lab_in[:, :, 0].std()
    assert abs(lab_out[:, :, 1:].mean(axis=(0, 1)) - lab_in[:, :, 1:].mean(axis=(0, 1))).max() < 2


def test_clahe_can_be_switched_off():
    img = np.random.default_rng(0).integers(0, 255, (40, 60, 3), dtype=np.uint8)
    assert np.array_equal(clahe_lab(img, 0), img)


@pytest.mark.parametrize("shadow", SHADOWS)
def test_shading_correction_evens_out_the_light(shadow):
    # a tag, because the grey photo box of an ID card is itself lightened
    card, reference = true_card(make_scene("tag", shadow, seed=3))
    before = lighting_ratio(card, reference)
    after = lighting_ratio(flatten_shading(card), reference)
    assert before > 3
    assert after < 0.5 * before


def test_shading_correction_keeps_the_coloured_header():
    """The header is dark because of its ink; it must not be bleached."""
    card, reference = true_card(make_scene("id", "diagonal", seed=3))
    h, w = card.shape[:2]
    strip = np.s_[int(0.03 * h):int(0.13 * h), int(0.65 * w):int(0.95 * w)]
    out = enhance(card)
    assert abs(out[strip].mean() - reference[strip].mean()) < 35


# --- whole pipeline ---------------------------------------------------------

@pytest.mark.parametrize("flatten", [True, False])
def test_full_pipeline(flatten):
    scene = make_scene("tag", "diagonal", seed=3)
    res = rectify_image(scene.photo, flatten=flatten)
    assert res.found and res.method in {"contour", "hough"}
    assert res.enhanced.shape == res.rectified.shape == res.balanced.shape
    assert res.enhanced.dtype == np.uint8
    assert res.rectified.shape[0] > res.rectified.shape[1]  # upright tag stays upright


def test_rotation_turns_every_output():
    scene = make_scene("tag", "diagonal", seed=3)
    res = rectify_image(scene.photo, rotation=90)
    assert res.rectified.shape[1] > res.rectified.shape[0]
    assert res.enhanced.shape == res.rectified.shape


def test_blank_image_falls_back_to_full_frame():
    res = rectify_image(np.full((400, 300, 3), 128, np.uint8))
    assert not res.found and res.method == "fullframe"
    assert res.enhanced.shape == (400, 300, 3)


def test_bad_options_are_rejected():
    blank = np.zeros((10, 10, 3), np.uint8)
    with pytest.raises(ValueError):
        rectify_image(blank, method="magic")
    with pytest.raises(ValueError):
        rectify_image(blank, rotation=45)
