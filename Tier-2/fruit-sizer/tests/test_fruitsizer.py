import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest

from fruitsizer import CalibrationError, Config, FruitSizer, PROFILES
from fruitsizer.calibrate import _order, find_reference, locate_camera
from fruitsizer.camera import focal_35mm_from_exif, focal_px
from fruitsizer.cli import main as cli_main
from fruitsizer.grade import grade, white_balance
from fruitsizer.measure import bounding_box, height_correction
from fruitsizer.segment import segment
from fruitsizer.synthetic import Scene, make_scene, save_photo
from fruitsizer.viz import annotate, three_step_grid

ROOT = Path(__file__).resolve().parents[1]
CFG = Config()


def measure(img, truth, cfg=None, profile="default", **kw):
    return FruitSizer(cfg, profile).measure(img, focal_35mm=truth.focal_35mm, **kw)


def pairs(res, truth):
    """(true item, measured item) by position."""
    assert len(res.measured) == len(truth.items)
    return [(t, min(res.measured, key=lambda i: np.linalg.norm(i.centre_px - t.centre_px))) for t in truth.items]


def mean_error(res, truth):
    return float(np.mean([e for t, i in pairs(res, truth)
                          for e in (abs(i.size.length_mm / t.length_mm - 1), abs(i.size.width_mm / t.width_mm - 1))]))


# ----------------------------------------------------------- calibration ---
def _card_photo(angle, ppm=4.0):
    img = np.full((900, 1200, 3), 236, np.uint8)
    a = np.radians(angle)
    q = np.array([[-85.6, -53.98], [85.6, -53.98], [85.6, 53.98], [-85.6, 53.98]]) / 2 * ppm
    q = q @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]]) + [600, 450]
    cv2.fillPoly(img, [np.round(q * 16).astype(np.int32)], (150, 78, 38), cv2.LINE_AA, 4)
    return cv2.GaussianBlur(img, (0, 0), 0.7)


@pytest.mark.parametrize("angle", [0, 20, 45, 90, 135])
def test_card_gives_the_scale_at_any_rotation(angle):
    cal = find_reference(_card_photo(angle), "card")
    assert cal.px_per_mm == pytest.approx(4.0, rel=0.01) and cal.consistency > 0.98


def test_shadow_beside_the_card_does_not_stretch_it():
    """As in my fruit photos: a thin shadow strip along one short side."""
    img = _card_photo(0)
    r = int(600 + 85.6 * 2)
    img[345:555, r:r + 6] = 130                               # 1.5 mm wide
    cal = find_reference(img, "card")
    assert np.ptp(cal.polygon[:, 0]) == pytest.approx(85.6 * 4, abs=1.5)
    old = find_reference(img, "card", replace(CFG, card_shadow_mm=0.0))
    assert np.ptp(old.polygon[:, 0]) > 85.6 * 4 + 4


def test_corner_order_is_unique_at_45_degrees():
    q = np.array([[0, -10], [10, 0], [0, 10], [-10, 0]], np.float32)
    assert len(np.unique(_order(q), axis=0)) == 4


@pytest.mark.parametrize("tilt", [0, 10, 15])
def test_homography_maps_the_table_to_millimetres(tilt):
    img, truth = make_scene(Scene(n_items=1, tilt_deg=tilt, seed=4))
    cal = find_reference(img, "card")
    # two points 100 mm apart, next to the card
    centre = np.r_[truth.polygon.mean(axis=0), 1] @ np.linalg.inv(truth.H).T
    centre = centre[:2] / centre[2]
    q = np.c_[np.array([centre - [50, 0], centre + [50, 0]]), np.ones(2)] @ truth.H.T
    d = cal.to_mm(q[:, :2] / q[:, 2:])
    assert np.linalg.norm(d[1] - d[0]) == pytest.approx(100, rel=0.015)
    assert np.allclose(cal.to_px(d), q[:, :2] / q[:, 2:], atol=1e-3)


def test_camera_position_is_recovered_from_the_card():
    img, truth = make_scene(Scene(n_items=1, tilt_deg=12, camera_height=450, seed=3))
    cal = find_reference(img, "card")
    locate_camera(cal, focal_px(26, 1600, 1200), img.shape, "exif")
    assert cal.camera_height_mm == pytest.approx(450, rel=0.05) and cal.tilt_deg == pytest.approx(12, abs=3)


def test_a4_reference():
    img, truth = make_scene(Scene(n_items=2, reference="a4", seed=2))
    res = measure(img, truth, reference="a4")
    assert res.calibration.source == "a4" and mean_error(res, truth) < 0.03


def test_missing_card_and_absurd_scale_raise_clear_errors():
    blank = np.full((600, 800, 3), 235, np.uint8)
    with pytest.raises(CalibrationError, match="CARD"):
        FruitSizer().measure(blank)
    for bad in (900, 0, -3):
        with pytest.raises(CalibrationError, match="px/mm"):
            FruitSizer().measure(blank, px_per_mm=bad)


# ------------------------------------------------------ height correction ---
def test_sphere_below_the_camera_is_corrected_exactly():
    r, D = 37.5, 400.0
    a = np.linspace(0, 2 * np.pi, 720, endpoint=False)
    seen = r / np.sqrt(1 - 2 * r / D)                        # silhouette of the sphere on the table plane
    assert seen / r > 1.10                                   # more than 10 % too large without correction
    out = height_correction(seen * np.c_[np.cos(a), np.sin(a)], 2 * seen, np.zeros(2), D, 1.0)
    assert np.linalg.norm(out, axis=1) == pytest.approx(r, rel=0.002)


def test_sphere_seen_at_an_angle_becomes_round_again():
    r, D, x = 35.0, 450.0, 180.0
    cam, centre = np.array([0, 0, D]), np.array([x, 0, r])
    axis = (centre - cam) / np.linalg.norm(centre - cam)     # rays touching the sphere form a cone around this axis
    half = np.arcsin(r / np.linalg.norm(centre - cam))
    u = np.array([0, 1.0, 0])
    v = np.cross(axis, u)
    a = np.linspace(0, 2 * np.pi, 720, endpoint=False)[:, None]
    rays = np.cos(half) * axis + np.sin(half) * (np.cos(a) * u + np.sin(a) * v)
    seen = (cam + rays * (-D / rays[:, 2:]))[:, :2]
    assert np.ptp(seen[:, 0]) > 1.05 * np.ptp(seen[:, 1])    # stretched away from the camera
    out = height_correction(seen, np.ptp(seen[:, 1]), np.zeros(2), D, 1.0)
    assert np.ptp(out[:, 0]) == pytest.approx(2 * r, rel=0.02) and np.ptp(out[:, 1]) == pytest.approx(2 * r, rel=0.02)


def test_height_correction_is_what_removes_the_error():
    img, truth = make_scene(Scene(seed=1))
    assert mean_error(measure(img, truth, replace(CFG, correct_height=False)), truth) > 0.06
    assert mean_error(measure(img, truth), truth) < 0.03


def test_focal_length_from_exif(tmp_path):
    img = np.zeros((60, 80, 3), np.uint8)
    save_photo(tmp_path / "a.jpg", img, 24)
    save_photo(tmp_path / "b.jpg", img)
    assert focal_35mm_from_exif(tmp_path / "a.jpg") == 24
    assert focal_35mm_from_exif(tmp_path / "b.jpg") is None and focal_35mm_from_exif(tmp_path / "missing.jpg") is None


# ----------------------------------------------------------- segmentation ---
def test_shadow_is_not_produce():
    img = np.full((600, 800, 3), (225, 230, 232), np.uint8)
    cv2.circle(img, (440, 330), 90, (120, 123, 124), -1, cv2.LINE_AA)       # shadow: same hue, darker
    cv2.circle(img, (400, 300), 90, (40, 45, 200), -1, cv2.LINE_AA)
    mask, *_ = segment(img, 2.5, CFG)
    assert cv2.countNonZero(mask) == pytest.approx(np.pi * 90 ** 2, rel=0.05)


def test_paper_tinted_by_a_bright_fruit_is_not_produce():
    """A yellow apple throws a yellow glow on the white paper next to it."""
    img = np.full((600, 800, 3), (205, 208, 210), np.uint8)
    cv2.circle(img, (390, 300), 100, (160, 203, 212), -1, cv2.LINE_AA)        # glow, 4 mm wide on the left
    cv2.circle(img, (400, 300), 100, (10, 185, 205), -1, cv2.LINE_AA)
    without, *_ = segment(img, 2.5, replace(CFG, edge_band_mm=0))
    mask, *_ = segment(img, 2.5, CFG)
    assert (without[300] > 0).sum() >= 209                    # glow measured as fruit (the circle is 201 px wide)
    assert (mask[300] > 0).sum() == pytest.approx(201, abs=4)


def test_nearly_round_item_keeps_its_direction():
    a = np.linspace(0, 2 * np.pi, 400, endpoint=False)
    rng = np.random.default_rng(0)
    for _ in range(20):
        r = 1 + rng.normal(0, 0.003, len(a))                  # ragged edge
        length, width, axis = bounding_box(np.c_[38 * r * np.cos(a), 35.5 * r * np.sin(a)])
        assert (length, width) == pytest.approx((76, 71), abs=1.2) and abs(axis[0]) > 0.95


def test_empty_table_gives_no_items():
    img, truth = make_scene(Scene(n_items=0, seed=6))
    assert measure(img, truth).items == []


def test_stem_does_not_add_to_the_length():
    with_stem, truth = make_scene(Scene(kinds=("mango",), n_items=3, seed=8))
    without, _ = make_scene(Scene(kinds=("mango",), n_items=3, seed=8, stems=False))
    a, b = pairs(measure(with_stem, truth), truth), pairs(measure(without, truth), truth)
    for (_, i), (_, j) in zip(a, b):
        assert i.size.length_mm == pytest.approx(j.size.length_mm, abs=1.5)


def test_grabcut_agrees_with_otsu_on_a_clean_photo():
    img, truth = make_scene(Scene(n_items=2, seed=3))
    assert mean_error(measure(img, truth, replace(CFG, method="grabcut")), truth) < 0.04


# --------------------------------------------------------------- ripeness ---
def _flat_grade(*colours_hsv, profile="default"):
    hsv = np.zeros((200, 200, 3), np.uint8)
    for band, c in zip(np.array_split(np.arange(200), len(colours_hsv)), colours_hsv):
        hsv[band] = c
    return grade(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), np.full((200, 200), 255, np.uint8), 200, PROFILES[profile], CFG)


GREEN, YELLOW, ORANGE, RED, BROWN = (55, 180, 170), (27, 200, 220), (15, 220, 220), (2, 210, 200), (10, 120, 50)


def test_grades_from_hsv():
    assert _flat_grade(GREEN).label == "unripe"
    assert _flat_grade(RED).label == "ripe" and _flat_grade((176, 210, 200)).label == "ripe"    # red wraps around hue 0
    assert _flat_grade(ORANGE).label == "ripe"
    assert _flat_grade(GREEN, RED).label == "half-ripe"
    assert _flat_grade(RED, BROWN, RED).label == "overripe"
    assert _flat_grade((0, 0, 240)).label == "n/a"                                             # no colour at all


def test_yellow_is_ripe_only_with_the_banana_profile():
    assert _flat_grade(YELLOW).label == "half-ripe"
    assert _flat_grade(YELLOW, profile="yellow").label == "ripe"
    assert _flat_grade(GREEN, profile="none").label == "n/a"


def test_white_balance_uses_paper_but_not_wood():
    img = np.full((50, 50, 3), 100, np.uint8)
    paper = np.full((50, 50, 3), (180, 215, 235), np.float32)
    out = white_balance(img, paper, CFG)[0, 0].astype(int)
    assert out[0] > 100 > out[2]                                                               # warm cast removed
    assert (white_balance(img, np.full((50, 50, 3), (84, 128, 172), np.float32), CFG) == img).all()


# ------------------------------------------------------------- end to end ---
@pytest.mark.parametrize("kw, profile", [
    (dict(), "default"),
    (dict(kinds=("banana", "lemon", "pear")), "yellow"),
    (dict(background="dark"), "default"),
    (dict(background="wood"), "default"),
    (dict(tilt_deg=10), "default"),
    (dict(brightness=0.6, cast=(0.80, 0.93, 1.08)), "default"),
])
def test_size_and_grade(kw, profile):
    img, truth = make_scene(Scene(seed=21, **kw))
    res = measure(img, truth, profile=profile)
    assert mean_error(res, truth) < 0.04
    assert sum(i.grade.label == t.grade for t, i in pairs(res, truth)) >= len(truth.items) - 1


def test_item_cut_by_the_border_is_not_measured():
    img, truth = make_scene(Scene(n_items=3, seed=5, reference="none"))
    t = min(truth.items, key=lambda t: t.centre_px[0])
    cut = img[:, int(t.centre_px[0]):]                        # slice through the leftmost fruit
    res = FruitSizer().measure(cut, px_per_mm=2.4)
    assert len(res.items) == 3 and len(res.measured) == 2
    assert [i.grade.label for i in res.items if not i.measured] == ["n/a"]


def test_result_does_not_depend_on_photo_resolution():
    img, truth = make_scene(Scene(seed=1, n_items=2))
    a = measure(img, truth)
    b = measure(cv2.resize(img, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC), truth)
    for i, j in zip(a.items, b.items):
        assert i.size.length_mm == pytest.approx(j.size.length_mm, rel=0.01)


def test_outputs_have_the_expected_shape():
    img, truth = make_scene(Scene(n_items=2, seed=2))
    res = measure(img, truth)
    out = annotate(res)
    assert out.shape[1] == img.shape[1] and out.shape[0] > img.shape[0]
    assert three_step_grid(res).shape[1] > 2400


def test_cli(tmp_path):
    img, truth = make_scene(Scene(n_items=2, seed=2))
    photo = tmp_path / "p.jpg"
    save_photo(photo, img, 26)
    out, js, gr = tmp_path / "o/a.jpg", tmp_path / "o/r.json", tmp_path / "o/g.jpg"
    assert cli_main([str(photo), "-o", str(out), "--json", str(js), "--grid", str(gr)]) == 0
    data = json.loads(js.read_text())
    assert out.exists() and gr.exists() and len(data["items"]) == 2
    assert data["calibration"]["focal_length_from"] == "exif" and data["calibration"]["camera_height_cm"] == pytest.approx(50, abs=2)
    assert cli_main([str(photo), "-o", str(out), "--camera-height", "50", "--produce", "none", "--json", str(js)]) == 0
    assert all(i["grade"] == "n/a" for i in json.loads(js.read_text())["items"])
    assert cli_main([str(tmp_path / "nope.jpg")]) == 2
    cv2.imwrite(str(tmp_path / "blank.jpg"), np.full((600, 800, 3), 235, np.uint8))
    assert cli_main([str(tmp_path / "blank.jpg"), "-o", str(out)]) == 1


def test_evaluate_real_script(tmp_path):
    img, truth = make_scene(Scene(n_items=2, seed=2))
    save_photo(tmp_path / "p.jpg", img, 26)
    res = measure(cv2.imread(str(tmp_path / "p.jpg")), truth)
    t = dict((id(i), t) for t, i in pairs(res, truth))
    lines = ["photo,item,length_cm,width_cm,grade,produce"]
    lines += [f"p.jpg,{k},{t[id(i)].length_mm / 10:.2f},{t[id(i)].width_mm / 10:.2f},,default" for k, i in enumerate(res.items, 1)]
    (tmp_path / "m.csv").write_text("\n".join(lines))
    subprocess.run([sys.executable, str(ROOT / "scripts/evaluate_real.py"), str(tmp_path / "m.csv"), "-o", str(tmp_path / "r.md")], check=True)
    assert "2 items in 1 photos" in (tmp_path / "r.md").read_text(encoding="utf-8")


# --------------------------------------------------------------- real photo ---
@pytest.mark.parametrize("name", ["real_coins_card_01.jpg", "real_coins_card_02.jpg"])
def test_real_photo_with_objects_of_known_size(name):
    """The two brass coins (18 and 23 mm) in real phone photos; flat objects, so height_ratio is small."""
    res = FruitSizer(replace(CFG, height_ratio=0.07)).measure(cv2.imread(str(ROOT / "data/samples" / name)))
    d = sorted((i.size.length_mm + i.size.width_mm) / 2 for i in res.measured)
    assert d == pytest.approx([18, 23], abs=1.7)


@pytest.mark.parametrize("name, profile, size, label", [
    ("real_fruit_01.jpg", "yellow", (7.5, 6.8), "ripe"),
    ("real_fruit_02.jpg", "default", (7.9, 7.7), "ripe"),
    ("real_fruit_03.jpg", "yellow", (16.2, 6.7), "overripe"),
])
def test_my_fruit_photos_stay_the_same(name, profile, size, label):
    """Guards against regressions. The sizes are earlier results of this program, not ruler measurements."""
    res = FruitSizer(profile=profile).measure(cv2.imread(str(ROOT / "data/samples" / name)), focal_35mm=26)
    assert res.calibration.consistency > 0.99                 # long and short side of the card agree
    assert len(res.items) == 1 and res.items[0].grade.label == label
    assert (res.items[0].length_cm, res.items[0].width_cm) == pytest.approx(size, abs=0.15)
