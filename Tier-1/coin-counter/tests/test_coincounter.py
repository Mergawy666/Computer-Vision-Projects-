import json
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest

from coincounter import CalibrationError, CoinCounter, Config, DEFAULT_TABLE, load_table
from coincounter.calibrate import find_reference
from coincounter.classify import gold_threshold, look_of, score_candidates
from coincounter.cli import main as cli_main
from coincounter.design import SIZE, recognise
from coincounter.detect import Circle, detect_circles, refine
from coincounter.synthetic import Scene, make_scene
from coincounter.viz import annotate

CFG = Config()
MIXED = (1, 1, 1, 0.4)


# ----------------------------------------------------------- coin table ---
def test_default_table_matches_the_documented_sizes():
    sizes = {t.name: (t.value, t.diameter_mm, t.look) for t in DEFAULT_TABLE}
    assert sizes["25 piastres"] == (0.25, 21.0, "silver")
    assert sizes["50 piastres"] == (0.50, 23.0, "gold")
    assert sizes["1 pound"] == (1.00, 25.0, "bimetal")


def test_custom_coin_table(tmp_path):
    f = tmp_path / "t.json"
    f.write_text(json.dumps([{"name": "2 pounds", "value": 2, "diameter_mm": 27.0, "look": "bimetal"}]))
    t = load_table(f)
    assert t[0].value == 2 and t[0].diameter_mm == 27.0
    f.write_text(json.dumps([{"name": "x", "value": 1, "diameter_mm": 20, "look": "purple"}]))
    with pytest.raises(ValueError):
        load_table(f)


# ----------------------------------------------------------- calibration ---
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_card_reference_gives_scale_within_one_percent(seed):
    img, truth = make_scene(Scene(n_coins=10, seed=seed))
    cal = find_reference(img, "card")
    assert cal is not None and cal.source == "card"
    assert cal.px_per_mm == pytest.approx(truth.ppm, rel=0.01)
    assert cal.consistency > 0.98


def test_a4_reference_gives_scale():
    img, truth = make_scene(Scene(n_coins=8, reference="a4", seed=3))
    cal = find_reference(img, "a4")
    assert cal is not None and cal.px_per_mm == pytest.approx(truth.ppm, rel=0.015)


def test_no_reference_found_raises_clear_error():
    blank = np.full((600, 800, 3), 235, np.uint8)
    assert find_reference(blank, "card") is None
    with pytest.raises(CalibrationError):
        CoinCounter().count(blank, "card")


# -------------------------------------------------------------- circles ---
def test_refinement_measures_radius_to_a_fraction_of_a_pixel():
    img = np.full((300, 300, 3), 230, np.uint8)
    cv2.circle(img, (150, 148), 63, (90, 150, 200), -1, cv2.LINE_AA)
    gray = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (0, 0), 1.0)
    c = refine(gray, 146.0, 151.0, 60.0, CFG)         # start deliberately off
    assert c is not None
    assert abs(c.r - 63) < 0.6 and abs(c.x - 150) < 0.6 and abs(c.y - 148) < 0.6


def test_all_coins_in_a_crowded_scene_are_found():
    img, truth = make_scene(Scene(n_coins=25, weights=MIXED, seed=1))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    found = detect_circles(gray, 10.5 * truth.ppm * 0.78, 12.5 * truth.ppm * 1.22, CFG)
    assert len(found) == len([c for c in truth.coins if c.kind])


# ------------------------------------------------------ classification ---
def test_size_alone_cannot_separate_21_23_25_when_the_diameter_is_in_between():
    s = score_candidates(22.0, None, DEFAULT_TABLE, CFG)
    assert s[0] == pytest.approx(s[1])                      # 21 mm and 23 mm equally likely


def test_colour_breaks_the_tie_in_the_right_direction():
    names = [t.name for t in DEFAULT_TABLE]
    gold = score_candidates(22.0, "gold", DEFAULT_TABLE, CFG)
    silver = score_candidates(22.0, "silver", DEFAULT_TABLE, CFG)
    assert names[int(np.argmax(gold))] == "50 piastres"
    assert names[int(np.argmax(silver))] == "25 piastres"
    bi = score_candidates(25.0, "bimetal", DEFAULT_TABLE, CFG)
    assert names[int(np.argmax(bi))] == "1 pound"
    plain = score_candidates(25.0, "gold", DEFAULT_TABLE, CFG)
    assert names[int(np.argmax(plain))] == "50 piastres (2005 issue)"


def test_look_rules():
    assert look_of(-1, 38, 15, CFG) == "bimetal"            # silver ring, gold centre
    assert look_of(40, 38, 15, CFG) == "gold"
    assert look_of(-1, -1, 15, CFG) == "silver"
    thr = gold_threshold(np.array([-1, 40, -1, 39.0]), np.array([-1, 38, 37, 38.0]), CFG)
    assert 5 < thr < 35


# ------------------------------------------------------------ end to end ---
@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_total_is_exact_on_clean_photos(seed):
    img, truth = make_scene(Scene(n_coins=14, weights=MIXED, distractors=2, seed=seed))
    res = CoinCounter().count(img, "card")
    assert res.total == pytest.approx(truth.total)
    assert res.counts.get("unknown", 0) >= 1                # the button is reported, not counted
    assert res.n_coins == len([c for c in truth.coins if c.kind])


def test_colour_check_is_what_separates_pound_from_old_50_piastres():
    img, truth = make_scene(Scene(n_coins=10, weights=(0, 0, 1, 1), seed=21))
    with_colour = CoinCounter(CFG).count(img, "card")
    without = CoinCounter(replace(CFG, use_color=False)).count(img, "card")
    assert with_colour.total == pytest.approx(truth.total)
    assert abs(without.total - truth.total) > 0.4           # both are 25 mm: size alone must guess


def test_dark_background_and_dim_colour_cast():
    for kw in (dict(background="dark"), dict(brightness=0.55, cast=(0.8, 0.93, 1.12))):
        img, truth = make_scene(Scene(n_coins=10, weights=MIXED, seed=2, **kw))
        assert CoinCounter().count(img, "card").total == pytest.approx(truth.total)


def test_manual_scale_works_without_a_reference_object():
    img, truth = make_scene(Scene(n_coins=10, weights=MIXED, reference="none", seed=4))
    res = CoinCounter().count(img, reference="none", px_per_mm=truth.ppm)
    assert res.total == pytest.approx(truth.total) and res.calibration.source == "manual"


def test_coin_cut_off_by_the_border_is_not_counted():
    img, truth = make_scene(Scene(n_coins=6, weights=MIXED, reference="none", seed=1))
    shifted = img[:, 60:]                                    # slice the picture so one coin is cut
    res = CoinCounter().count(shifted, reference="none", px_per_mm=truth.ppm)
    assert all(c.kind is None for c in res.coins if "cut off by the image border" in c.flags)


def test_downscaling_large_photos_keeps_the_answer():
    img, truth = make_scene(Scene(width=2400, height=1800, ppm=9.0, n_coins=10, weights=MIXED, seed=5))
    res = CoinCounter(replace(CFG, max_dim=1600)).count(img, "card")
    assert res.scale < 1 and res.total == pytest.approx(truth.total)


# --------------------------------------------------------------- output ---
def test_annotation_adds_a_summary_strip():
    img, _ = make_scene(Scene(n_coins=8, weights=MIXED, seed=0))
    res = CoinCounter().count(img, "card")
    out = annotate(res)
    assert out.shape[1] == res.image.shape[1] and out.shape[0] > res.image.shape[0]


def test_cli_roundtrip(tmp_path):
    img, truth = make_scene(Scene(n_coins=9, weights=MIXED, seed=6))
    cv2.imwrite(str(tmp_path / "photo.jpg"), img)
    out, js = tmp_path / "o.jpg", tmp_path / "r.json"
    assert cli_main([str(tmp_path / "photo.jpg"), "-o", str(out), "--json", str(js)]) == 0
    data = json.loads(js.read_text())
    assert data["total_egp"] == pytest.approx(truth.total, abs=0.01)      # JPEG round trip tolerated
    assert out.exists() and len(data["coins"]) >= 9
    assert cli_main([str(tmp_path / "missing.jpg")]) == 2
    blank = tmp_path / "blank.jpg"
    cv2.imwrite(str(blank), np.full((500, 700, 3), 230, np.uint8))
    assert cli_main([str(blank)]) == 1                                  # no reference -> clear failure


# --------------------------------------------------------- real photos ---
ROOT = Path(__file__).resolve().parents[1]
EXTENDED = ROOT / "data/coin_tables/egypt_extended.json"
REAL_TRUTH = {"2 piastres (Farouk)": 1, "5 piastres (1972)": 1, "5 piastres (2004)": 1, "10 piastres (1984)": 1,
              "20 piastres (1984)": 1, "25 piastres (1993, holed)": 1, "50 piastres": 1}


def real(name, ppm=None, table=None):
    return CoinCounter(CFG, table or load_table(EXTENDED)).count(cv2.imread(str(ROOT / f"data/samples/{name}.jpg")), px_per_mm=ppm)


@pytest.mark.parametrize("name,ppm", [("real_coins_card_01", None), ("real_coins_card_02", None), ("real_coins_nocard", 5.8)])
def test_real_photos_every_coin_is_recognised(name, ppm):
    res = real(name, ppm)
    assert res.counts == REAL_TRUTH
    assert res.total == pytest.approx(1.17)
    # the bright silver coin is the hard rim: without the outermost-edge retry it measures 17.1 mm on card_01
    farouk = next(c for c in res.coins if c.kind.name == "2 piastres (Farouk)")
    assert farouk.diameter_mm == pytest.approx(19.0, abs=0.6)


def test_same_size_same_colour_coins_are_flagged_when_no_design_is_available():
    table = [replace(t, design="") for t in load_table(EXTENDED)]
    res = real("real_coins_card_01", table=table)
    twins = [c for c in res.coins if c.kind.name in ("5 piastres (1972)", "10 piastres (1984)")]
    assert len(twins) == 2 and all("ambiguous" in c.flags for c in twins)


def test_design_is_recognised_at_any_rotation_and_never_confused():
    table = [t for t in load_table(EXTENDED) if t.design]
    for t in table:
        face = cv2.imread(t.design)
        turned = cv2.warpAffine(face, cv2.getRotationMatrix2D((SIZE / 2, SIZE / 2), 143, 1), (SIZE, SIZE), borderMode=cv2.BORDER_REPLICATE)
        kind, _ = recognise(turned, Circle(SIZE / 2, SIZE / 2, SIZE / 2), table, CFG)
        assert kind == t
    blank = np.full((SIZE, SIZE, 3), 150, np.uint8)
    assert recognise(blank, Circle(SIZE / 2, SIZE / 2, SIZE / 2), table, CFG)[0] is None
