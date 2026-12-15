import csv

import cv2
import numpy as np
import pytest

from lanedet import Config, LaneDetector
from lanedet.config import REAL_DASHCAM
from lanedet.departure import DepartureMonitor, WarningState
from lanedet.lines import (fit_lane, keep_painted, paint_response, plausible_pair,
                           select_line, split_left_right)
from lanedet.roi import roi_mask, roi_rows
from lanedet.synthetic import SCENARIOS, Scene, SyntheticRoad, frames, write_video
from lanedet.tracking import LaneTrack
from lanedet.video import process_video

CFG = Config()
W, H = 960, 540


# ---------------------------------------------------------------- geometry ---
def test_roi_mask_is_trapezoid():
    m = roi_mask((H, W), CFG)
    assert m[int(0.9 * H), W // 2] == 255          # inside, near the bottom
    assert m[int(0.3 * H), W // 2] == 0            # sky is excluded
    assert m[int(0.9 * H), 5] == 0                 # outer corner excluded
    yb, yt = roi_rows((H, W), CFG)
    assert yb > yt


def test_slope_rule_splits_sides_and_drops_horizontals():
    segs = np.array([
        [100, 500, 300, 350],    # slope -0.75, left half  -> LEFT
        [800, 500, 650, 350],    # slope +1.0, right half  -> RIGHT
        [200, 400, 600, 405],    # almost horizontal       -> dropped
        [700, 500, 900, 350],    # negative slope, right side -> dropped (wrong side)
        [480, 500, 480, 300],    # vertical                -> dropped
    ], dtype=np.float32)
    left, right = split_left_right(segs, W, CFG)
    assert len(left) == 1 and left[0][0] == 100
    assert len(right) == 1 and right[0][0] == 800


def test_fit_lane_recovers_a_known_line():
    # points on  x = -0.8*y + 600
    ys = np.array([500.0, 450, 400, 350])
    segs = np.array([[-0.8 * ys[0] + 600, ys[0], -0.8 * ys[1] + 600, ys[1]],
                     [-0.8 * ys[2] + 600, ys[2], -0.8 * ys[3] + 600, ys[3]]], dtype=np.float32)
    lane, ev = fit_lane(segs, 513.0, 345.0, W, CFG)
    assert lane is not None and ev > 0
    assert lane[0] == pytest.approx(-0.8 * 513 + 600, abs=0.5)
    assert lane[1] == pytest.approx(-0.8 * 345 + 600, abs=0.5)


def test_select_line_prefers_inner_line_over_stronger_outer_edge():
    inner = [[520, 500, 580, 400], [530, 500, 590, 400], [525, 490, 575, 406]]   # near the centre
    outer = [[900, 500, 700, 300]] * 3                                              # longer, further out
    segs = np.array(inner + outer, dtype=np.float32)
    kept = select_line(segs, 513.0, W, CFG)
    assert len(kept) == 3 and all(s[0] < 600 for s in kept)

    weak_inner = np.array([[520, 500, 580, 400]] + outer, dtype=np.float32)       # too little evidence
    kept = select_line(weak_inner, 513.0, W, CFG)
    assert all(s[0] > 600 for s in kept)


def test_plausible_pair():
    a, b = np.array([100.0, 400]), np.array([700.0, 520])
    assert plausible_pair(a, b, W, CFG)
    assert not plausible_pair(a, np.array([150.0, 420]), W, CFG)    # lane only 50 px wide
    assert plausible_pair(a, None, W, CFG)


def test_paint_test_keeps_stripes_and_rejects_steps():
    img = np.full((H, W), 80, np.uint8)
    img[:, 600:] = 150                                  # a wide step (road edge)
    cv2.line(img, (200, 520), (350, 340), 230, 8)       # a painted stripe
    th = paint_response(cv2.GaussianBlur(img, (5, 5), 0), CFG)
    stripe = np.array([[200, 520, 350, 340]], np.float32)
    step = np.array([[600, 520, 600, 340]], np.float32)
    assert len(keep_painted(stripe, th, CFG)) == 1
    assert len(keep_painted(step, th, CFG)) == 0


# ---------------------------------------------------------------- tracking ---
def test_track_smooths_holds_and_rejects_outliers():
    tr = LaneTrack(CFG, W)
    tr.update(np.array([100.0, 300.0]))
    tr.update(np.array([110.0, 310.0]))
    assert 100 < tr.x[0] < 110                                     # smoothed, not jumped
    before = tr.x.copy()
    tr.update(np.array([600.0, 700.0]))                            # outlier -> counted as a miss
    assert np.allclose(tr.x, before)
    for _ in range(CFG.max_hold - 1):                              # dashed line: held for a while
        tr.update(None)
    assert tr.valid
    tr.update(None)
    assert not tr.valid                                            # finally dropped


# --------------------------------------------------------------- departure ---
def test_warning_needs_persistence_and_has_hysteresis():
    ws = WarningState(CFG)
    assert not ws.update(0.6) and not ws.update(0.6)               # needs 3 frames
    assert ws.update(0.6)
    assert ws.update(0.42)                                         # between thresholds: stays on
    assert not ws.update(0.2)                                      # clears below the lower threshold


def test_offset_sign_and_metres():
    mon = DepartureMonitor(CFG)
    # lane 600 px wide (3.5 m), centre at 420 while the car is at 480 -> car is 60 px right
    dep = mon.update(np.array([120.0, 400]), np.array([720.0, 520]), W)
    assert dep.offset_m == pytest.approx(60 * 3.5 / 600, abs=1e-3)
    dep = mon.update(np.array([320.0, 400]), np.array([920.0, 520]), W)   # lane centre right of the car
    assert dep.offset_m == pytest.approx(-140 * 3.5 / 600, abs=0.02)


# ----------------------------------------------------- end-to-end synthetic ---
@pytest.mark.parametrize("name", ["day_clear", "day_clutter", "night_clear", "night_glare"])
def test_lane_error_small_on_synthetic_scenarios(name):
    det, errs = LaneDetector(), []
    for i, (img, gt) in enumerate(frames(SCENARIOS[name], 60)):
        r = det.process(img)
        if i < 10:                               # warm-up
            continue
        assert r.left is not None and r.right is not None, f"lanes lost at frame {i}"
        xl, xr = gt.lane_x(r.y_bottom)
        errs.append(max(abs(r.left[0] - xl), abs(r.right[0] - xr)))
    assert np.mean(errs) < 15 and np.max(errs) < 45


def test_night_mode_switches_automatically():
    det = LaneDetector()
    for img, _ in frames(SCENARIOS["day_clear"], 5):
        assert not det.process(img).night
    det.reset()
    for img, _ in frames(SCENARIOS["night_clear"], 5):
        res = det.process(img)
    assert res.night


def test_warning_fires_when_car_drifts_and_not_when_centred():
    calm = Scene(offset_amp=(0.0, 0.0))
    det = LaneDetector()
    assert not any(det.process(img).warning for img, _ in frames(calm, 40))

    drift = Scene(offset_amp=(0.0, 0.0))
    road = SyntheticRoad(drift)
    road.offset_at = lambda t: -0.9                                  # parked 0.9 m left of centre
    det, flagged = LaneDetector(), []
    for i in range(40):
        img, gt = road.render(i)
        r = det.process(img)
        flagged.append((r.warning, r.departure.side))
    assert flagged[-1] == (True, "LEFT")


def test_blank_frame_gives_searching_not_crash():
    res = LaneDetector().process(np.full((H, W, 3), 90, np.uint8))
    assert res.left is None and res.right is None
    assert res.departure.status == "SEARCHING"


# --------------------------------------------------------- real-footage preset ---
def test_real_preset_tracks_dim_yellow_dashes_the_default_misses():
    """Yellow paint on grey asphalt: a weak grayscale step next to a strong white line."""
    h, w = 1080, 1920
    img = np.full((h, w, 3), (88, 84, 84), np.uint8)
    for t0 in (0.15, 0.45, 0.75):                       # yellow dashes along (800,540) -> (500,1037)
        a, b = [(int(800 - 300 * t), int(540 + 497 * t)) for t in (t0, t0 + 0.15)]
        cv2.line(img, a, b, (45, 125, 185), 16, cv2.LINE_AA)
    cv2.line(img, (970, 540), (1470, 1037), (205, 205, 205), 16, cv2.LINE_AA)

    assert LaneDetector().process(img).left is None
    res = LaneDetector(Config(**REAL_DASHCAM)).process(img)
    assert res.left[0] == pytest.approx(500, abs=12)
    assert res.right[0] == pytest.approx(1470, abs=12)


# ------------------------------------------------------------- video + cli ---
def test_process_video_roundtrip(tmp_path):
    src = write_video(tmp_path / "in.mp4", Scene(width=640, height=360), 45)
    out, log = tmp_path / "out.mp4", tmp_path / "log.csv"
    summary = process_video(src, out, csv_path=log, pip=True)
    assert summary["frames"] == 45
    assert summary["tracked_both_lanes_rate"] > 0.9
    assert out.stat().st_size > 1000
    rows = list(csv.DictReader(open(log)))
    assert len(rows) == 45 and "offset_m" in rows[0]


def test_cli_end_to_end(tmp_path):
    from lanedet.cli import main
    src = write_video(tmp_path / "in.mp4", Scene(width=640, height=360), 30)
    assert main([str(src), "-o", str(tmp_path / "o.mp4"), "--explain", str(tmp_path / "audit.jpg")]) == 0
    assert (tmp_path / "o.mp4").exists() and (tmp_path / "audit.jpg").exists()
    assert main([str(src), "--preset", "real", "--roi-preview", "-o", str(tmp_path / "roi.jpg")]) == 0
    assert (tmp_path / "roi.jpg").exists()
    assert main([str(tmp_path / "missing.mp4")]) == 2
