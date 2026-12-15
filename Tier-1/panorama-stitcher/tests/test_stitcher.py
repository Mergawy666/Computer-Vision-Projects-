from dataclasses import replace

import cv2
import numpy as np
import pytest

from stitcher import Config, StitchError, Stitcher
from stitcher.blend import apply_gains, blend, gain_compensation
from stitcher.camera import (CylindricalProjector, PlanarProjector, K_matrix, estimate_focal,
                             nearest_rotation)
from stitcher.cli import main as cli_main
from stitcher.crop import crop, largest_inner_rectangle
from stitcher.features import Features, detect, match
from stitcher.graph import (Edge, choose_reference, is_valid, largest_component, match_all,
                            max_spanning_tree, scaled_thresh, traverse)
from stitcher.homography import dlt, find_homography, project, ransac_homography
from stitcher.synthetic import make_scene, make_series
from stitcher.warp import Patch

CFG = Config()


@pytest.fixture(scope="module")
def scene():
    return make_scene(0)


@pytest.fixture(scope="module")
def series(scene):
    return make_series(5, 0.4, scene=scene, seed=0, shuffle=True)


@pytest.fixture(scope="module")
def result(series):
    return Stitcher(CFG).stitch(series.images)


# ----------------------------------------------------------- homography ---
def _random_H(rng):
    return np.array([[1.1, 0.05, 30], [-0.04, 0.95, -12], [1e-4, -5e-5, 1.0]]) @ np.eye(3)


def test_dlt_recovers_exact_homography():
    rng = np.random.default_rng(0)
    H = _random_H(rng)
    src = rng.uniform(0, 800, (30, 2))
    est = dlt(src, project(H, src))
    assert np.allclose(est, H / H[2, 2], atol=1e-6)


def test_ransac_survives_40_percent_outliers_and_matches_opencv():
    rng = np.random.default_rng(1)
    H = _random_H(rng)
    src = rng.uniform(0, 800, (250, 2))
    dst = project(H, src) + rng.normal(0, 0.4, (250, 2))
    bad = rng.choice(250, 100, replace=False)
    dst[bad] = rng.uniform(0, 800, (100, 2))
    Hn, mask = ransac_homography(src, dst, thresh=3.0, seed=0)
    assert mask.sum() >= 140 and not mask[bad].mean() > 0.1           # found the inliers, rejected the junk
    Ho, _ = find_homography(src, dst, CFG)
    probe = rng.uniform(0, 800, (50, 2))
    assert np.linalg.norm(project(Hn, probe) - project(H, probe), axis=1).max() < 2.0
    assert np.linalg.norm(project(Hn, probe) - project(Ho, probe), axis=1).max() < 2.0


def test_find_homography_needs_four_points():
    H, m = find_homography(np.zeros((3, 2)), np.zeros((3, 2)), CFG)
    assert H is None and not m.any()


# ------------------------------------------------------------- matching ---
def test_neighbouring_photos_match_and_H_is_accurate(series):
    order = series.left_to_right
    a, b = order[0], order[1]
    fa, fb = detect(series.images[a], CFG), detect(series.images[b], CFG)
    ia, ib = match(fb, fa, CFG)
    assert len(ia) > 100
    H, m = find_homography(fa.pts[ib], fb.pts[ia], CFG)                # a -> b
    probe = np.array([[0, 0], [959, 0], [959, 719], [0, 719]], float)
    err = np.linalg.norm(project(H, probe) - project(series.true_H(b, a), probe), axis=1).max()
    assert err < 3.0


def test_stricter_ratio_test_keeps_fewer_matches(series):
    a, b = series.left_to_right[:2]
    fa, fb = detect(series.images[a], CFG), detect(series.images[b], CFG)
    loose = len(match(fa, fb, replace(CFG, ratio=0.9))[0])
    strict = len(match(fa, fb, replace(CFG, ratio=0.6))[0])
    assert strict < loose


def test_pair_acceptance_rule():
    assert is_valid(100, 120, CFG)
    assert not is_valid(8, 20, CFG)            # too few inliers
    assert not is_valid(30, 400, CFG)          # many matches, few inliers -> chance alignment


def test_ransac_threshold_scales_only_for_large_photos():
    f = lambda w, h: Features(np.zeros((0, 2), np.float32), np.zeros((0, 128), np.float32), (w, h))
    assert scaled_thresh(f(960, 720), f(960, 720), CFG) == CFG.ransac_thresh
    assert scaled_thresh(f(1920, 2560), f(1920, 2560), CFG) == pytest.approx(2 * CFG.ransac_thresh)


# ---------------------------------------------------------------- graph ---
def _edge(i, j, tx, inl):
    H = np.array([[1, 0, tx], [0, 1, 0], [0, 0, 1.0]])     # maps j -> i : shift
    return Edge(i, j, H, inl, inl, np.zeros(0, int), np.zeros(0, int), np.zeros(0, bool))


def test_graph_component_tree_reference_and_chain():
    edges = [_edge(0, 1, 100, 500), _edge(1, 2, 100, 400), _edge(0, 2, 200, 15)]     # node 3 is isolated
    assert largest_component(4, edges) == [0, 1, 2]
    tree = max_spanning_tree([0, 1, 2], edges)
    assert {frozenset((e.i, e.j)) for e in tree} == {frozenset((0, 1)), frozenset((1, 2))}
    ref = choose_reference([0, 1, 2], tree)
    assert ref == 1                                                  # centre of the chain
    H, parent, order = traverse(ref, [0, 1, 2], tree)
    # edge(i, j) maps j -> i by +100 px, so photo 2 -> 1 is +100 and photo 0 -> 1 is the inverse (-100)
    assert np.allclose(project(H[2], np.zeros((1, 2))), [[100, 0]])
    assert np.allclose(project(H[0], np.zeros((1, 2))), [[-100, 0]])
    assert parent[0] == 1 and parent[2] == 1


# --------------------------------------------------------------- camera ---
def test_nearest_rotation_is_a_rotation():
    M = np.eye(3) * 1.05 + 0.01 * np.random.default_rng(0).normal(size=(3, 3))
    R = nearest_rotation(M)
    assert np.allclose(R @ R.T, np.eye(3), atol=1e-9) and np.linalg.det(R) == pytest.approx(1.0)


def test_focal_length_estimated_from_homographies(series):
    feats = [detect(im, CFG) for im in series.images]
    edges, _ = match_all(feats, CFG)
    sizes = {i: series.size for i in range(len(series.images))}
    f, resid = estimate_focal(edges, sizes, fallback=960.0)
    assert f == pytest.approx(series.f, rel=0.03)
    assert resid < 0.01


def test_projections_are_invertible():
    sizes = {0: (800, 600), 1: (800, 600)}
    ang = np.radians(35)
    R = {0: np.eye(3), 1: np.array([[np.cos(ang), 0, np.sin(ang)], [0, 1, 0], [-np.sin(ang), 0, np.cos(ang)]])}
    cyl = CylindricalProjector(R, 900.0, sizes, 10_000_000)
    pts = np.array([[10.0, 20.0], [400.0, 300.0], [790.0, 590.0]])
    uv = cyl.forward(1, pts)
    sx, sy, ok = cyl.backward(1, uv[:, 0], uv[:, 1])
    assert ok.all() and np.allclose(np.c_[sx, sy], pts, atol=1e-6)

    H = {0: np.eye(3), 1: np.array([[1, 0, 500.0], [0, 1, 20], [0, 0, 1]])}
    pl = PlanarProjector(H, sizes, 10_000_000)
    uv = pl.forward(1, pts)
    sx, sy, ok = pl.backward(1, uv[:, 0], uv[:, 1])
    assert np.allclose(np.c_[sx, sy], pts, atol=1e-6)


# ------------------------------------------------------------- blending ---
def _patches_with_gains(gains):
    """Two 200 px wide patches that overlap by 100 px, each darkened / brightened by a gain."""
    rng = np.random.default_rng(0)
    base = cv2.GaussianBlur(rng.uniform(80, 180, (200, 200)).astype(np.float32), (0, 0), 6)
    base = np.dstack([base] * 3)
    return [Patch(np.clip(base * g, 0, 255).astype(np.uint8), np.ones((200, 200), bool), 100 * k, 0)
            for k, g in enumerate(gains)]


def test_gain_compensation_equalises_overlaps():
    a, b = _patches_with_gains([0.75, 1.25])               # both shifted by 0/100 px -> 100 px overlap
    ov_a = a.img[:, 100:].astype(float).mean()
    ov_b = b.img[:, :100].astype(float).mean()
    before = abs(ov_a - ov_b)
    apply_gains([a, b], gain_compensation([a, b]))
    after = abs(a.img[:, 100:].astype(float).mean() - b.img[:, :100].astype(float).mean())
    assert after < 0.35 * before


@pytest.mark.parametrize("mode", ["none", "feather", "multiband"])
def test_blenders_cover_canvas_and_stay_in_range(mode):
    left = Patch(np.full((128, 200, 3), (200, 60, 60), np.uint8), np.ones((128, 200), bool), 0, 0)
    right = Patch(np.full((128, 200, 3), (60, 60, 200), np.uint8), np.ones((128, 200), bool), 120, 0)
    out, cov = blend([left, right], (320, 128), mode, bands=4)
    assert out.shape == (128, 320, 3) and out.dtype == np.uint8 and cov.all()
    assert out[:, :60, 0].mean() > 190 and out[:, 260:, 2].mean() > 190
    assert out.min() >= 0


def test_multiband_has_smoother_transition_than_hard_seam():
    left = Patch(np.full((128, 256, 3), 40, np.uint8), np.ones((128, 256), bool), 0, 0)
    right = Patch(np.full((128, 256, 3), 220, np.uint8), np.ones((128, 256), bool), 128, 0)
    none, _ = blend([left, right], (384, 128), "none")
    mb, _ = blend([left, right], (384, 128), "multiband", bands=4)
    step = lambda im: np.abs(np.diff(im[64, :, 0].astype(int))).max()
    assert step(mb) < 0.5 * step(none)


# ------------------------------------------------------------------ crop ---
def test_inner_rectangle_is_fully_valid():
    mask = np.zeros((300, 600), bool)
    yy, xx = np.mgrid[0:300, 0:600]
    mask[(np.abs(yy - 150) < 100 - 0.0004 * (xx - 300) ** 2)] = True      # curved banana shape
    x0, y0, x1, y1 = largest_inner_rectangle(mask)
    assert mask[y0 + 2:y1 - 2, x0 + 2:x1 - 2].mean() > 0.995
    assert (x1 - x0) * (y1 - y0) > 0.5 * mask.sum()
    pano = np.zeros((300, 600, 3), np.uint8)
    cropped, box = crop(pano, mask, "inner")
    assert cropped.shape[0] > 50 and cropped.shape[1] > 300


# ------------------------------------------------------------ end to end ---
def test_end_to_end_five_shuffled_photos(series, result):
    assert result.order == series.left_to_right or result.order == series.left_to_right[::-1]
    assert result.projection == "cylindrical" and not result.dropped
    assert result.pano.shape[1] > 2.5 * series.size[0]
    assert abs(result.focal - series.f) / series.f < 0.03
    # accuracy against the true rotations
    K = K_matrix(result.focal, series.size)
    probe = np.array([[0, 0], [959, 0], [959, 719], [0, 719]], float)
    o = series.left_to_right
    for a, b in zip(o[:-1], o[1:]):
        Hest = K @ result.rotations[a].T @ result.rotations[b] @ np.linalg.inv(K)
        err = np.linalg.norm(project(Hest, probe) - project(series.true_H(a, b), probe), axis=1).max()
        assert err < 4.0
    assert result.kept_fraction > 0.7
    assert result.pano.dtype == np.uint8 and result.pano.min() >= 0


def test_unrelated_photo_is_left_out(series):
    other = make_series(1, scene=make_scene(7), seed=5, jitter=False)
    res = Stitcher(CFG).stitch(series.images + other.images)
    assert res.dropped == [5] and len(res.used) == 5
    assert any("left out" in w for w in res.warnings)


def test_narrow_fov_uses_planar_projection(scene):
    ser = make_series(3, 0.4, f=1500.0, scene=scene, seed=3)
    res = Stitcher(CFG).stitch(ser.images)
    assert res.projection == "planar"
    assert res.order == ser.left_to_right or res.order == ser.left_to_right[::-1]


def test_orb_and_from_scratch_ransac_also_work(scene):
    ser = make_series(3, 0.4, scene=scene, seed=0)
    for cfg in (replace(CFG, detector="orb"), replace(CFG, ransac="numpy")):
        res = Stitcher(cfg).stitch(ser.images)
        assert res.order == ser.left_to_right or res.order == ser.left_to_right[::-1]


def test_no_overlap_raises(scene):
    ser = make_series(2, overlap=-1.5, scene=scene, seed=0)
    with pytest.raises(StitchError):
        Stitcher(CFG).stitch(ser.images)


def test_cli_roundtrip(tmp_path, scene):
    ser = make_series(3, 0.4, scene=scene, seed=2)
    for k, im in enumerate(ser.images):
        cv2.imwrite(str(tmp_path / f"p{k}.jpg"), im)
    out = tmp_path / "pano.jpg"
    assert cli_main([str(tmp_path), "-o", str(out), "--debug", str(tmp_path / "dbg")]) == 0
    assert out.exists() and cv2.imread(str(out)).shape[1] > 1500
    assert (tmp_path / "dbg" / "graph.jpg").exists() and (tmp_path / "dbg" / "seams.jpg").exists()
    assert cli_main([str(tmp_path / "missing.jpg"), str(out)]) == 2
