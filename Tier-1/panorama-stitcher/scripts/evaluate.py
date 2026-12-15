"""Measure stitching accuracy on synthetic photo series with exact ground truth.

    python scripts/evaluate.py           # ~2 minutes
    python scripts/evaluate.py --quick   # fewer scenarios

Writes results/evaluation.md and results/evaluation.json.
"""

import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from stitcher import Config, StitchError, Stitcher  # noqa: E402
from stitcher.camera import K_matrix  # noqa: E402
from stitcher.homography import project  # noqa: E402
from stitcher.synthetic import make_scene, make_series  # noqa: E402

PROBE = lambda w, h: np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1], [w / 2, h / 2]], float)


def pair_errors(series, res):
    """Mean corner error (px) of the estimated H_ij vs the true one, for neighbouring photos."""
    w, h = series.size
    pts = PROBE(w, h)
    errs = []
    order = [i for i in series.left_to_right if i in res.used]
    for a, b in zip(order[:-1], order[1:]):
        if res.projection == "planar":
            Hest = np.linalg.inv(res.H_to_ref[a]) @ res.H_to_ref[b]
        else:
            K = K_matrix(res.focal, series.size)
            Hest = K @ res.rotations[a].T @ res.rotations[b] @ np.linalg.inv(K)
        Htrue = series.true_H(a, b)
        errs.append(np.linalg.norm(project(Hest, pts) - project(Htrue, pts), axis=1).mean())
    return errs


def run(name, series, cfg, expect_dropped=()):
    t = time.perf_counter()
    try:
        res = Stitcher(cfg).stitch(series.images)
    except StitchError as e:
        return {"scenario": name, "ok": False, "note": str(e)}
    used_true = [i for i in series.left_to_right if i not in expect_dropped]
    order = [i for i in res.order]
    order_ok = order == used_true or order == used_true[::-1]
    errs = pair_errors(series, res)
    return {
        "scenario": name, "ok": True, "photos": len(series.images), "used": len(res.used),
        "dropped_correctly": sorted(res.dropped) == sorted(expect_dropped),
        "order_ok": bool(order_ok), "projection": res.projection,
        "focal_err_%": 100 * abs(res.focal - series.f) / series.f,
        "corner_err_mean_px": float(np.mean(errs)), "corner_err_max_px": float(np.max(errs)),
        "min_inliers": min(e.inliers for e in res.tree), "seconds": time.perf_counter() - t,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()

    scenes = {s: make_scene(s) for s in (0, 1)}
    base = Config()
    rows = []

    def add(name, series, cfg=base, **kw):
        r = run(name, series, cfg, **kw)
        rows.append(r)
        if r["ok"]:
            print(f"{name:34s} order={'ok' if r['order_ok'] else 'WRONG':5s} proj={r['projection']:11s} "
                  f"f err {r['focal_err_%']:4.1f}%  corner err {r['corner_err_mean_px']:5.2f}px (max {r['corner_err_max_px']:5.2f})  "
                  f"{r['seconds']:.1f}s")
        else:
            print(f"{name:34s} FAILED: {r['note']}")

    sizes = (3, 5) if args.quick else (3, 4, 5, 6, 8)
    for n in sizes:
        for seed in (0, 1):
            add(f"{n} photos, 40% overlap (scene {seed})", make_series(n, 0.4, scene=scenes[seed], seed=seed))
    add("3 photos, narrow FOV (planar)", make_series(3, 0.4, f=1500.0, scene=scenes[0], seed=3))
    if not args.quick:
        for ov in (0.2, 0.3, 0.55):
            add(f"5 photos, {int(ov * 100)}% overlap", make_series(5, ov, scene=scenes[0], seed=4))
        add("5 photos, ORB detector", make_series(5, 0.4, scene=scenes[0], seed=0), replace(base, detector="orb"))
        add("5 photos, from-scratch RANSAC", make_series(5, 0.4, scene=scenes[0], seed=0), replace(base, ransac="numpy"))
        s = make_series(5, 0.4, scene=scenes[0], seed=0)
        odd = make_series(1, 0.4, scene=make_scene(9), seed=7, jitter=False)
        s.images.append(odd.images[0]); s.R.append(odd.R[0])
        add("5 photos + 1 unrelated photo", s, expect_dropped=(5,))

    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    (out / "evaluation.json").write_text(json.dumps(rows, indent=2))
    ok = [r for r in rows if r["ok"]]
    md = ["| Scenario | Order recovered | Projection | Focal error | Corner error mean / max (px) | Weakest link (inliers) | Time |",
          "|---|---|---|---|---|---|---|"]
    for r in rows:
        if not r["ok"]:
            md.append(f"| {r['scenario']} | failed | - | - | - | - | - |")
            continue
        order = "yes" if r["order_ok"] else "NO"
        if r["dropped_correctly"] and r["used"] < r["photos"]:
            order += " (+ outlier rejected)"
        md.append(f"| {r['scenario']} | {order} | {r['projection']} | {r['focal_err_%']:.1f}% | "
                  f"{r['corner_err_mean_px']:.2f} / {r['corner_err_max_px']:.2f} | {r['min_inliers']} | {r['seconds']:.1f}s |")
    md += ["", f"{sum(r['order_ok'] for r in ok)}/{len(rows)} runs recovered the correct order; "
              f"mean corner error {np.mean([r['corner_err_mean_px'] for r in ok]):.2f} px (photos are 960x720)."]
    (out / "evaluation.md").write_text("\n".join(md) + "\n")
    print(md[-1])


if __name__ == "__main__":
    main()
