"""Measure accuracy on synthetic photos with exact ground truth.

    python scripts/evaluate.py             # 10 photos per scenario (a few minutes)
    python scripts/evaluate.py --n 3       # quicker

Writes results/evaluation.md and results/evaluation.json.
The settings in config.py were chosen on photos with other random seeds than the ones used here.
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

from fruitsizer import CalibrationError, Config, FruitSizer  # noqa: E402
from fruitsizer.synthetic import Scene, make_scene  # noqa: E402

FIRST_SEED = 5000
YELLOW = dict(kinds=("banana", "lemon", "pear"))


def new_stats():
    return dict(true=0, found=0, extra=0, length=[], width=[], graded=0, grade_ok=0, confusion={}, failures=0, ms=[])


def run(stats, cfg, img, truth, profile="default", reference="card", focal="exif", px_per_mm=None):
    stats["true"] += len(truth.items)
    t = time.perf_counter()
    try:
        res = FruitSizer(cfg, profile).measure(img, reference, px_per_mm, truth.focal_35mm if focal == "exif" else None)
    except CalibrationError:
        stats["failures"] += 1
        return
    stats["ms"].append(1000 * (time.perf_counter() - t))
    left = list(res.measured)
    for ti in truth.items:
        if not left:
            break
        it = min(left, key=lambda i: np.linalg.norm(i.centre_px - ti.centre_px))
        if np.linalg.norm(res.calibration.to_mm([it.centre_px]) - res.calibration.to_mm([ti.centre_px])) > 0.6 * ti.width_mm:
            continue
        left = [i for i in left if i is not it]
        stats["found"] += 1
        stats["length"].append((it.size.length_mm - ti.length_mm, ti.length_mm))
        stats["width"].append((it.size.width_mm - ti.width_mm, ti.width_mm))
        if profile != "none":
            stats["graded"] += 1
            stats["grade_ok"] += it.grade.label == ti.grade
            key = (ti.grade, it.grade.label)
            stats["confusion"][key] = stats["confusion"].get(key, 0) + 1
    stats["extra"] += len(left)


def summary(name, s):
    if not s["found"]:
        raise SystemExit(f"nothing measured in scenario: {name}")
    L, W = np.array(s["length"]).reshape(-1, 2), np.array(s["width"]).reshape(-1, 2)
    both = np.vstack([L, W])
    pct = 100 * both[:, 0] / both[:, 1]
    return {
        "scenario": name, "items": s["true"], "recall_%": 100 * s["found"] / max(s["true"], 1), "false_items": s["extra"],
        "length_mae_mm": float(np.abs(L[:, 0]).mean()), "width_mae_mm": float(np.abs(W[:, 0]).mean()),
        "mean_abs_err_%": float(np.abs(pct).mean()), "bias_%": float(pct.mean()), "p95_abs_err_%": float(np.percentile(np.abs(pct), 95)),
        "grade_acc_%": 100 * s["grade_ok"] / s["graded"] if s["graded"] else None,
        "calibration_failures": s["failures"], "ms_per_photo": float(np.mean(s["ms"])),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10, help="photos per scenario")
    ap.add_argument("--seed", type=int, default=FIRST_SEED)
    ap.add_argument("--no-write", action="store_true")
    args = ap.parse_args()
    base = Config()
    all_grades = ("unripe", "half-ripe", "ripe", "overripe")

    scenarios = [
        # name, scene, profile, reference
        ("tomato / orange / mango on white paper", dict(), "default", "card"),
        ("banana / lemon / pear on white paper", YELLOW, "yellow", "card"),
        ("including overripe (brown patches)", dict(grades=all_grades), "default", "card"),
        ("cucumbers (size only)", dict(kinds=("cucumber",), n_items=3), "none", "card"),
        ("dark background", dict(background="dark"), "default", "card"),
        ("including overripe, dark background", dict(background="dark", grades=all_grades), "default", "card"),
        ("wooden table", dict(background="wood"), "default", "card"),
        ("camera tilted 5 degrees", dict(tilt_deg=5), "default", "card"),
        ("camera tilted 15 degrees", dict(tilt_deg=15), "default", "card"),
        ("close up: camera at 35 cm, 2 items", dict(camera_height=350, n_items=2), "default", "card"),
        ("dim light + warm colour cast", dict(brightness=0.6, cast=(0.80, 0.93, 1.08)), "default", "card"),
        ("heavy sensor noise", dict(noise=9.0), "default", "card"),
        ("A4 sheet as reference", dict(reference="a4", n_items=3), "default", "a4"),
        ("no reference, scale given by hand", dict(reference="none"), "default", "manual"),
    ]
    rows, confusion = [], {}
    for name, kw, profile, ref in scenarios:
        s = new_stats()
        for i in range(args.n):
            scene = Scene(seed=args.seed + i, **kw)
            img, truth = make_scene(scene)
            ppm = np.linalg.norm(truth.H[:2, 0]) / truth.H[2, 2] if ref == "manual" else None
            run(s, base, img, truth, profile, "card" if ref == "manual" else ref, px_per_mm=ppm)
        rows.append(summary(name, s))
        for k, v in s["confusion"].items():
            confusion[k] = confusion.get(k, 0) + v
        r = rows[-1]
        print(f"{name:42s} found {r['recall_%']:5.1f}% (+{r['false_items']})  L {r['length_mae_mm']:.2f} mm  W {r['width_mae_mm']:.2f} mm  "
              f"err {r['mean_abs_err_%']:.1f}% (bias {r['bias_%']:+.1f}%)  grade {r['grade_acc_%'] or float('nan'):5.1f}%  {r['ms_per_photo']:.0f} ms", flush=True)

    # what each step adds: the same photos, measured with parts of the pipeline switched off
    plain = replace(base, use_homography=False, correct_height=False)
    variants = [
        ("one px/mm scale from the card", plain, "exif"),
        ("+ homography", replace(base, correct_height=False), "exif"),
        ("+ height correction, focal length assumed (26 mm)", base, "assumed"),
        ("+ focal length from EXIF (**default**)", base, "exif"),
        ("default, outline refined by GrabCut", replace(base, method="grabcut"), "exif"),
    ]
    ablation = []
    for title, kw in (("camera level", dict()), ("camera tilted 10 degrees", dict(tilt_deg=10))):
        stats = [new_stats() for _ in variants]
        for i in range(args.n):
            # these photos come from a 24 mm phone camera, so "assumed 26 mm" is wrong by a realistic amount
            img, truth = make_scene(Scene(seed=args.seed + 500 + i, focal_35mm=24.0, **kw))
            for s, (_, cfg, focal) in zip(stats, variants):
                run(s, cfg, img, truth, "default", focal=focal)
        for s, (name, _, _) in zip(stats, variants):
            ablation.append({"camera": title, **summary(name, s)})
            r = ablation[-1]
            print(f"[{title}] {name:52s} err {r['mean_abs_err_%']:.1f}% (bias {r['bias_%']:+.1f}%, p95 {r['p95_abs_err_%']:.1f}%)  {r['ms_per_photo']:.0f} ms", flush=True)

    if args.no_write:
        return
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    conf = [{"true": a, "graded": b, "count": n} for (a, b), n in sorted(confusion.items())]
    (out / "evaluation.json").write_text(json.dumps({"photos_per_scenario": args.n, "first_seed": args.seed, "scenarios": rows,
                                                     "ablation": ablation, "confusion": conf}, indent=2) + "\n", encoding="utf-8")
    (out / "evaluation.md").write_text(markdown(args.n, rows, ablation, confusion), encoding="utf-8")


def markdown(n, rows, ablation, confusion) -> str:
    md = ["# Evaluation on synthetic photos", "",
          f"{n} photos per scenario, 1600 x 1200 px, camera 50 cm above the table unless stated. Synthetic photos only: real photos will be worse.",
          "", "## Scenarios", "",
          "| Scenario | Items | Found (false) | Length error | Width error | Mean error | Bias | Grade correct |", "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        g = "-" if r["grade_acc_%"] is None else f"{r['grade_acc_%']:.0f}%"
        md.append(f"| {r['scenario']} | {r['items']} | {r['recall_%']:.0f}% ({r['false_items']}) | {r['length_mae_mm']:.1f} mm | {r['width_mae_mm']:.1f} mm | "
                  f"{r['mean_abs_err_%']:.1f}% | {r['bias_%']:+.1f}% | {g} |")
    md += ["", "Errors are mean absolute errors. Bias is the mean signed error: positive = measured too large.",
           "", "## What each step adds", "", "The same photos, with parts of the pipeline switched off (24 mm camera).", "",
           "| Pipeline | Level: mean error | bias | Tilted 10 degrees: mean error | bias |", "|---|---|---|---|---|"]
    half = len(ablation) // 2
    for a, b in zip(ablation[:half], ablation[half:]):
        md.append(f"| {a['scenario']} | {a['mean_abs_err_%']:.1f}% | {a['bias_%']:+.1f}% | {b['mean_abs_err_%']:.1f}% | {b['bias_%']:+.1f}% |")
    labels = ["unripe", "half-ripe", "ripe", "overripe"]
    md += ["", "## Ripeness grades (all scenarios together)", "", "| true \\ graded | " + " | ".join(labels + ["n/a"]) + " |", "|---" * 6 + "|"]
    for a in labels:
        md.append(f"| **{a}** | " + " | ".join(str(confusion.get((a, b), 0)) for b in labels + ["n/a"]) + " |")
    md += ["", "The synthetic colours and the thresholds were designed together, so this table checks the logic. It does not show accuracy on real fruit."]
    return "\n".join(md) + "\n"


if __name__ == "__main__":
    main()
