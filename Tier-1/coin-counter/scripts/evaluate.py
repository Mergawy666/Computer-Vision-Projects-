"""Measure accuracy on synthetic photos with exact ground truth.

    python scripts/evaluate.py             # 12 photos per scenario (~2 minutes)
    python scripts/evaluate.py --n 4       # quicker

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

from coincounter import CalibrationError, CoinCounter, Config  # noqa: E402
from coincounter.synthetic import Scene, make_scene  # noqa: E402


def evaluate(name, scene_kwargs, n, cfg=None, reference="card", manual_ppm=False):
    cfg = cfg or Config()
    tp = fn = fp = cls_ok = 0
    exact = 0
    abs_err, dia_err, times = [], [], []
    failures = 0
    for seed in range(n):
        scene = Scene(seed=seed, **scene_kwargs)
        img, truth = make_scene(scene)
        t = time.perf_counter()
        try:
            res = CoinCounter(cfg).count(img, reference, truth.ppm if manual_ppm else None)
        except CalibrationError:
            failures += 1
            fn += sum(1 for c in truth.coins if c.kind)
            abs_err.append(truth.total)
            continue
        times.append(time.perf_counter() - t)
        dets = [d for d in res.coins if d.kind is not None]
        used = set()
        for tc in (c for c in truth.coins if c.kind):
            best, bd = None, 1e9
            for i, d in enumerate(dets):
                dist = np.hypot(d.x - tc.x, d.y - tc.y)
                if i not in used and dist < bd:
                    best, bd = i, dist
            if best is not None and bd < 0.5 * tc.r:
                used.add(best)
                tp += 1
                d = dets[best]
                cls_ok += abs(d.kind.value - tc.kind.value) < 1e-9      # right VALUE (both 50 PT issues are 0.50)
                dia_err.append(abs(d.diameter_mm - 2 * tc.r / truth.ppm))
            else:
                fn += 1
        fp += len(dets) - len(used)
        err = abs(res.total - truth.total)
        abs_err.append(err)
        exact += err < 1e-6
    return {
        "scenario": name, "photos": n, "total_exact_%": 100 * exact / n,
        "total_abs_err_egp": float(np.mean(abs_err)),
        "recall_%": 100 * tp / max(tp + fn, 1), "precision_%": 100 * tp / max(tp + fp, 1),
        "denomination_acc_%": 100 * cls_ok / max(tp, 1),
        "diameter_mae_mm": float(np.mean(dia_err)) if dia_err else float("nan"),
        "calibration_failures": failures,
        "ms_per_photo": 1000 * float(np.mean(times)) if times else float("nan"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=12)
    args = ap.parse_args()
    n = args.n
    base = Config()
    size_only = replace(base, use_color=False)
    mixed = (1, 1, 1, 0.4)
    scenarios = [
        ("6 coins, plain paper (card reference)", dict(n_coins=6, weights=mixed), base, "card", False),
        ("16 coins", dict(n_coins=16, weights=mixed), base, "card", False),
        ("25 coins (crowded)", dict(n_coins=25, weights=mixed), base, "card", False),
        ("touching coins", dict(n_coins=12, weights=mixed, touching=True), base, "card", False),
        ("same-size confusables: £1 vs 2005 50 PT", dict(n_coins=10, weights=(0, 0, 1, 1)), base, "card", False),
        ("  ... same, SIZE ONLY (colour check off)", dict(n_coins=10, weights=(0, 0, 1, 1)), size_only, "card", False),
        ("camera tilted 3 degrees", dict(n_coins=12, weights=mixed, tilt_deg=3.0), base, "card", False),
        ("camera tilted 8 degrees", dict(n_coins=12, weights=mixed, tilt_deg=8.0), base, "card", False),
        ("dark background", dict(n_coins=12, weights=mixed, background="dark"), base, "card", False),
        ("wood-grain background", dict(n_coins=12, weights=mixed, background="wood"), base, "card", False),
        ("dim + warm colour cast", dict(n_coins=12, weights=mixed, brightness=0.55, cast=(0.80, 0.93, 1.12)), base, "card", False),
        ("heavy sensor noise", dict(n_coins=12, weights=mixed, noise=9.0), base, "card", False),
        ("3 odd objects (button, medal)", dict(n_coins=10, weights=mixed, distractors=3), base, "card", False),
        ("A4 sheet as reference", dict(n_coins=12, weights=mixed, reference="a4"), base, "a4", False),
        ("manual scale (no reference object)", dict(n_coins=12, weights=mixed, reference="none"), base, "card", True),
    ]
    rows = []
    for name, kw, cfg, ref, manual in scenarios:
        r = evaluate(name, kw, n, cfg, ref, manual)
        rows.append(r)
        print(f"{name:46s} exact {r['total_exact_%']:5.1f}%  err {r['total_abs_err_egp']:.3f} EGP  "
              f"recall {r['recall_%']:5.1f}  prec {r['precision_%']:5.1f}  denom {r['denomination_acc_%']:5.1f}  "
              f"dia {r['diameter_mae_mm']:.2f}mm  {r['ms_per_photo']:.0f} ms")

    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    (out / "evaluation.json").write_text(json.dumps(rows, indent=2))
    md = ["| Scenario | Total exactly right | Mean total error (EGP) | Coins found (recall / precision) | Denomination correct | Diameter error (mm) | Time |",
          "|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['scenario']} | {r['total_exact_%']:.0f}% | {r['total_abs_err_egp']:.2f} | "
                  f"{r['recall_%']:.0f}% / {r['precision_%']:.0f}% | {r['denomination_acc_%']:.0f}% | "
                  f"{r['diameter_mae_mm']:.2f} | {r['ms_per_photo']:.0f} ms |")
    (out / "evaluation.md").write_text("\n".join(md) + "\n")


if __name__ == "__main__":
    main()
