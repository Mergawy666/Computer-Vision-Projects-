"""Measure accuracy and robustness on synthetic clips with exact ground truth.

    python scripts/evaluate.py            # 150 frames (5 s) per scenario
    python scripts/evaluate.py --frames 300

Writes results/robustness.md and results/robustness.json.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lanedet import Config, LaneDetector  # noqa: E402
from lanedet.departure import WarningState  # noqa: E402
from lanedet.synthetic import SCENARIOS, frames  # noqa: E402


def evaluate(name, scene, n, cfg=None):
    cfg = cfg or Config()
    det, oracle = LaneDetector(cfg), WarningState(cfg)
    err_l, err_r, err_o, agree = [], [], [], []
    raw_both = trk_both = night = 0
    t_proc = 0.0
    for img, gt in frames(scene, n):
        t0 = time.perf_counter()
        r = det.process(img)
        t_proc += time.perf_counter() - t0

        xl, xr = gt.lane_x(r.y_bottom)
        raw_both += r.left_raw is not None and r.right_raw is not None
        night += r.night
        if r.left is not None and r.right is not None:
            trk_both += 1
            err_l.append(abs(r.left[0] - xl))
            err_r.append(abs(r.right[0] - xr))
            err_o.append(abs(r.offset_m - gt.offset_m))
        agree.append(r.warning == oracle.update(gt.offset_m))   # oracle = same logic on TRUE offsets
    ok = lambda v: float(np.mean(v)) if len(v) else float("nan")
    return {
        "scenario": name, "frames": n,
        "raw_both_lanes_%": 100 * raw_both / n,
        "tracked_both_lanes_%": 100 * trk_both / n,
        "left_lane_err_px": ok(err_l), "right_lane_err_px": ok(err_r),
        "offset_err_m": ok(err_o),
        "warning_agreement_%": 100 * ok(agree),
        "night_mode_%": 100 * night / n,
        "detector_ms_per_frame": 1000 * t_proc / n,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=150)
    args = ap.parse_args()

    rows = []
    for name, scene in SCENARIOS.items():
        row = evaluate(name, scene, args.frames)
        rows.append(row)
        print(f"{name:18s} tracked {row['tracked_both_lanes_%']:5.1f}%  lane err L/R "
              f"{row['left_lane_err_px']:4.1f}/{row['right_lane_err_px']:4.1f}px  offset err {row['offset_err_m']:.3f} m  "
              f"warn agree {row['warning_agreement_%']:5.1f}%  {row['detector_ms_per_frame']:.1f} ms")

    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    (out / "robustness.json").write_text(json.dumps(rows, indent=2))
    day = [r for r in rows if r["scenario"].startswith("day")]
    night = [r for r in rows if r["scenario"].startswith("night")]
    md = ["| Scenario | Both lanes found per frame | Both lanes tracked | Lane error L / R (px @ 960 wide) | Offset error (m) | Warning agrees with oracle |",
          "|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['scenario']} | {r['raw_both_lanes_%']:.0f}% | {r['tracked_both_lanes_%']:.0f}% | "
                  f"{r['left_lane_err_px']:.1f} / {r['right_lane_err_px']:.1f} | {r['offset_err_m']:.3f} | {r['warning_agreement_%']:.0f}% |")
    avg = lambda rs, k: np.nanmean([r[k] for r in rs])
    md += ["", f"Day average: offset error {avg(day, 'offset_err_m'):.3f} m, tracked {avg(day, 'tracked_both_lanes_%'):.0f}%.  "
               f"Night average: offset error {avg(night, 'offset_err_m'):.3f} m, tracked {avg(night, 'tracked_both_lanes_%'):.0f}%."]
    (out / "robustness.md").write_text("\n".join(md) + "\n")
    print("\n".join(md[-1:]))


if __name__ == "__main__":
    main()
