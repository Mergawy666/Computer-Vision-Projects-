"""Render the synthetic sample photos in data/samples/ (with their true text).

    python scripts/make_samples.py
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from idrectifier.pipeline import write_image  # noqa: E402
from idrectifier.synthetic import make_set  # noqa: E402

OUT = ROOT / "data/samples"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    truth = {}
    for i, s in enumerate(make_set(6, first_seed=1), 1):
        name = f"{s.kind}_{i:02d}_{s.shadow}"
        write_image(OUT / f"{name}.jpg", s.photo, quality=90)
        (OUT / f"{name}.txt").write_text(s.text + "\n", encoding="utf-8")
        truth[name] = {"corners": s.corners.round(2).tolist(), "sun_to_sky_ratio": round(s.sun_ratio, 2)}
        print(f"Saved data/samples/{name}.jpg")
    (OUT / "ground_truth.json").write_text(json.dumps(truth, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
