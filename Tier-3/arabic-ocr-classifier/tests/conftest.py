import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

PEN = 7


class Page:
    """Draws Arabic-style strokes: dark ink on light paper, no fonts needed."""

    def __init__(self, width=900, height=240, paper=235, ink=30):
        self.img = np.full((height, width), paper, np.uint8)
        self.ink = ink

    def curve(self, points):
        pts = np.array(points, np.int32).reshape(-1, 1, 2)
        cv2.polylines(self.img, [pts], False, self.ink, PEN, cv2.LINE_AA)
        return self

    def dots(self, *centres):
        for c in centres:
            cv2.circle(self.img, c, 5, self.ink, -1, cv2.LINE_AA)
        return self

    def bowl(self, x, y=120, dots=0, below=False):
        """beh / teh / theh: an open bowl 80 px wide with dots above or below."""
        t = np.linspace(0, np.pi, 30)
        self.curve(np.stack([x + 40 - 40 * np.cos(t), y + 30 * np.sin(t)], 1))
        dy = 50 if below else -5
        offsets = {0: [], 1: [(0, 0)], 2: [(-10, 0), (10, 0)], 3: [(-11, 0), (11, 0), (0, -16)]}
        return self.dots(*[(x + 40 + dx, y + dy + oy) for dx, oy in offsets[dots]])

    def alef(self, x, y=70):
        return self.curve([(x, y), (x + 2, y + 80)])

    def reh(self, x, y=110, dot=False):
        self.curve([(x + 40, y), (x + 38, y + 25), (x + 20, y + 45), (x, y + 52)])
        return self.dots((x + 34, y - 20)) if dot else self


@pytest.fixture
def page():
    return Page


@pytest.fixture(scope="session")
def fake_ahcd(tmp_path_factory):
    """AHCD-shaped CSV and PNG files: 60 writer blocks x 28 letters, synthetic
    strokes. Returns (csv_dir, image_dir, upright_train, upright_test)."""
    rng = np.random.default_rng(0)
    root = tmp_path_factory.mktemp("ahcd")
    (root / "csv").mkdir()

    def letter(k):
        im = np.zeros((32, 32), np.uint8)
        dx = int(rng.integers(-1, 2))
        if k % 2:
            cv2.ellipse(im, (16 + dx, 17), (5 + k // 4, 7), 0, 0, 180, 255, 2)
        else:
            cv2.line(im, (12 + k // 3 + dx, 6), (12 + dx, 26), 255, 2)
        for d in range(k % 4):
            cv2.circle(im, (8 + 6 * d, 4 if k % 3 else 29), 1, 255, -1)
        return im

    upright = {}
    for split, per_letter, n in (("Train", 8, 13440), ("Test", 2, 3360)):
        y = np.tile(np.repeat(np.arange(28), per_letter), 60)
        base = np.stack([letter(k) for k in y])
        upright[split] = base
        flat = base.transpose(0, 2, 1).reshape(n, 1024)
        pd.DataFrame(flat).to_csv(
            root / "csv" / f"csv{split}Images {n}x1024.csv", header=False, index=False
        )
        pd.DataFrame(y + 1).to_csv(
            root / "csv" / f"csv{split}Label {n}x1.csv", header=False, index=False
        )
        folder = root / "images" / f"{split} Images {n}x32x32" / split.lower()
        folder.mkdir(parents=True)
        for i in range(56):
            cv2.imwrite(str(folder / f"id_{i + 1}_label_{y[i] + 1}.png"), base[i])
    return root / "csv", root / "images", upright["Train"], upright["Test"]
