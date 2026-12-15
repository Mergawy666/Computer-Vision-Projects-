"""Synthetic photo series with exact ground truth.

A 360-degree "desert landmarks" scene is painted procedurally on a cylinder
(pyramids, a skyline, palms, stone walls with carved marks). Overlapping photos
are then rendered as a hand-held pinhole camera would see it - with yaw steps
giving a chosen overlap, small pitch / roll jitter, exposure differences,
vignetting and sensor noise.

Because every view is a pure rotation of one camera, the true homography
between any two photos is  H_ij = K R_i^T R_j K^-1, so the stitcher's output
can be checked against the truth. This is a test rig, not a substitute for
your own photos.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import cv2
import numpy as np


# --------------------------------------------------------------- the scene ---
def _noise(rng, h, w, sigma_px, amp):
    n = cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), sigma_px)
    return n / max(n.std(), 1e-6) * amp


def _paste(img, layer, mask):
    m = (mask > 0)[:, :, None]
    return np.where(m, layer, img)


def make_scene(seed: int = 0, width: int = 7200, height: int = 1600) -> np.ndarray:
    """Cylindrical source image covering 360 degrees (x) and about +-35 degrees (y)."""
    rng = np.random.default_rng(seed)
    W, H = width, height
    horizon = int(H * 0.47)

    # sky
    k = np.linspace(0, 1, H, dtype=np.float32)[:, None, None]
    top, bot = np.array([215, 160, 90], np.float32), np.array([235, 220, 200], np.float32)
    img = np.broadcast_to(top * (1 - k) + bot * k, (H, W, 3)).copy()
    clouds = cv2.resize(_noise(rng, H // 8, W // 8, 6, 1.0), (W, H), interpolation=cv2.INTER_CUBIC)
    img += (np.clip(clouds - 0.6, 0, None) * 60 * (1 - k[:, :, 0]))[:, :, None]

    xs = np.arange(W, dtype=np.float32)
    # distant dunes (periodic in x so the cylinder closes seamlessly)
    for layer, (amp, per, off, col) in enumerate([(26, 5, 0.00, (150, 185, 205)), (38, 7, 0.04, (125, 165, 192)),
                                                   (55, 9, 0.09, (105, 148, 178))]):
        y = horizon + off * H + amp * np.sin(2 * np.pi * per * xs / W + rng.uniform(0, 6)) \
            + 0.4 * amp * np.sin(2 * np.pi * (per * 3 + 1) * xs / W + rng.uniform(0, 6))
        mask = (np.arange(H, dtype=np.float32)[:, None] >= y[None, :]).astype(np.uint8)
        img = _paste(img, np.float32(col) + _noise(rng, H, W, 1.2, 5)[:, :, None], mask)

    # skyline of boxy buildings far away
    x = 0
    while x < W:
        bw, bh = int(rng.integers(40, 130)), int(rng.integers(30, 150))
        if rng.random() < 0.35:
            tone = rng.uniform(0.75, 1.1)
            col = tuple(int(c * tone) for c in (150, 185, 205))
            y0 = horizon - bh
            cv2.rectangle(img, (x, y0), (x + bw, horizon + 20), col, -1)
            for wy in range(y0 + 8, horizon, 14):
                for wx in range(x + 6, x + bw - 6, 12):
                    if rng.random() < 0.7:
                        cv2.rectangle(img, (wx, wy), (wx + 5, wy + 7), (90, 80, 70), -1)
        x += bw + int(rng.integers(0, 120))

    # pyramids with brick courses
    base_y = horizon + int(0.08 * H)
    centres = np.sort(rng.uniform(0.05 * W, 0.95 * W, 16))
    for xc in centres:
        b, hgt = rng.uniform(140, 300), rng.uniform(110, 230)
        for face, (p, col) in enumerate([
                (((xc - b, base_y), (xc, base_y - hgt), (xc + 0.22 * b, base_y)), (140, 185, 215)),
                (((xc + 0.22 * b, base_y), (xc, base_y - hgt), (xc + b, base_y)), (95, 135, 168))]):
            poly = np.array(p, np.int32)
            x0, y0 = int(poly[:, 0].min()), int(poly[:, 1].min())
            x1, y1 = int(poly[:, 0].max()) + 1, int(poly[:, 1].max()) + 1
            x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
            if x1 <= x0 or y1 <= y0:
                continue
            fm = np.zeros((H, W), np.uint8)
            cv2.fillPoly(fm, [poly], 255)
            tile = np.zeros((y1 - y0, x1 - x0, 3), np.float32) + np.float32(col)
            yy = 0
            while yy < tile.shape[0]:
                ch = int(rng.integers(11, 19))
                xx = int(rng.integers(0, 30))
                while xx < tile.shape[1]:
                    cw = int(rng.integers(22, 55))
                    tile[yy:yy + ch, xx:xx + cw] *= rng.uniform(0.82, 1.15)
                    cv2.rectangle(tile, (xx, yy), (xx + cw, yy + ch), tuple(float(c) * 0.55 for c in col), 1)
                    xx += cw
                yy += ch
            region = img[y0:y1, x0:x1]
            img[y0:y1, x0:x1] = np.where(fm[y0:y1, x0:x1, None] > 0, tile, region)

    # palm trees
    for xc in rng.uniform(0, W, 70):
        y1 = base_y + int(rng.integers(5, 60))
        th = int(rng.integers(70, 130))
        cv2.line(img, (int(xc), y1), (int(xc + rng.uniform(-10, 10)), y1 - th), (60, 85, 110), 4, cv2.LINE_AA)
        top_pt = (int(xc), y1 - th)
        for a in np.linspace(-170, -10, 9):
            L = rng.uniform(35, 60)
            ex = int(top_pt[0] + L * np.cos(np.radians(a)))
            ey = int(top_pt[1] + L * np.sin(np.radians(a)) + 12)
            cv2.line(img, top_pt, (ex, ey), (50, 130, 60), 3, cv2.LINE_AA)

    # temple colonnades: columns with random heights / spacing (no exact repetition)
    for x0c in rng.uniform(0.03 * W, 0.92 * W, 6):
        x = int(x0c)
        for _ in range(int(rng.integers(4, 9))):
            cw, ch = int(rng.integers(16, 30)), int(rng.integers(70, 150))
            shade = rng.uniform(0.85, 1.1)
            col = tuple(float(c * shade) for c in (155, 195, 220))
            cv2.rectangle(img, (x, base_y - ch), (x + cw, base_y + 6), col, -1)
            cv2.rectangle(img, (x - 4, base_y - ch - 7), (x + cw + 4, base_y - ch), (90, 120, 150), -1)
            for by in range(base_y - ch + 10, base_y, int(rng.integers(12, 22))):
                cv2.line(img, (x, by), (x + cw, by), (85, 110, 135), 1)
            x += cw + int(rng.integers(24, 70))

    # foreground: sand + a long stone wall with carved glyph-like marks
    wall_top = base_y + int(0.07 * H)
    img[wall_top:] = np.float32((120, 160, 190)) + _noise(rng, H - wall_top, W, 2.0, 7)[:, :, None]
    y = wall_top
    while y < H - 40:
        ch = int(rng.integers(34, 56))
        x = int(rng.integers(0, 60))
        while x < W:
            cw = int(rng.integers(70, 150))
            shade = rng.uniform(0.78, 1.12)
            blk = np.float32((150, 190, 215)) * shade
            cv2.rectangle(img, (x, y), (min(x + cw, W - 1), y + ch), tuple(float(c) for c in blk), -1)
            cv2.rectangle(img, (x, y), (min(x + cw, W - 1), y + ch), (70, 95, 120), 2)
            for _ in range(int(rng.integers(2, 7))):          # carved marks
                gx, gy = x + int(rng.integers(8, max(9, cw - 20))), y + int(rng.integers(6, max(7, ch - 14)))
                kind = rng.integers(0, 3)
                if kind == 0:
                    cv2.circle(img, (gx, gy + 6), int(rng.integers(3, 7)), (80, 100, 120), 2)
                elif kind == 1:
                    cv2.line(img, (gx, gy), (gx + 10, gy + 10), (80, 100, 120), 2)
                    cv2.line(img, (gx + 10, gy), (gx, gy + 10), (80, 100, 120), 2)
                else:
                    cv2.rectangle(img, (gx, gy), (gx + 9, gy + 12), (80, 100, 120), 2)
            x += cw
        y += ch

    for _ in range(9000):                                       # pebbles on the sand
        px, py = int(rng.integers(0, W)), int(rng.integers(wall_top, H))
        cv2.circle(img, (px, py), int(rng.integers(1, 4)), tuple(float(c) for c in rng.uniform(70, 120, 3)), -1)
    img += _noise(rng, H, W, 0.8, 7)[:, :, None] + _noise(rng, H, W, 3.0, 5)[:, :, None]   # grain everywhere
    return np.clip(img, 0, 255).astype(np.uint8)


# ----------------------------------------------------------------- cameras ---
def rot(yaw: float, pitch: float = 0.0, roll: float = 0.0) -> np.ndarray:
    """Camera-to-world rotation (angles in radians). World: x right, y down, z forward."""
    cy, sy, cp, sp, cr, sr = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch), np.cos(roll), np.sin(roll)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
    Rz = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]])
    return Ry @ Rx @ Rz


def intrinsics(f: float, size: Tuple[int, int]) -> np.ndarray:
    return np.array([[f, 0, size[0] / 2.0], [0, f, size[1] / 2.0], [0, 0, 1.0]])


def render_view(scene: np.ndarray, R: np.ndarray, f: float, size: Tuple[int, int]) -> np.ndarray:
    """Photograph the cylindrical scene with a pinhole camera of rotation ``R``."""
    w, h = size
    Hs, Ws = scene.shape[:2]
    radius = Ws / (2 * np.pi)
    xx, yy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    rays = np.stack([(xx - w / 2) / f, (yy - h / 2) / f, np.ones_like(xx)], -1) @ R.T   # cam -> world
    theta = np.arctan2(rays[..., 0], rays[..., 2])
    hh = rays[..., 1] / np.hypot(rays[..., 0], rays[..., 2])
    mx = ((theta / (2 * np.pi) + 0.5) * Ws).astype(np.float32)
    my = (hh * radius + Hs / 2).astype(np.float32)
    return cv2.remap(scene, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)


@dataclass
class Series:
    images: List[np.ndarray]          # in (shuffled) file order
    R: List[np.ndarray]               # true camera-to-world rotations, same order
    K: np.ndarray
    f: float
    left_to_right: List[int]          # true left-to-right order (indices into images)
    size: Tuple[int, int]

    def true_H(self, i: int, j: int) -> np.ndarray:
        """Homography mapping pixels of image j to pixels of image i."""
        H = self.K @ self.R[i].T @ self.R[j] @ np.linalg.inv(self.K)
        return H / H[2, 2]


def make_series(n: int = 5, overlap: float = 0.4, f: float = 1000.0, size: Tuple[int, int] = (960, 720),
                seed: int = 0, shuffle: bool = True, jitter: bool = True, exposure: bool = True,
                noise: float = 2.0, scene: np.ndarray = None, yaw0: float = 0.0) -> Series:
    rng = np.random.default_rng(seed + 100)
    scene = make_scene(seed) if scene is None else scene
    w, h = size
    hfov = 2 * np.arctan(w / (2 * f))
    step = (1 - overlap) * hfov
    yaws = yaw0 + (np.arange(n) - (n - 1) / 2) * step
    K = intrinsics(f, size)
    imgs, Rs = [], []
    vy, vx = np.mgrid[0:h, 0:w].astype(np.float32)
    vignette = 1 - 0.25 * (((vx - w / 2) / (w / 2)) ** 2 + ((vy - h / 2) / (h / 2)) ** 2) / 2
    for yaw in yaws:
        if jitter:
            R = rot(yaw + rng.normal(0, np.radians(0.8)), rng.normal(0, np.radians(1.5)), rng.normal(0, np.radians(1.0)))
        else:
            R = rot(yaw)
        im = render_view(scene, R, f, size).astype(np.float32)
        if exposure:
            im *= rng.uniform(0.85, 1.15) * vignette[:, :, None]
        im += rng.normal(0, noise, im.shape)
        imgs.append(np.clip(im, 0, 255).astype(np.uint8))
        Rs.append(R)
    order = list(range(n))
    perm = rng.permutation(n) if shuffle else np.arange(n)
    images = [imgs[p] for p in perm]
    Rs = [Rs[p] for p in perm]
    l2r = [int(np.where(perm == k)[0][0]) for k in range(n)]
    return Series(images, Rs, K, f, l2r, size)
