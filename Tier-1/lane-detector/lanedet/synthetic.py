"""Synthetic dashcam footage with exact ground truth.

A small pinhole-camera model (flat road, camera 1.4 m above ground) renders
lane markings in correct perspective, with dash patterns that stream towards
the car. The simulated car weaves inside its lane so the lane-departure
warning has something to do, and every frame comes with the TRUE lane
positions - this is what lets the project report *measured* errors without
any private footage.

It is a test rig, not a substitute for real video: run the detector on real
Ring-Road clips before quoting real-world numbers.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Dict, Iterator, Tuple

import cv2
import numpy as np

CAM_H = 1.4          # camera height above the road (m)
Z_MIN, Z_MAX = 2.0, 150.0


@dataclass
class Scene:
    width: int = 960
    height: int = 540
    night: bool = False
    curvature: float = 0.0        # 1/m, + = road bends right
    lane_width: float = 3.5       # m
    shadows: bool = False         # pole / bridge shadows sweeping across the road
    lead_car: bool = False        # a car in the ego lane
    guardrail: bool = False       # bright guard-rail running along the right side
    glare: bool = False           # street-lamp glare + wet-road reflections
    noise: float = 0.0            # sensor noise (std-dev in grey levels)
    worn: float = 0.0             # fraction of paint worn away (0..1)
    speed: float = 22.0           # m/s (~80 km/h)
    fps: int = 30
    offset_amp: Tuple[float, float] = (0.30, 0.65)   # weaving amplitudes (m)
    seed: int = 0


@dataclass
class GroundTruth:
    offset_m: float               # + = car right of lane centre
    _road: "SyntheticRoad" = field(repr=False, default=None)

    def lane_x(self, y: float) -> Tuple[float, float]:
        """True x of the left / right lane marking centres at image row ``y``."""
        return self._road.lane_x(y, self.offset_m)


class SyntheticRoad:
    def __init__(self, scene: Scene):
        self.s = scene
        W, H = scene.width, scene.height
        self.f = 0.7 * W
        self.cx = W / 2.0
        self.yh = 0.55 * H
        rng = np.random.default_rng(scene.seed)
        self.rng = rng
        tex = rng.normal(0, 1, (H, W)).astype(np.float32)
        self.tex = cv2.GaussianBlur(tex, (0, 0), 1.0) * 2.2
        self.blotch = cv2.GaussianBlur(rng.random((H, W)).astype(np.float32), (0, 0), 4)
        self.glare_pts = [(rng.uniform(0.1, 0.9) * W, rng.uniform(self.yh - 8, self.yh + 35)) for _ in range(4)]
        self.sky = self._sky()

    # ----- geometry --------------------------------------------------------
    def offset_at(self, t: float) -> float:
        a, b = self.s.offset_amp
        return a * np.sin(2 * np.pi * t / 4.0) + b * np.sin(2 * np.pi * t / 11.0)

    def _xc(self, Z):
        return 0.5 * self.s.curvature * np.square(Z)

    def _uv(self, X, Z, ox, hgt=0.0):
        return self.cx + self.f * (X - ox) / Z, self.yh + self.f * (CAM_H - hgt) / Z

    def lane_x(self, y: float, ox: float) -> Tuple[float, float]:
        Z = self.f * CAM_H / (y - self.yh)
        xc, half = self._xc(Z), self.s.lane_width / 2
        return (self.cx + self.f * (xc - half - ox) / Z, self.cx + self.f * (xc + half - ox) / Z)

    def _poly(self, X0, X1, Z0, Z1, ox, hgt0=0.0, hgt1=0.0):
        u0, v0 = self._uv(X0, Z0, ox, hgt0)
        u1, v1 = self._uv(X1, Z0, ox, hgt0)
        u2, v2 = self._uv(X1, Z1, ox, hgt1)
        u3, v3 = self._uv(X0, Z1, ox, hgt1)
        return np.array([[u0, v0], [u1, v1], [u2, v2], [u3, v3]]).round().astype(np.int32)

    def _strip(self, x_off, half_w, ox, hgt=0.0, n=70):
        """Ribbon following the road at lateral offset x_off (from lane centre)."""
        Z = np.geomspace(Z_MIN, Z_MAX, n)
        X = self._xc(Z) + x_off
        ul, vl = self._uv(X - half_w, Z, ox, hgt)
        ur, vr = self._uv(X + half_w, Z, ox, hgt)
        return np.vstack([np.column_stack([ul, vl]), np.column_stack([ur, vr])[::-1]]).round().astype(np.int32)

    # ----- drawing helpers -------------------------------------------------
    def _sky(self):
        H, W = self.s.height, self.s.width
        top, bot = np.array([200, 150, 90], np.float32), np.array([235, 225, 215], np.float32)
        k = np.linspace(0, 1, int(self.yh) + 1, dtype=np.float32)[:, None, None]
        return np.broadcast_to(top * (1 - k) + bot * k, (int(self.yh) + 1, W, 3))

    def _pieces(self, dashed: bool, dist: float):
        if not dashed:
            Z = np.geomspace(Z_MIN, 120, 50)
            return list(zip(Z[:-1], Z[1:]))
        period, dash = 9.0, 3.0
        phase = dist % period
        out = []
        for k in range(-1, int(120 / period) + 2):
            a, b = k * period - phase, k * period - phase + dash
            a, b = max(a, Z_MIN), min(b, 120.0)
            if b - a > 0.05:
                Z = np.geomspace(a, b, 4)
                out += list(zip(Z[:-1], Z[1:]))
        return out

    def _paint(self, ox, dist, x_off, dashed):
        cov = np.zeros((self.s.height, self.s.width), np.uint8)
        for Z0, Z1 in self._pieces(dashed, dist):
            xc0, xc1 = self._xc(Z0) + x_off, self._xc(Z1) + x_off
            u0l, v0 = self._uv(xc0 - 0.075, Z0, ox)
            u0r, _ = self._uv(xc0 + 0.075, Z0, ox)
            u1l, v1 = self._uv(xc1 - 0.075, Z1, ox)
            u1r, _ = self._uv(xc1 + 0.075, Z1, ox)
            poly = np.array([[u0l, v0], [u0r, v0], [u1r, v1], [u1l, v1]]).round().astype(np.int32)
            cv2.fillPoly(cov, [poly], 255, cv2.LINE_AA)
        return cov

    # ----- main render -----------------------------------------------------
    def render(self, i: int) -> Tuple[np.ndarray, GroundTruth]:
        s = self.s
        W, H = s.width, s.height
        t = i / s.fps
        dist = s.speed * t
        ox = float(self.offset_at(t))
        half = s.lane_width / 2
        yh = int(self.yh)

        img = np.empty((H, W, 3), np.float32)
        img[: yh + 1] = self.sky
        img[yh + 1:] = (110, 150, 175)                         # sandy roadside

        # asphalt
        road = np.zeros((H, W), np.uint8)
        cv2.fillPoly(road, [self._strip(0.0, half + 0.9, ox)], 255)
        tex = np.roll(self.tex, int(dist * 18) % H, axis=0)
        rows = np.arange(H, dtype=np.float32)[:, None]
        asphalt = (88.0 + 7 * tex)[:, :, None].repeat(3, axis=2)
        m = (road > 0)[:, :, None]
        img = np.where(m, asphalt, img)

        if s.guardrail:
            Z = np.geomspace(Z_MIN, Z_MAX, 70)
            X = self._xc(Z) + half + 1.7
            u, v_top = self._uv(X, Z, ox, 0.85)
            _, v_bot = self._uv(X, Z, ox, 0.45)
            rail = np.vstack([np.column_stack([u, v_top]), np.column_stack([u, v_bot])[::-1]]).round().astype(np.int32)
            layer = np.zeros((H, W), np.uint8)
            cv2.fillPoly(layer, [rail], 255, cv2.LINE_AA)
            img = np.where((layer > 0)[:, :, None], np.float32((195, 198, 200)), img)

        # lane paint: left solid yellow, right dashed white
        for x_off, dashed, colour in ((-half, False, (40, 200, 240)), (half, True, (235, 235, 235))):
            cov = self._paint(ox, dist, x_off, dashed).astype(np.float32) / 255.0
            if s.worn > 0:
                holes = np.roll(self.blotch < np.quantile(self.blotch, s.worn), int(dist * 12) % H, axis=0)
                cov = cov * (~holes)
            img = img * (1 - cov[:, :, None]) + np.float32(colour) * cov[:, :, None]

        if s.shadows:
            sh = np.zeros((H, W), np.uint8)
            for j in range(2):
                x0 = (j * 430 + dist * 38) % (W + 500) - 250
                cv2.fillPoly(sh, [np.array([[x0, H], [x0 + 110, H], [x0 + 110 + 260, yh + 30], [x0 + 260, yh + 30]], np.int32)], 255)
            sh = cv2.GaussianBlur(sh, (0, 0), 3).astype(np.float32) / 255.0
            img *= (1 - 0.45 * sh * (road > 0))[:, :, None]

        car = None
        if s.lead_car:
            Zc = 17.0 + 2.0 * np.sin(0.5 * t)
            Xc = self._xc(Zc) + 0.25 * np.sin(0.7 * t)
            ul, vb = self._uv(Xc - 0.9, Zc, ox)
            ur, _ = self._uv(Xc + 0.9, Zc, ox)
            _, vt = self._uv(Xc, Zc, ox, 1.45)
            _, vw = self._uv(Xc, Zc, ox, 1.15)
            car = (ul, ur, vt, vb, vw)
            x0, x1, y0, y1 = int(ul), int(ur), int(vt), int(vb)
            cv2.rectangle(img, (x0, y0), (x1, y1), (50, 45, 60), -1)
            cv2.rectangle(img, (x0 + (x1 - x0) // 8, y0 + 2), (x1 - (x1 - x0) // 8, int(vw)), (85, 80, 95), -1)
            cv2.line(img, (x0, y1 - 2), (x1, y1 - 2), (15, 15, 15), 3)

        if s.night:
            Zrow = np.where(rows > self.yh, self.f * CAM_H / np.maximum(rows - self.yh, 1e-3), 1e3)
            fall = np.clip(np.exp(-Zrow / 45.0), 0.12, 1.0)
            img = img * 0.26 * fall[:, :, None]
            img[: yh + 1] = (28, 16, 10)
        if car is not None:                                     # tail-lights glow in the dark too
            ul, ur, vt, vb, vw = car
            wdt = max(2, int((ur - ul) * 0.14))
            for xx in (int(ul) + 2, int(ur) - 2 - wdt):
                cv2.rectangle(img, (xx, int(vw) + 2), (xx + wdt, int(vw) + 2 + wdt // 2 + 1), (40, 40, 255), -1)

        if s.glare:
            layer = np.zeros((H, W), np.float32)
            for k, (gx, gy) in enumerate(self.glare_pts):
                cv2.circle(layer, (int((gx + dist * 6 * (k + 1)) % W), int(gy)), 7, 255, -1)
            for k in range(2):                                   # wet-road reflection streaks inside the ROI
                ex = int((0.3 + 0.35 * k) * W + 40 * np.sin(0.6 * t + k))
                cv2.ellipse(layer, (ex, int(0.72 * H)), (8, 55), 0, 0, 360, 150, -1)
            glow = cv2.GaussianBlur(layer, (0, 0), 14) * 1.6 + cv2.GaussianBlur(layer, (0, 0), 2)
            img += glow[:, :, None] * np.float32((0.9, 1.0, 1.0)) * (1.0 if s.night else 0.35)

        if s.noise > 0:
            img += self.rng.normal(0, s.noise, img.shape).astype(np.float32)
        return np.clip(img, 0, 255).astype(np.uint8), GroundTruth(ox, self)


def frames(scene: Scene, n: int) -> Iterator[Tuple[np.ndarray, GroundTruth]]:
    road = SyntheticRoad(scene)
    for i in range(n):
        yield road.render(i)


def write_video(path: str, scene: Scene, n: int) -> str:
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), scene.fps, (scene.width, scene.height))
    for img, _ in frames(scene, n):
        out.write(img)
    out.release()
    return str(path)


# Named scenarios used by the tests, the evaluation script and the demo.
SCENARIOS: Dict[str, Scene] = {
    "day_clear": Scene(),
    "day_curve": Scene(curvature=1 / 350.0),
    "day_shadows": Scene(shadows=True, noise=3),
    "day_clutter": Scene(shadows=True, lead_car=True, guardrail=True, noise=3),
    "day_worn_paint": Scene(worn=0.35, noise=3),
    "night_clear": Scene(night=True, noise=4),
    "night_glare": Scene(night=True, glare=True, lead_car=True, noise=5),
    "night_curve_worn": Scene(night=True, curvature=-1 / 400.0, worn=0.25, noise=5),
}
