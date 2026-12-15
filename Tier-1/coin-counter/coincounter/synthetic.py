"""Synthetic overhead photos of Egyptian coins, with exact ground truth.

Coins are drawn at the real sizes of the denominations (21 / 23 / 25 mm) with a
metallic look - silver, gold, or a gold centre inside a silver ring for the
pound - plus rim bevel, reeding, engraved numerals, grain, soft shadows, a
lighting gradient and sensor noise. A reference card (ID-1) or an A4 sheet
gives the scale, as in a real photo. Odd objects (a button, a big medal) can be
added to check that unknown things are flagged instead of counted.

This is a test rig, not a substitute for your own photos.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .coins import DEFAULT_TABLE, CoinType

SILVER = np.array([192, 193, 190], np.float32)     # BGR
GOLD = np.array([92, 160, 205], np.float32)
COPPER = np.array([70, 110, 170], np.float32)


@dataclass
class Scene:
    width: int = 1600
    height: int = 1200
    ppm: float = 6.0
    n_coins: int = 8
    weights: Tuple[float, ...] = (1, 1, 1, 0)       # relative frequency per DEFAULT_TABLE entry
    background: str = "paper"                       # paper | dark | wood
    reference: str = "card"                         # card | a4 | none
    touching: bool = False
    tilt_deg: float = 0.0
    cast: Tuple[float, float, float] = (1.0, 1.0, 1.0)   # BGR gain (colour cast)
    brightness: float = 1.0
    distractors: int = 0
    noise: float = 2.0
    seed: int = 0
    inset: int = 0                                  # keep the reference object this far from the borders


@dataclass
class TrueCoin:
    x: float
    y: float
    r: float
    kind: Optional[CoinType]       # None = distractor


@dataclass
class Truth:
    coins: List[TrueCoin]
    ppm: float
    polygon: Optional[np.ndarray]
    reference: str

    @property
    def total(self) -> float:
        return round(sum(c.kind.value for c in self.coins if c.kind), 2)


def _smooth(x, a, b):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def _text_mask(size: int, text: str, R: float, rng) -> np.ndarray:
    m = np.zeros((size, size), np.uint8)
    scale = (0.75 * R) / 30.0
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, scale, max(2, int(R / 14)))
    org = (int(size / 2 - tw / 2), int(size / 2 + th / 2))
    cv2.putText(m, text, org, cv2.FONT_HERSHEY_DUPLEX, scale, 255, max(2, int(R / 14)), cv2.LINE_AA)
    for _ in range(3):                                   # a few relief arcs for texture
        a0 = rng.uniform(0, 360)
        cv2.ellipse(m, (size // 2, size // 2), (int(R * rng.uniform(0.3, 0.5)),) * 2, 0, a0, a0 + rng.uniform(30, 80), 160, 2, cv2.LINE_AA)
    return m


def _draw_coin(img, cx, cy, kind: CoinType, ppm, light, rng):
    R = kind.diameter_mm / 2 * ppm
    pad = int(R * 0.35) + 8
    x0, y0 = int(cx - R) - pad, int(cy - R) - pad
    size = int(2 * R) + 2 * pad + 1
    h, w = img.shape[:2]
    if x0 < 0 or y0 < 0 or x0 + size > w or y0 + size > h:
        return
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    dx, dy = (xx + x0 - cx) / R, (yy + y0 - cy) / R
    rr = np.hypot(dx, dy)
    ang = np.arctan2(dy, dx)
    lx, ly = light
    lit = (dx * lx + dy * ly)

    # soft shadow on the table
    sh = _smooth(1.04 - np.hypot(dx + 0.07 * lx * 1.4, dy + 0.07 * ly * 1.4), 0.0, 0.12) * 0.40
    sh = cv2.GaussianBlur(sh, (0, 0), max(1.0, 0.045 * R))
    region = img[y0:y0 + size, x0:x0 + size]
    region *= (1 - sh)[:, :, None]

    # metal colour
    if kind.look == "bimetal":
        inner = _smooth(0.60 - rr, -0.015, 0.015)[:, :, None]
        col = GOLD * inner + SILVER * (1 - inner)
        col = col * (1 - 0.35 * np.exp(-((rr - 0.60) / 0.012) ** 2))[:, :, None]       # groove between metals
    else:
        col = np.broadcast_to(GOLD if kind.look == "gold" else SILVER, (size, size, 3)).copy()
    shade = 1 + 0.10 * lit
    rim = _smooth(rr, 0.88, 0.95) * (1 - _smooth(rr, 0.985, 1.0))
    shade = shade + 0.32 * rim * lit / np.maximum(rr, 0.2)
    shade *= 1 - 0.30 * _smooth(rr, 0.972, 0.995)
    shade *= 1 + 0.10 * np.sin(ang * 100) * _smooth(rr, 0.90, 0.93) * (1 - _smooth(rr, 0.965, 0.975))   # reeding
    label = {"25 piastres": "25", "50 piastres": "50", "1 pound": "1"}.get(kind.name.split(" (")[0], "50")
    txt = _text_mask(size, label, R, rng).astype(np.float32) / 255.0
    txt = cv2.GaussianBlur(txt, (0, 0), 0.8)
    emb = np.roll(np.roll(txt, 1, 0), 1, 1)
    shade *= (1 - 0.22 * txt) * (1 + 0.12 * emb)
    grain = cv2.GaussianBlur(rng.normal(0, 1, (size, size)).astype(np.float32), (0, 0), 0.7) * 0.04
    col = col * (shade + grain)[:, :, None]
    alpha = np.clip((1 - rr) * R + 0.5, 0, 1)[:, :, None]
    region[:] = region * (1 - alpha) + col * alpha


def _draw_distractor(img, cx, cy, ppm, rng):
    """A button (15 mm) or a big medal (38 mm) - must NOT be counted as a coin."""
    big = rng.random() < 0.5
    R = (38 if big else 15) / 2 * ppm
    base = COPPER if big else np.array([60, 60, 70], np.float32)
    cv2.circle(img, (int(cx + 4), int(cy + 5)), int(R), (0, 0, 0), -1, cv2.LINE_AA)       # crude shadow
    layer = img.copy()
    cv2.circle(layer, (int(cx), int(cy)), int(R), tuple(float(c) for c in base), -1, cv2.LINE_AA)
    cv2.circle(layer, (int(cx), int(cy)), int(R * 0.8), tuple(float(c) * 0.8 for c in base), 2, cv2.LINE_AA)
    if not big:
        for ox, oy in ((-0.25, -0.25), (0.25, -0.25), (-0.25, 0.25), (0.25, 0.25)):
            cv2.circle(layer, (int(cx + ox * R), int(cy + oy * R)), max(2, int(R * 0.1)), (15, 15, 15), -1, cv2.LINE_AA)
    img[:] = np.where(cv2.GaussianBlur(layer, (0, 0), 0.5) != 0, layer, img)
    return R


def _rot_rect(cx, cy, w, h, ang_deg):
    a = np.radians(ang_deg)
    c, s = np.cos(a), np.sin(a)
    pts = np.array([[-w / 2, -h / 2], [w / 2, -h / 2], [w / 2, h / 2], [-w / 2, h / 2]])
    return (pts @ np.array([[c, s], [-s, c]]) + [cx, cy]).astype(np.float32)


def _background(scene: Scene, rng) -> np.ndarray:
    h, w = scene.height, scene.width
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    if scene.reference == "a4" or scene.background == "dark":
        base = np.array([55, 58, 60], np.float32)
    elif scene.background == "wood":
        base = np.array([70, 105, 150], np.float32)
    else:
        base = np.array([236, 238, 238], np.float32)
    img = np.broadcast_to(base, (h, w, 3)).copy()
    grain = cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), 1.2) * 3
    if scene.background == "wood" and scene.reference != "a4":
        streak = cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), sigmaX=40, sigmaY=1.5)
        streak = streak / max(float(streak.std()), 1e-6) * 9
        grain = grain + streak
    return img + grain[:, :, None]


def make_scene(scene: Scene) -> Tuple[np.ndarray, Truth]:
    if scene.tilt_deg:
        return _make_tilted(scene)
    return _make_flat(scene)


def _make_tilted(scene: Scene) -> Tuple[np.ndarray, Truth]:
    """Render a larger flat scene, tilt the camera (perspective warp) and crop the centre."""
    from dataclasses import replace
    W, H = scene.width, scene.height
    pad = 0.25
    ins = int((pad / 2) * W) + 50
    big = replace(scene, width=int(W * (1 + pad)), height=int(H * (1 + pad)), tilt_deg=0.0, inset=ins)
    img, truth = _make_flat(big)
    BW, BH = big.width, big.height
    f = 1.6 * W
    a = np.radians(scene.tilt_deg)
    K = np.array([[f, 0, BW / 2], [0, f, BH / 2], [0, 0, 1.0]])
    R3 = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    Hm = K @ R3 @ np.linalg.inv(K)
    c = Hm @ np.array([BW / 2, BH / 2, 1.0])                      # keep the scene centre fixed (tilt, not pan)
    Hm = np.array([[1, 0, BW / 2 - c[0] / c[2]], [0, 1, BH / 2 - c[1] / c[2]], [0, 0, 1.0]]) @ Hm
    ox, oy = (BW - W) // 2, (BH - H) // 2
    shift = np.array([[1, 0, -ox], [0, 1, -oy], [0, 0, 1.0]])
    img = cv2.warpPerspective(img, shift @ Hm, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    keep = []
    for c in truth.coins:
        p = shift @ Hm @ np.array([c.x, c.y, 1.0])
        x, y = float(p[0] / p[2]), float(p[1] / p[2])
        if 0.88 * c.r < x < W - 0.88 * c.r and 0.88 * c.r < y < H - 0.88 * c.r:      # same rule the counter uses for 'cut off'
            keep.append(TrueCoin(x, y, c.r, c.kind))
    poly = truth.polygon
    if poly is not None:
        q = np.c_[poly, np.ones(4)] @ (shift @ Hm).T
        poly = (q[:, :2] / q[:, 2:3]).astype(np.float32)
    return img, Truth(keep, truth.ppm, poly, truth.reference)


def _make_flat(scene: Scene) -> Tuple[np.ndarray, Truth]:
    rng = np.random.default_rng(scene.seed)
    W, H = scene.width, scene.height
    ppm = scene.ppm
    if scene.reference == "a4":
        ppm = min(ppm, 4.4)
    img = _background(scene, rng)
    light = np.array([np.cos(a := rng.uniform(0, 2 * np.pi)), np.sin(a)], np.float32)

    allowed = np.ones((H, W), np.uint8) * 255
    poly = None
    if scene.reference == "a4":
        poly = _rot_rect(W / 2, H / 2, 297 * ppm, 210 * ppm, rng.uniform(-4, 4))
        cv2.fillPoly(img, [poly.astype(np.int32)], (238, 240, 240), cv2.LINE_AA)
        allowed[:] = 0
        inner = _rot_rect(W / 2, H / 2, 297 * ppm - 120, 210 * ppm - 120, 0)
        cv2.fillPoly(allowed, [poly.mean(axis=0, keepdims=True).astype(np.int32) * 0 + _rot_rect(W / 2, H / 2, 297 * ppm - 140, 210 * ppm - 140, 0).astype(np.int32)], 255)
        # (rotation of the paper is small; the shrunken axis-aligned box stays inside it)
    keepout: List[Tuple[float, float, float]] = []
    if scene.reference == "card":
        cw, ch = 85.6 * ppm, 53.98 * ppm
        half = 0.5 * np.hypot(cw, ch) + 6
        cx = rng.uniform(half + scene.inset, W - half - scene.inset)
        cy = float(rng.choice([half + scene.inset, H - half - scene.inset]))
        poly = _rot_rect(cx, cy, cw, ch, rng.uniform(-20, 20))
        cv2.fillPoly(img, [poly.astype(np.int32)], (150, 78, 38), cv2.LINE_AA)
        stripe = _rot_rect(cx, cy - ch * 0.12, cw, ch * 0.16, 0)
        # simple printed details: lighter band + a "chip"
        band = poly.copy()
        cv2.fillPoly(img, [np.array([poly[0] + (poly[3] - poly[0]) * 0.55, poly[1] + (poly[2] - poly[1]) * 0.55,
                                     poly[1] + (poly[2] - poly[1]) * 0.75, poly[0] + (poly[3] - poly[0]) * 0.75]).astype(np.int32)],
                     (225, 225, 225), cv2.LINE_AA)
        chip_c = poly[0] + (poly[1] - poly[0]) * 0.18 + (poly[3] - poly[0]) * 0.32
        cv2.circle(img, tuple(int(v) for v in chip_c), int(4 * ppm), (80, 170, 210), -1, cv2.LINE_AA)
        keepout.append((cx, cy, 0.62 * np.hypot(cw, ch)))

    coins: List[TrueCoin] = []
    types = list(DEFAULT_TABLE)
    wts = np.array(scene.weights[:len(types)] + (0,) * (len(types) - len(scene.weights)), float)
    wts /= wts.sum()
    margin = 14 * ppm
    tries = 0
    placed_kinds = []
    while len(coins) < scene.n_coins and tries < 6000:
        tries += 1
        kind = types[rng.choice(len(types), p=wts)]
        R = kind.diameter_mm / 2 * ppm
        if scene.touching and coins and rng.random() < 0.75:
            o = coins[rng.integers(len(coins))]
            a = rng.uniform(0, 2 * np.pi)
            d = (o.r + R) * rng.uniform(1.005, 1.03)
            x, y = o.x + d * np.cos(a), o.y + d * np.sin(a)
        else:
            x, y = rng.uniform(margin, W - margin), rng.uniform(margin, H - margin)
        m = 1.4 * R + 10                      # room for the drawn patch (coin + shadow)
        if not (m < x < W - m and m < y < H - m):
            continue
        edge = R + 4 * ppm                    # keep coins about 4 mm clear of the paper edge
        if any(allowed[int(np.clip(y + dy, 0, H - 1)), int(np.clip(x + dx, 0, W - 1))] == 0
               for dx, dy in ((0, 0), (edge, 0), (-edge, 0), (0, edge), (0, -edge))):
            continue
        if any(np.hypot(x - kx, y - ky) < kr + R for kx, ky, kr in keepout):
            continue
        if any(np.hypot(x - c.x, y - c.y) < (c.r + R) * 1.002 for c in coins):
            continue
        coins.append(TrueCoin(float(x), float(y), float(R), kind))
    for _ in range(scene.distractors):
        for _try in range(300):
            x, y = rng.uniform(margin, W - margin), rng.uniform(margin, H - margin)
            Rd = 20 * ppm
            if allowed[int(y), int(x)] and all(np.hypot(x - c.x, y - c.y) > c.r + Rd + 8 for c in coins) \
                    and all(np.hypot(x - kx, y - ky) > kr + Rd for kx, ky, kr in keepout):
                Rr = _draw_distractor(img, x, y, ppm, rng)
                coins.append(TrueCoin(float(x), float(y), float(Rr), None))
                break
    for c in coins:
        if c.kind is not None:
            _draw_coin(img, c.x, c.y, c.kind, ppm, light, rng)

    # global lighting: gradient + colour cast + brightness, then sensor noise
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    grad = 1 + 0.10 * ((xx / W - 0.5) * light[0] + (yy / H - 0.5) * light[1]) - 0.10 * (((xx / W - 0.5) ** 2 + (yy / H - 0.5) ** 2))
    img = img * grad[:, :, None] * np.array(scene.cast, np.float32) * scene.brightness
    img = img + rng.normal(0, scene.noise, img.shape).astype(np.float32)
    img = np.clip(img, 0, 255).astype(np.uint8)

    return img, Truth(coins, ppm, poly, scene.reference)
