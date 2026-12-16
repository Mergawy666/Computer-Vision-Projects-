"""Synthetic photos of fruit next to a bank card, with exact ground truth.

The scene is three-dimensional on purpose: solid fruit resting on a table, seen
by a pinhole camera at a known height, ray-traced pixel by pixel. Flat coloured
discs would be easier to draw, but they would hide the largest error of this
kind of measurement - produce is higher than the card, so it looks too big.

A fruit is a set of spheres (one for a tomato, a row of them for a banana)
stretched along its own axes. That makes the ray intersection exact, and the
true length and width are known from the geometry.

This is a test rig, not a substitute for your own photos.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image

from .camera import EXIF_IFD, FOCAL_35MM_TAG, focal_px

GREEN, YELLOW, ORANGE, RED, BROWN = (np.array(c, np.float32) for c in (
    (62, 150, 92), (45, 205, 238), (25, 125, 240), (38, 42, 205), (28, 42, 62)))       # BGR

# kind -> (length range mm, width/length range, height/width range, ripe colour)
SPECIES = {
    "tomato": ((55, 85), (0.90, 1.00), (0.78, 0.95), RED),
    "orange": ((62, 88), (0.95, 1.00), (0.92, 1.00), ORANGE),
    "mango": ((95, 125), (0.66, 0.78), (0.80, 0.92), ORANGE),
    "pear": ((85, 110), (0.62, 0.72), (0.95, 1.00), YELLOW),
    "lemon": ((65, 85), (0.70, 0.80), (0.95, 1.00), YELLOW),
    "banana": ((140, 180), (0.0, 0.0), (0.95, 1.00), YELLOW),         # width follows from the curve
    "cucumber": ((130, 170), (0.22, 0.28), (0.95, 1.00), GREEN),
}


@dataclass
class Scene:
    width: int = 1600
    height: int = 1200
    camera_height: float = 500.0                    # mm above the table
    focal_35mm: float = 26.0
    tilt_deg: float = 0.0
    kinds: Sequence[str] = ("tomato", "orange", "mango")
    grades: Sequence[str] = ("unripe", "half-ripe", "ripe")     # picked at random per fruit
    n_items: int = 4
    background: str = "paper"                       # paper | dark | wood
    reference: str = "card"                         # card | a4 | none
    cast: Tuple[float, float, float] = (1.0, 1.0, 1.0)   # BGR gain (colour cast)
    brightness: float = 1.0
    noise: float = 2.0
    stems: bool = True
    seed: int = 0


@dataclass
class TrueItem:
    kind: str
    grade: str
    length_mm: float
    width_mm: float
    height_mm: float
    centre_px: np.ndarray


@dataclass
class Truth:
    items: List[TrueItem]
    polygon: Optional[np.ndarray]                   # card corners in the photo
    H: np.ndarray                                   # table mm -> photo pixels
    camera_height: float
    focal_35mm: float


@dataclass
class _Solid:
    kind: str
    grade: str
    spheres: np.ndarray                             # (n, 3): x, y, r in local coordinates, all resting on z = 0
    stretch: np.ndarray                             # local axis stretch (x, y, z)
    angle: float
    pos: np.ndarray = field(default_factory=lambda: np.zeros(2))
    length: float = 0.0
    width: float = 0.0

    @property
    def top(self) -> float:
        return float(self.spheres[:, 2].max())

    def rot(self) -> np.ndarray:
        c, s = np.cos(self.angle), np.sin(self.angle)
        return np.array([[c, -s], [s, c]])

    def outline(self, light: Optional[np.ndarray] = None) -> List[np.ndarray]:
        """Table outline of every sphere seen from above; with ``light`` the shadow outline instead."""
        a = np.linspace(0, 2 * np.pi, 90, endpoint=False)
        out = []
        for x, y, r in self.spheres:
            if light is None:
                p = np.c_[x + r * np.cos(a), y + r * np.sin(a)] * self.stretch[:2]
                out.append(p @ self.rot().T + self.pos)
            else:
                u, v = np.mgrid[0:2 * np.pi:24j, 0:np.pi:12j]
                p = np.c_[(x + r * np.cos(u) * np.sin(v)).ravel(), (y + r * np.sin(u) * np.sin(v)).ravel(),
                          (self.top + r * np.cos(v)).ravel()] * self.stretch
                xy = p[:, :2] @ self.rot().T + self.pos + p[:, 2:] * light[None, :2] / light[2]
                out.append(cv2.convexHull(xy.astype(np.float32)).reshape(-1, 2))
        return out


def _solid(kind: str, grade: str, rng) -> _Solid:
    (lo, hi), wr, hr, _ = SPECIES[kind]
    L, hz = rng.uniform(lo, hi), rng.uniform(*hr)
    if kind in ("tomato", "orange", "mango", "lemon"):
        W = L * rng.uniform(*wr)
        sph = np.array([[0, 0, W / 2]])
        st = np.array([L / W, 1.0, hz])
    else:
        t = np.linspace(0, 1, 46)
        if kind == "pear":
            W = L * rng.uniform(*wr)
            r = W / 2 * np.interp(t, [0, 0.35, 0.7, 1], [0.93, 1.0, 0.62, 0.42])
            r = np.convolve(np.pad(r, 4, mode="edge"), np.ones(9) / 9, "valid")
            x, y = np.linspace(r[0], L - r[-1], len(t)) - L / 2, np.zeros_like(t)
        elif kind == "cucumber":
            r = L * rng.uniform(*wr) / 2 * (1 - 0.12 * np.abs(2 * t - 1) ** 3)
            x, y = np.linspace(r[0], L - r[-1], len(t)) - L / 2, np.zeros_like(t)
        else:                                       # banana: arc with thinner ends
            r = rng.uniform(16, 19) * np.interp(t, [0, 0.18, 0.5, 0.82, 1], [0.45, 0.88, 1.0, 0.88, 0.45])
            bend = rng.uniform(0.9, 1.3)            # opening angle of the arc in radians
            R, a = (L - 16) / bend, (t - 0.5) * bend
            x, y = R * np.sin(a), R * (1 - np.cos(a))
        sph, st = np.c_[x, y, r], np.array([1.0, 1.0, hz])
    s = _Solid(kind, grade, sph, st, rng.uniform(0, 2 * np.pi))
    w, l = sorted(cv2.minAreaRect(np.vstack(s.outline()).astype(np.float32))[1])
    s.length, s.width = float(l), float(w)
    return s


def _smooth(x, a, b):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def _noise(shape, sigma, rng):
    n = cv2.GaussianBlur(rng.normal(0, 1, shape).astype(np.float32), (0, 0), sigma)
    return n / max(float(n.std()), 1e-6)


def _skin(s: _Solid, u: np.ndarray, rng) -> np.ndarray:
    """Skin colour; ``u`` runs from 0 to 1 along the fruit."""
    ripe = SPECIES[s.kind][3]
    n = 0.6 * _noise(u.shape, 18, rng) + 0.4 * _noise(u.shape, 6, rng)
    if s.grade == "unripe":
        t = 0.06 * (1 + n)
    elif s.grade == "half-ripe":
        t = _smooth(u + 0.10 * n, 0.30, 0.70)
    else:
        t = 1 - 0.04 * (1 + n)
    t = np.clip(t, 0, 1)[..., None]
    if s.kind == "cucumber":
        t = t * 0
    col = GREEN * (1 - t) + ripe * t
    if s.grade == "overripe":
        b = _noise(u.shape, 14, rng)
        col = col + (BROWN - col) * _smooth(b, 0.10, 0.45)[..., None]        # roughly 40 % of the skin
    return col * (1 + 0.03 * _noise(u.shape, 1.2, rng))[..., None]


def _render(img: np.ndarray, s: _Solid, K, R, C, light, rng) -> np.ndarray:
    """Ray-trace one fruit into the float image. Returns the pixel position of its centre."""
    P = K @ np.c_[R, -R @ C]

    def project(p):
        q = np.c_[p, np.ones(len(p))] @ P.T
        return q[:, :2] / q[:, 2:]

    z_top = -2 * s.top * s.stretch[2]                        # world z points into the table
    corners = np.vstack(s.outline())
    box = np.vstack([project(np.c_[corners, np.zeros(len(corners))]), project(np.c_[corners, np.full(len(corners), z_top)])])
    x0, y0 = np.floor(box.min(axis=0)).astype(int) - 4
    x1, y1 = np.ceil(box.max(axis=0)).astype(int) + 4
    centre = project(np.array([[*s.pos, z_top / 2]]))[0]
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, img.shape[1]), min(y1, img.shape[0])
    ss = 2                                                   # 2 x 2 rays per pixel
    xs = x0 + (np.arange((x1 - x0) * ss) + 0.5) / ss - 0.5
    ys = y0 + (np.arange((y1 - y0) * ss) + 0.5) / ss - 0.5
    gx, gy = np.meshgrid(xs, ys)
    d = np.stack([(gx - K[0, 2]) / K[0, 0], (gy - K[1, 2]) / K[1, 1], np.ones_like(gx)], -1) @ R     # world directions
    # into the fruit's own frame (z up, unstretched), where it is a set of true spheres
    M = np.eye(3)
    M[:2, :2] = s.rot().T
    M[2, 2] = -1
    M = np.diag(1 / s.stretch) @ M
    o = (M @ (C - np.array([*s.pos, 0]))).astype(np.float32)
    d = (d @ M.T).astype(np.float32)
    a = (d * d).sum(-1)
    best, normal = np.full(gx.shape, np.inf, np.float32), np.zeros(gx.shape + (3,), np.float32)
    for x, y, r in s.spheres.astype(np.float32):
        oc = o - np.array([x, y, s.top], np.float32)
        b = d @ oc
        disc = b * b - a * (oc @ oc - r * r)
        hit = disc > 0
        t = np.where(hit, (-b - np.sqrt(np.maximum(disc, 0))) / a, np.inf)
        closer = t < best
        best[closer] = t[closer]
        normal[closer] = (oc + t[closer][:, None] * d[closer]) / r
    inside = np.isfinite(best)
    best = np.where(inside, best, 0)
    local = o + best[..., None] * d
    n = normal @ M                                           # normals transform with the inverse transpose
    n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-6)
    xl = s.spheres[:, 0]
    r_end = s.spheres[0, 2]
    u = (local[..., 0] - (xl.min() - r_end)) / max(np.ptp(xl) + 2 * r_end, 1e-6)
    to_light = -np.array(light, np.float32)                  # `light` is the travel direction of the light
    lam = np.clip(n @ to_light, 0, 1)
    half = to_light + np.array([0, 0, -1], np.float32)
    half /= np.linalg.norm(half)
    spec = np.clip(n @ half, 0, 1) ** 60
    shade = 0.55 + 0.50 * lam
    col = _skin(s, u.astype(np.float32), rng) * shade[..., None] + 95 * spec[..., None]
    alpha = inside.astype(np.float32)[..., None]
    size = (x1 - x0, y1 - y0)
    col = cv2.resize((col * alpha).astype(np.float32), size, interpolation=cv2.INTER_AREA)
    alpha = cv2.resize(alpha, size, interpolation=cv2.INTER_AREA)[..., None]
    roi = img[y0:y1, x0:x1]
    roi[:] = roi * (1 - alpha) + col
    return centre


def _fill_mm(img, poly_mm, col, origin, res):
    cv2.fillPoly(img, [np.round((np.asarray(poly_mm) - origin) * res * 16).astype(np.int32)], col, cv2.LINE_AA, 4)


def _card_outline(corners: np.ndarray, radius=3.18) -> np.ndarray:
    pts = []
    for i in range(4):
        p, a, b = corners[i], corners[i - 1], corners[(i + 1) % 4]
        ua, ub = (a - p) / np.linalg.norm(a - p), (b - p) / np.linalg.norm(b - p)
        c = p + radius * (ua + ub)
        for t in np.linspace(0, np.pi / 2, 8):
            pts.append(c - radius * (np.cos(t) * ub + np.sin(t) * ua))
    return np.array(pts)


def _table(scene: Scene, solids, card, light, origin, size_mm, rng, res=4.0) -> np.ndarray:
    w, h = (np.array(size_mm) * res).astype(int)
    base = {"paper": (232, 236, 237), "dark": (58, 60, 62), "wood": (84, 128, 172)}[
        "dark" if scene.reference == "a4" else scene.background]
    img = np.broadcast_to(np.array(base, np.float32), (h, w, 3)).copy()
    grain = _noise((h, w), 1.2, rng) * 2
    if scene.background == "wood" and scene.reference != "a4":
        n = rng.normal(0, 1, (h // 4 + 1, w // 4 + 1)).astype(np.float32)
        streak = cv2.resize(cv2.GaussianBlur(n, (0, 0), sigmaX=40, sigmaY=1.2), (w, h), interpolation=cv2.INTER_CUBIC)
        grain = grain + streak / max(float(streak.std()), 1e-6) * 8
    img += grain[..., None]
    if scene.reference == "a4":
        _fill_mm(img, card, (236, 239, 240), origin, res)
    elif card is not None:
        _fill_mm(img, _card_outline(card), (150, 78, 38), origin, res)          # an invented card: band, chip, "digits"
        ex, ey = card[1] - card[0], card[3] - card[0]
        _fill_mm(img, [card[0] + ex * a + ey * b for a, b in ((0, .62), (1, .62), (1, .78), (0, .78))], (205, 170, 120), origin, res)
        _fill_mm(img, [card[0] + ex * a + ey * b for a, b in ((.1, .28), (.24, .28), (.24, .46), (.1, .46))], (90, 180, 215), origin, res)
        for i in range(12):
            a = 0.32 + 0.05 * i
            _fill_mm(img, [card[0] + ex * p + ey * q for p, q in ((a, .4), (a + .03, .4), (a + .03, .46), (a, .46))], (235, 235, 235), origin, res)
    # shadows: a large soft one along the light and a narrow dark one right under the fruit
    sh, contact = np.zeros((h, w), np.uint8), np.zeros((h, w), np.uint8)
    for s in solids:
        for p in s.outline(light):
            _fill_mm(sh, p, 255, origin, res)
        pts = np.vstack(s.outline())
        for p in s.outline():
            _fill_mm(contact, (p - pts.mean(axis=0)) * 0.95 + pts.mean(axis=0), 255, origin, res)
    soft = cv2.GaussianBlur(sh, (0, 0), 6 * res / 2).astype(np.float32) / 255
    near = cv2.GaussianBlur(contact, (0, 0), 5 * res / 2).astype(np.float32) / 255
    return cv2.GaussianBlur(img * (1 - 0.34 * soft - 0.22 * near)[..., None], (0, 0), 0.5)


def _rect(c, w, h, ang):
    ca, sa = np.cos(ang), np.sin(ang)
    return np.array([[-w, -h], [w, -h], [w, h], [-w, h]]) / 2 @ np.array([[ca, sa], [-sa, ca]]) + c


def make_scene(scene: Scene) -> Tuple[np.ndarray, Truth]:
    rng = np.random.default_rng(scene.seed)
    W, H, D = scene.width, scene.height, scene.camera_height
    f = focal_px(scene.focal_35mm, W, H)
    K = np.array([[f, 0, (W - 1) / 2], [0, f, (H - 1) / 2], [0, 0, 1.0]])
    # world: x right, y down the photo, z into the table; table plane z = 0. The camera orbits the origin.
    a, az = np.radians(scene.tilt_deg), rng.uniform(0, 2 * np.pi)
    Rz = np.array([[np.cos(az), -np.sin(az), 0], [np.sin(az), np.cos(az), 0], [0, 0, 1]])
    Rx = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    R = Rz @ Rx @ Rz.T
    C = np.array([0, 0, -D]) if not scene.tilt_deg else -R.T @ np.array([0, 0, D / np.cos(a)])
    P = K @ np.c_[R, -R @ C]
    Ht = K @ np.c_[R[:, :2], -R @ C]                          # table mm -> pixels

    def to_px(p):
        q = np.c_[p, np.ones(len(p))] @ Ht.T
        return q[:, :2] / q[:, 2:]

    half = np.array([W, H]) / 2 / f * D                       # visible half size of the table (no tilt)
    ang = rng.uniform(0, 2 * np.pi)
    elev = np.radians(rng.uniform(58, 75))
    light = np.array([np.cos(ang) * np.cos(elev), np.sin(ang) * np.cos(elev), np.sin(elev)])

    def visible(pts, margin=12):
        q = to_px(np.asarray(pts))
        return (q > margin).all() and (q[:, 0] < W - margin).all() and (q[:, 1] < H - margin).all()

    card = None
    if scene.reference == "a4":
        card = _rect(np.zeros(2), 297, 210, rng.uniform(-0.05, 0.05))
    elif scene.reference == "card":
        for _ in range(500):
            card = _rect(rng.uniform(-half, half) * 0.85, 85.6, 53.98, rng.uniform(-0.6, 0.6) + (np.pi / 2 if rng.random() < 0.3 else 0))
            if visible(card, 25):
                break

    solids: List[_Solid] = []
    for _ in range(scene.n_items):
        kind = scene.kinds[rng.integers(len(scene.kinds))]
        s = _solid(kind, "unripe" if kind == "cucumber" else scene.grades[rng.integers(len(scene.grades))], rng)
        for _try in range(400):
            s.pos = rng.uniform(-half, half) * 0.95
            s.angle = rng.uniform(0, 2 * np.pi)
            out = np.vstack(s.outline())
            grown = (out - s.pos) * 1.30 + s.pos              # the fruit looks larger than its footprint
            high = P @ np.c_[out, np.full(len(out), -2 * s.top * s.stretch[2]), np.ones(len(out))].T
            high = (high[:2] / high[2]).T
            if not visible(grown) or (high < 12).any() or (high[:, 0] > W - 12).any() or (high[:, 1] > H - 12).any():
                continue
            hull = cv2.convexHull(grown.astype(np.float32))
            if scene.reference == "a4":
                if min(cv2.pointPolygonTest(card.astype(np.float32).reshape(-1, 1, 2), (float(p[0]), float(p[1])), True) for p in hull[:, 0]) < 4:
                    continue
            elif card is not None and cv2.intersectConvexConvex(hull, cv2.convexHull(((card - card.mean(0)) * 1.35 + card.mean(0)).astype(np.float32)))[0] > 0:
                continue
            if any(cv2.intersectConvexConvex(hull, cv2.convexHull(((q := np.vstack(o.outline())) - o.pos).astype(np.float32) * np.float32(1.30) + o.pos.astype(np.float32)))[0] > 0
                   for o in solids):
                continue
            solids.append(s)
            break

    edge = np.linalg.inv(Ht)
    c = np.c_[np.array([[0, 0], [W, 0], [W, H], [0, H]]), np.ones(4)] @ edge.T
    c = c[:, :2] / c[:, 2:]
    origin, size_mm = c.min(axis=0) - 10, np.ptp(c, axis=0) + 20
    res = 4.0
    table = _table(scene, solids, card, light, origin, size_mm, rng, res)
    to_table = np.array([[1 / res, 0, origin[0]], [0, 1 / res, origin[1]], [0, 0, 1.0]])
    img = cv2.warpPerspective(table, Ht @ to_table, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    items = []
    for s in solids:
        centre = _render(img, s, K, R, C, light, rng)
        if scene.stems and s.kind in ("orange", "mango", "lemon", "pear"):
            # stub of a stem, 2.5 mm thick: must not add to the length
            out = np.vstack(s.outline())
            tip = out[np.argmax((out - s.pos) @ s.rot()[:, 0])]
            k = 1 / np.sqrt(max(1 - 2 * s.top * s.stretch[2] / D, 0.3))
            p = to_px(np.array([s.pos + (tip - s.pos) * k * 0.95, s.pos + (tip - s.pos) * k + s.rot()[:, 0] * 8]))
            cv2.line(img, *[tuple(int(v) for v in q) for q in p], (45, 75, 95), max(2, int(2.5 * f / D)), cv2.LINE_AA)
        items.append(TrueItem(s.kind, s.grade, s.length, s.width, 2 * s.top * s.stretch[2], centre))

    # light fall-off + colour cast + brightness, then sensor noise
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    gx, gy = xx / W - 0.5, yy / H - 0.5
    img *= (1 + 0.14 * (gx * light[0] + gy * light[1]) / np.cos(elev) - 0.30 * (gx * gx + gy * gy))[..., None]
    img *= np.array(scene.cast, np.float32) * scene.brightness
    img += rng.normal(0, scene.noise, img.shape).astype(np.float32)
    img = np.clip(img, 0, 255).astype(np.uint8)
    return img, Truth(items, None if card is None else to_px(card).astype(np.float32), Ht, D, scene.focal_35mm)


def save_photo(path, img: np.ndarray, focal_35mm: Optional[float] = None) -> None:
    """Write a JPEG with the focal length in its EXIF data, as a phone does."""
    exif = Image.Exif()
    if focal_35mm:
        exif.get_ifd(EXIF_IFD)[FOCAL_35MM_TAG] = int(round(focal_35mm))
    Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).save(path, quality=92, exif=exif)
