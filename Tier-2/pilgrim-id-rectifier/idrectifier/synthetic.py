"""Synthetic test data: fake cards and luggage tags photographed in harsh sun.

Everything printed on the cards is invented. The photo is rendered the way a
camera would see it, so the enhancement stage is tested on something physical
rather than on a grey gradient:

    photo = sRGB( exposure * reflectance * (sky + sun * visibility) + noise )

``visibility`` is 1 in direct sun and 0 in shadow, with a soft penumbra between
them. Sky light is bluish and sunlight is warm, so shadow and sun also differ
in COLOUR, not only in brightness. Bright areas may clip, as on a real phone.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .geometry import order_points
from .whitebalance import linear_to_srgb, srgb_to_linear

KINDS = ("id", "tag")
SHADOWS = ("diagonal", "band", "corner")

FIRST = ["AMINA", "YUSUF", "KHADIJA", "IBRAHIM", "FATIMA", "OMAR", "MARYAM", "BILAL"]
LAST = ["SAMPLE", "EXAMPLE", "TESTER", "SPECIMEN", "DEMO", "PLACEHOLDER"]
COUNTRIES = ["EGYPT", "INDONESIA", "MOROCCO", "TURKEY", "MALAYSIA", "SENEGAL", "PAKISTAN"]
HOTELS = ["PALM COURT", "NORTH GATE", "CEDAR HOUSE", "HILL VIEW", "GARDEN INN"]
# paper colour, header colour (RGB)
THEMES = [((238, 240, 236), (22, 92, 78)), ((226, 236, 244), (28, 62, 120)),
          ((244, 236, 218), (128, 60, 36)), ((232, 242, 226), (44, 96, 44))]


@dataclass
class Scene:
    """One rendered photo together with everything that is known about it."""

    photo: np.ndarray      # BGR photo
    card: np.ndarray       # the flat card, evenly lit (what we try to get back)
    corners: np.ndarray    # (4, 2) TL, TR, BR, BL of the card in the photo
    lines: List[str]       # printed text, one entry per line
    kind: str
    shadow: str
    sun_ratio: float       # how many times brighter the sun is than the sky light

    @property
    def text(self) -> str:
        return "\n".join(self.lines)


def _font(size: int):
    return ImageFont.load_default(size=size)  # bundled with Pillow, same everywhere


def _barcode(draw, box, rng):
    x0, y0, x1, y1 = box
    x = x0
    while x < x1 - 8:
        bar, gap = int(rng.integers(2, 8)), int(rng.integers(3, 8))
        draw.rectangle([x, y0, x + bar, y1], fill=(25, 25, 25))
        x += bar + gap


def make_card(kind: str = "id", seed: int = 0):
    """Return ``(card_bgr, lines)``: a flat, evenly lit, fictional card."""
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}")
    rng = np.random.default_rng(seed)

    def pick(options):
        return options[int(rng.integers(len(options)))]

    paper, accent = pick(THEMES)
    name = f"{pick(FIRST)} {pick(LAST)}"
    country, hotel = pick(COUNTRIES), pick(HOTELS)
    digits = "".join(str(d) for d in rng.integers(0, 10, 12))
    ink = (34, 34, 38)

    if kind == "id":
        w, h = 1012, 638  # ID-1 proportions
        img = Image.new("RGB", (w, h), paper)
        d = ImageDraw.Draw(img)
        d.rectangle([0, 0, w, 116], fill=accent)
        d.text((48, 32), "PILGRIM ID CARD", font=_font(52), fill=(250, 250, 250), stroke_width=1,
               stroke_fill=(250, 250, 250))
        # photo placeholder: a plain silhouette, not a person
        d.rectangle([48, 160, 268, 440], fill=(176, 184, 190))
        d.ellipse([108, 205, 208, 315], fill=(120, 130, 140))
        d.pieslice([78, 330, 238, 540], 180, 360, fill=(120, 130, 140))
        rows = [f"NAME {name}", f"NATION {country}", f"ID NO {digits[:4]} {digits[4:8]}",
                f"GROUP {digits[8:10]} TENT {digits[10:12]}", f"HOTEL {hotel}"]
        for i, row in enumerate(rows):
            d.text((316, 158 + 62 * i), row, font=_font(38), fill=ink)
        _barcode(d, (316, 500, 940, 580), rng)
        lines = ["PILGRIM ID CARD"] + rows
        radius = 34
    else:
        w, h = 560, 980
        img = Image.new("RGB", (w, h), paper)
        d = ImageDraw.Draw(img)
        d.rectangle([0, 170, w, 290], fill=accent)
        d.ellipse([240, 50, 320, 130], fill=(60, 58, 56))  # strap hole
        d.text((44, 202), "LUGGAGE TAG", font=_font(54), fill=(250, 250, 250), stroke_width=1,
               stroke_fill=(250, 250, 250))
        rows = [name, f"FROM {country}", f"FLIGHT PX {digits[:3]}", f"BAG {digits[3:5]} OF {digits[5:7]}",
                f"HOTEL {hotel}", f"TAG {digits[4:8]} {digits[8:12]}"]
        for i, row in enumerate(rows):
            d.text((44, 330 + 72 * i), row, font=_font(38), fill=ink)
        _barcode(d, (44, 800, 510, 920), rng)
        lines = ["LUGGAGE TAG"] + rows
        radius = 40

    mask = Image.new("L", (w, h), 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, w - 1, h - 1], radius, fill=255)
    bgr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
    return np.dstack([bgr, np.array(mask)]), lines


def _background(size, rng):
    """Textured ground: concrete, sand, or dark suitcase fabric (linear BGR)."""
    W, H = size
    base = [(0.20, 0.21, 0.22), (0.17, 0.25, 0.32), (0.035, 0.03, 0.03)][int(rng.integers(3))]
    coarse = cv2.resize(rng.normal(0, 1, (H // 40, W // 40)).astype(np.float32), (W, H),
                        interpolation=cv2.INTER_CUBIC)
    fine = cv2.GaussianBlur(rng.normal(0, 1, (H, W)).astype(np.float32), (0, 0), 1.3)
    tex = np.clip(1 + 0.07 * coarse + 0.22 * fine, 0.4, 1.8)
    return np.float32(base)[None, None] * tex[:, :, None]


def _visibility(size, corners, shadow, rng):
    """Sun visibility map: 1 = direct sun, 0 = full shadow."""
    W, H = size
    centre = corners.mean(axis=0)
    span = float(np.linalg.norm(corners[2] - corners[0]))
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)

    def signed(angle, offset):  # signed distance to a line near the card centre
        n = np.array([np.cos(angle), np.sin(angle)])
        return (xx - centre[0]) * n[0] + (yy - centre[1]) * n[1] - offset * span

    soft = float(rng.uniform(0.006, 0.02)) * span  # penumbra width
    angle = float(rng.uniform(0, 2 * np.pi))
    if shadow == "diagonal":
        dist = signed(angle, rng.uniform(-0.12, 0.12))
    elif shadow == "band":
        dist = np.abs(signed(angle, rng.uniform(-0.1, 0.1))) - rng.uniform(0.09, 0.16) * span
    else:  # corner: shade covers the quadrant between two edges
        dist = np.maximum(signed(angle, rng.uniform(-0.15, 0.0)),
                          signed(angle + np.pi / 2, rng.uniform(-0.15, 0.0)))
    return 1.0 / (1.0 + np.exp(-np.clip(dist / soft, -30, 30)))


def _random_corners(card_wh, size, rng):
    """Tilt, rotate and scale the card like a careless handheld shot."""
    W, H = size
    w, h = card_wh
    scale = rng.uniform(0.60, 0.74) * min(W / w, H / h)
    box = np.array([[-w, -h], [w, -h], [w, h], [-w, h]], dtype=np.float32) * scale / 2
    a = np.radians(rng.uniform(-16, 16))
    box = box @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]], dtype=np.float32)
    box += rng.uniform(-0.07, 0.07, (4, 2)).astype(np.float32) * min(W, H)
    return box + np.float32([W / 2, H / 2]) + rng.uniform(-0.03, 0.03, 2).astype(np.float32) * min(W, H)


def make_scene(kind: str = "id", shadow: str = "diagonal", seed: int = 0,
               sun_ratio: Optional[float] = None, size=None) -> Scene:
    """Render one harsh-light photo. Same arguments -> same photo.

    ``sun_ratio=0`` gives a flat, evenly lit photo (useful as a control).
    """
    if shadow not in SHADOWS:
        raise ValueError(f"shadow must be one of {SHADOWS}")
    rng = np.random.default_rng([seed, KINDS.index(kind), SHADOWS.index(shadow)])
    size = size or ((1600, 1200) if kind == "id" else (1200, 1600))
    W, H = size
    card, lines = make_card(kind, seed)
    h, w = card.shape[:2]
    corners = _random_corners((w, h), size, rng)
    # a clear-sky day gives roughly 5-10x between sun and open shade
    ratio = float(rng.uniform(5.0, 10.0)) if sun_ratio is None else float(sun_ratio)

    src = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype="float32") - 0.5
    M = cv2.getPerspectiveTransform(src, corners)
    warped = cv2.warpPerspective(card, M, size, flags=cv2.INTER_AREA)
    alpha = warped[:, :, 3:].astype(np.float32) / 255
    card_lin = srgb_to_linear(cv2.warpPerspective(card[:, :, :3], M, size, flags=cv2.INTER_LINEAR,
                                                  borderMode=cv2.BORDER_REPLICATE))
    scene = card_lin * alpha + _background(size, rng) * (1 - alpha)

    sun = np.float32([0.80, 0.96, 1.08])  # warm (BGR)
    sky = np.float32([1.22, 1.00, 0.84])  # bluish
    vis = _visibility(size, corners, shadow, rng)[:, :, None].astype(np.float32)
    light = (sky + ratio * sun * vis) / (1 + ratio)
    exposure = float(rng.uniform(0.95, 1.2))  # exposed for the sun, whites may clip
    raw = cv2.GaussianBlur(exposure * scene * light, (0, 0), float(rng.uniform(0.6, 1.0)))
    noise = rng.normal(0, 1, raw.shape).astype(np.float32) * np.sqrt(4e-5 * np.maximum(raw, 0) + 4e-6)
    photo = linear_to_srgb(raw + noise)
    # phones save JPEG
    photo = cv2.imdecode(cv2.imencode(".jpg", photo, [cv2.IMWRITE_JPEG_QUALITY, 90])[1], cv2.IMREAD_COLOR)
    return Scene(photo, card[:, :, :3].copy(), order_points(corners), lines, kind, shadow, ratio)


def make_set(count: int, first_seed: int) -> List[Scene]:
    """``count`` scenes cycling through every kind / shadow combination."""
    combos = [(k, s) for s in SHADOWS for k in KINDS]
    return [make_scene(*combos[i % len(combos)], seed=first_seed + i) for i in range(count)]
