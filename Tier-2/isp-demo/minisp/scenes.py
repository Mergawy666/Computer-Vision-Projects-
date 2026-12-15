"""Procedurally drawn test images, so the repo needs no downloads."""

import cv2
import numpy as np

SIZE = (640, 960)  # height, width


def _grid() -> tuple[np.ndarray, np.ndarray]:
    height, width = SIZE
    y, x = np.mgrid[0:height, 0:width].astype(np.float32)
    return y, x


def _texture(rng: np.random.Generator, scale: int, stretch: int = 1) -> np.ndarray:
    """Smooth random field in [-1, 1]; larger scale means larger blobs.

    stretch > 1 makes the blobs wider than they are tall.
    """
    height, width = SIZE
    shape = (height // scale + 2, width // (scale * stretch) + 2)
    small = rng.uniform(-1, 1, shape).astype(np.float32)
    return cv2.resize(small, (width, height), interpolation=cv2.INTER_CUBIC)


def _finish(image: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(image), 0, 255).astype(np.uint8)


def landscape() -> np.ndarray:
    """Mountains, a lake and flowers: smooth gradients plus saturated detail."""
    rng = np.random.default_rng(1)
    height, width = SIZE
    y, x = _grid()
    sky_t = np.clip(y / 340, 0, 1)[..., None]
    image = (1 - sky_t) * np.array([74, 132, 205]) + sky_t * np.array([250, 214, 170])
    clouds = np.clip(_texture(rng, 42, 5) + 0.5 * _texture(rng, 14, 4) - 0.2, 0, 1)
    image += (clouds * np.clip(1 - y / 300, 0, 1))[..., None] * np.array([130, 100, 60])
    sun = np.hypot(x - 700, y - 225)
    image += np.exp(-((sun / 95) ** 2))[..., None] * np.array([70, 60, 30])
    image = np.where((sun < 30)[..., None], [255, 247, 222], image)

    detail = 0.6 * _texture(rng, 24) + 0.4 * _texture(rng, 7)
    columns = np.arange(width, dtype=np.float32)
    ridges = [
        (270, 60, 190, 0.4, (138, 150, 182)),
        (318, 48, 120, 2.1, (92, 112, 138)),
        (365, 30, 75, 4.0, (52, 84, 78)),
    ]
    for base, height_px, period, phase, color in ridges:
        edge = base - height_px * np.sin(columns / period + phase)
        edge -= 0.35 * height_px * np.sin(columns / (period * 0.31) + phase * 2)
        edge += 4 * detail[200]
        shaded = np.array(color) * (1 + 0.16 * detail[..., None])
        image = np.where((y > edge[None, :])[..., None], shaded, image)

    lake_top, shore = 405, 505 + 10 * np.sin(columns / 80)
    mirror = np.clip(2 * lake_top - y, 0, height - 1)
    ripple = x + 5 * np.sin(y / 2.6 + 2 * _texture(rng, 40))
    reflected = cv2.remap(
        image.astype(np.float32), ripple, mirror, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT
    )
    water = 0.72 * reflected + np.array([8, 22, 34])
    image = np.where((y > lake_top)[..., None], water, image)

    grass = np.array([74, 122, 48]) * (1 + 0.35 * detail[..., None])
    grass = grass * (0.75 + 0.5 * (y[..., None] - 500) / 140)
    image = _finish(np.where((y > shore[None, :])[..., None], grass, image))

    petals = [(226, 52, 60), (250, 204, 46), (240, 240, 236), (166, 74, 190), (242, 130, 40)]
    for _ in range(420):
        px, py = int(rng.integers(0, width)), int(rng.integers(522, height))
        radius = 1.6 + (py - 515) / 26
        cv2.line(image, (px, py), (px, py + int(radius * 3)), (48, 92, 36), 1, cv2.LINE_AA)
        color = petals[int(rng.integers(len(petals)))]
        for angle in np.arange(5) * 2 * np.pi / 5:
            center = (int(px + radius * np.cos(angle)), int(py + radius * np.sin(angle)))
            cv2.circle(image, center, max(1, int(radius * 0.7)), color, -1, cv2.LINE_AA)
        cv2.circle(image, (px, py), max(1, int(radius * 0.5)), (120, 78, 24), -1, cv2.LINE_AA)
    return image


def color_chart() -> np.ndarray:
    """Evenly spaced hues over a gray ramp: the easiest scene to judge colour on."""
    height, width = SIZE
    image = np.full((height, width, 3), 46, np.uint8)
    margin, gap, columns = 30, 14, 8
    cell = (width - 2 * margin - (columns - 1) * gap) // columns
    for row, (saturation, value) in enumerate([(225, 215), (120, 225), (190, 120)]):
        for col in range(columns):
            hsv = np.uint8([[[col * 180 // columns, saturation, value]]])
            color = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)[0, 0].tolist()
            x0, y0 = margin + col * (cell + gap), margin + row * (cell + gap)
            cv2.rectangle(image, (x0, y0), (x0 + cell, y0 + cell), color, -1)
    top = margin + 3 * (cell + gap)
    for col, level in enumerate(np.linspace(20, 245, columns).astype(int)):
        x0 = margin + col * (cell + gap)
        cv2.rectangle(image, (x0, top), (x0 + cell, top + cell), [int(level)] * 3, -1)
    ramp_top = top + cell + gap
    ramp = np.linspace(0, 255, width - 2 * margin)
    image[ramp_top : height - margin, margin : width - margin] = ramp[None, :, None]
    return image


def fine_detail() -> np.ndarray:
    """Zone plate and star target: patterns that expose demosaicing errors."""
    y, x = _grid()
    height, width = SIZE
    middle = height / 2
    radius = np.hypot(x - width / 4, y - middle)
    # Frequency grows with radius and reaches the pixel limit near the edge.
    plate = 0.5 + 0.5 * np.cos(np.pi * radius**2 / (2 * 235))
    plate = np.where(radius < 225, plate, 0.5)
    star_r = np.hypot(x - 3 * width / 4, y - middle)
    angle = np.arctan2(y - middle, x - 3 * width / 4)
    star = np.clip(0.5 + 0.5 * np.sin(48 * angle) * np.clip(star_r / 12, 0, 4), 0, 1)
    star = np.where((star_r < 225) & (star_r > 8), star, 0.5)
    return _finish(np.where(x < width / 2, plate, star)[..., None] * np.full(3, 215.0) + 20)


SCENES = {"landscape": landscape, "color_chart": color_chart, "fine_detail": fine_detail}
