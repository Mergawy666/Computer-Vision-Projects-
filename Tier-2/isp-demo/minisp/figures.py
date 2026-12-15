"""Compose labelled image grids for the README."""

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

_BACKGROUND, _TEXT, _MUTED = (24, 26, 30), (240, 241, 243), (165, 170, 178)
_GAP = 16


def crop(image: np.ndarray, center: tuple[float, float], size: int) -> np.ndarray:
    """Square crop around a centre given as (x, y) fractions of the image."""
    height, width = image.shape[:2]
    x0 = int(np.clip(center[0] * width - size / 2, 0, width - size)) // 2 * 2
    y0 = int(np.clip(center[1] * height - size / 2, 0, height - size)) // 2 * 2
    return image[y0 : y0 + size, x0 : x0 + size]


def label_grid(
    rows: list[list[np.ndarray]],
    titles: list[list[str]],
    subtitles: list[list[str]],
    heading: str,
    cell_width: int = 480,
) -> np.ndarray:
    """Lay images out in rows, each with a title and a smaller subtitle."""
    cells = []
    for row in rows:
        resized = []
        for image in row:
            height = round(image.shape[0] * cell_width / image.shape[1])
            enlarging = cell_width > image.shape[1]
            method = cv2.INTER_NEAREST if enlarging else cv2.INTER_AREA
            resized.append(cv2.resize(image, (cell_width, height), interpolation=method))
        cells.append(resized)

    columns, caption, top = max(map(len, rows)), 62, 76
    total_w = columns * cell_width + (columns + 1) * _GAP
    total_h = top + sum(max(c.shape[0] for c in row) + caption + _GAP for row in cells)
    canvas = Image.new("RGB", (total_w, total_h), _BACKGROUND)
    draw = ImageDraw.Draw(canvas)
    big, mid, small = (ImageFont.load_default(s) for s in (32, 23, 18))
    draw.text((_GAP, 20), heading, _TEXT, font=big)
    y = top
    for row, row_titles, row_subs in zip(cells, titles, subtitles):
        for col, (image, title, sub) in enumerate(zip(row, row_titles, row_subs)):
            x = _GAP + col * (cell_width + _GAP)
            draw.text((x, y), title, _TEXT, font=mid)
            draw.text((x, y + 30), sub, _MUTED, font=small)
            canvas.paste(Image.fromarray(image), (x, y + caption - 4))
        y += max(c.shape[0] for c in row) + caption + _GAP
    return np.asarray(canvas)
