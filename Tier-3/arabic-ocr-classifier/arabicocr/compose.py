"""Build text lines from isolated letters, with ground truth, and score them.

AHCD has no word images, so the segmenter is measured on lines assembled from
real handwritten AHCD letters placed on an unevenly lit, noisy "page".
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .segment import SegmentationResult, connected_components


@dataclass
class Line:
    image: np.ndarray  # grayscale page, dark ink on light paper
    owner: np.ndarray  # int32 ground truth: letter index (reading order) or -1
    labels: list[int]  # class 0..27 in reading order (right to left)


def compose_line(
    letters: np.ndarray,
    labels: list[int],
    rng: np.random.Generator,
    gap: float = 0.15,
    upscale: int = 3,
    degrade: bool = True,
) -> Line:
    """Place 32x32 letters (white on black) right to left.

    gap: space between neighbouring ink boxes as a fraction of the tile. With a
    negative gap letters overhang each other, like a sweeping reh, but only as
    far as their strokes stay apart (touching letters are cursive, not isolated).
    """
    side = letters.shape[1] * upscale
    crops = []
    for im in letters:
        big = cv2.resize(im, (side, side), interpolation=cv2.INTER_CUBIC)
        ys, xs = np.nonzero(big > 60)
        crops.append(big[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1])
    margin = side // 3
    width = 2 * margin + sum(c.shape[1] for c in crops) + int(side * abs(gap) * len(crops)) + side
    height = 2 * margin + side + side // 4
    ink = np.zeros((height, width), np.uint8)
    owner = np.full((height, width), -1, np.int32)
    occupied = np.zeros((height, width), np.uint8)
    clearance = np.ones((4 * upscale + 1,) * 2, np.uint8)
    x = width - margin
    for i, crop in enumerate(crops):
        h, w = crop.shape
        x -= w
        y = (height - h) // 2 + int(rng.integers(-side // 16, side // 16 + 1))
        # Slide left until no stroke comes closer than the clearance.
        while x > 0 and np.any((occupied[y : y + h, x : x + w] > 0) & (crop > 60)):
            x -= 1
        region = ink[y : y + h, x : x + w]
        np.maximum(region, crop, out=region)
        occupied = cv2.dilate((ink > 60).astype(np.uint8), clearance)
        owner[y : y + h, x : x + w][crop > 110] = i
        x -= int(side * (gap + rng.uniform(-0.04, 0.04)))
    left = max(0, np.nonzero(ink.any(axis=0))[0].min() - margin)
    ink, owner = ink[:, left:], owner[:, left:]
    page = 235.0 - ink.astype(np.float32) * 0.75
    if degrade:
        h, w = ink.shape
        corner = rng.uniform(0.6, 1.0, size=(2, 2)).astype(np.float32)
        page *= cv2.resize(corner, (w, h), interpolation=cv2.INTER_LINEAR)
        page = cv2.GaussianBlur(page, (0, 0), rng.uniform(0.3, 1.0))
        page += rng.normal(0, rng.uniform(1, 6), size=page.shape).astype(np.float32)
    return Line(np.clip(page, 0, 255).astype(np.uint8), owner, [int(c) for c in labels])


def random_line(
    images: np.ndarray, labels: np.ndarray, rng: np.random.Generator, **kwargs
) -> Line:
    usable = np.flatnonzero(images.reshape(len(images), -1).max(axis=1) > 127)  # AHCD has blanks
    pick = rng.choice(usable, size=int(rng.integers(4, 9)), replace=False)
    return compose_line(images[pick], [int(c) for c in labels[pick]], rng, **kwargs)


def match_glyphs(line: Line, result: SegmentationResult, min_area: int = 20) -> list[int]:
    """For every true letter: index of the glyph that holds exactly that letter
    (all its strokes and dots, and nothing of any other letter), else -1."""
    pieces: list[tuple[int, int]] = []  # (true letter, predicted glyph)
    for i in range(len(line.labels)):
        parts, comps = connected_components((line.owner == i).astype(np.uint8) * 255)
        for c in comps:
            if c.area < min_area:
                continue
            votes = result.owner[parts == c.label]
            values, counts = np.unique(votes, return_counts=True)
            pieces.append((i, int(values[counts.argmax()])))
    matches = []
    for i in range(len(line.labels)):
        mine = {g for letter, g in pieces if letter == i}
        glyph = next(iter(mine)) if len(mine) == 1 else -1
        shared = any(g == glyph and letter != i for letter, g in pieces)
        matches.append(-1 if shared else glyph)
    return matches


def edit_distance(a: list[int], b: list[int]) -> int:
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        previous, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            previous, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, previous + (x != y))
    return row[-1]
