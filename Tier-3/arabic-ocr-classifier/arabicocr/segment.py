"""Classical preprocessing and character segmentation with dot grouping.

grayscale -> polarity -> illumination flattening -> Gaussian blur -> Otsu
-> morphological clean-up -> connected components -> bodies vs marks
-> every mark joins one body -> letters, read right to left.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .config import GLYPH_BOX, IMAGE_SIZE, SEGMENT, SegmentConfig

METHODS = ("cc", "projection")


@dataclass
class Component:
    label: int
    x: int
    y: int
    w: int
    h: int
    area: int
    cx: float
    cy: float

    @property
    def size(self) -> int:
        return max(self.w, self.h)


@dataclass
class Glyph:
    """One segmented letter."""

    bbox: tuple[int, int, int, int]  # x, y, w, h in SegmentationResult.gray
    tile: np.ndarray  # 32x32 uint8, white ink on black: the CNN input
    line: int
    n_marks: int


@dataclass
class SegmentationResult:
    gray: np.ndarray  # the (possibly downscaled) input
    ink: np.ndarray  # soft ink map, strokes bright
    binary: np.ndarray  # 0/255, strokes white
    glyphs: list[Glyph] = field(default_factory=list)  # reading order
    owner: np.ndarray | None = None  # int32, index into glyphs or -1
    stroke_width: float = 0.0


# --------------------------------------------------------------------------
# 1. Preprocessing
# --------------------------------------------------------------------------
def to_gray(image: np.ndarray) -> np.ndarray:
    if image is None or image.size == 0:
        raise ValueError("empty image")
    if image.dtype != np.uint8:
        raise ValueError(f"expected a uint8 image, got {image.dtype}")
    if image.ndim == 2:
        return image
    if image.ndim == 3 and image.shape[2] == 1:
        return image[:, :, 0]
    if image.ndim == 3 and image.shape[2] == 4:
        alpha = image[:, :, 3:4].astype(np.float32) / 255.0  # onto white paper
        image = (image[:, :, :3] * alpha + 255.0 * (1 - alpha)).astype(np.uint8)
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"unsupported image shape {image.shape}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def _dark_detail(gray: np.ndarray, cfg: SegmentConfig) -> np.ndarray:
    """Dark strokes as a bright map, with the local paper level divided out.

    A closing wider than any stroke erases the ink and leaves the paper. It is
    computed at quarter size because the background is smooth.
    """
    h, w = gray.shape
    scale = 4 if min(h, w) >= 64 else 1
    small = cv2.resize(gray, (max(1, w // scale), max(1, h // scale)), interpolation=cv2.INTER_AREA)
    k = max(9, int(cfg.background_kernel_frac * max(small.shape))) | 1
    small = cv2.morphologyEx(small, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    small = cv2.GaussianBlur(small, (k, k), 0)
    background = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    return 255 - cv2.divide(gray, np.maximum(background, 1), scale=255)


def ink_is_bright(gray: np.ndarray, cfg: SegmentConfig = SEGMENT) -> bool:
    """Light writing on a dark page?

    A global threshold is fooled by shadows. Instead both readings are
    binarised: the right one gives thin strokes, the wrong one gives the fat
    halo of paper around them, so the reading with less ink wins.
    """
    f = min(1.0, 600 / max(gray.shape))
    small = cv2.resize(gray, None, fx=f, fy=f, interpolation=cv2.INTER_AREA) if f < 1 else gray
    # Extend the paper so that a tight crop does not cut the halo off.
    pad = max(8, int(0.1 * max(small.shape)))
    small = cv2.copyMakeBorder(small, pad, pad, pad, pad, cv2.BORDER_REPLICATE)

    def ink_area(page: np.ndarray) -> int:
        detail = _dark_detail(page, cfg)
        return cv2.countNonZero(
            cv2.threshold(detail, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]
        )

    return ink_area(255 - small) < ink_area(small)


def ink_map(gray: np.ndarray, cfg: SegmentConfig = SEGMENT) -> np.ndarray:
    """Soft ink image: strokes bright on a near-zero, evenly lit background."""
    if ink_is_bright(gray, cfg):
        gray = 255 - gray
    return _dark_detail(gray, cfg) if cfg.flatten_illumination else 255 - gray


def binarize(ink: np.ndarray, cfg: SegmentConfig = SEGMENT) -> np.ndarray:
    """Gaussian blur -> Otsu -> morphological clean-up. Strokes come out white."""
    blurred = cv2.GaussianBlur(ink, (cfg.blur_ksize | 1, cfg.blur_ksize | 1), 0)
    # Otsu always finds "two classes", even in pure paper noise.
    if float(blurred.max()) - float(np.median(blurred)) < cfg.min_contrast:
        return np.zeros_like(ink)
    _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    # Closing repairs hairline breaks. Opening is deliberately not used: a dot
    # can be as small as the kernel, and losing it changes the letter. Specks
    # are removed later by area, relative to the measured stroke width.
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (cfg.morph_ksize, cfg.morph_ksize))
    return cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)


def stroke_width(binary: np.ndarray) -> float:
    """Median stroke width from the ridge of the distance transform."""
    if not binary.any():
        return 0.0
    padded = cv2.copyMakeBorder(binary, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    dist = cv2.distanceTransform(padded, cv2.DIST_L2, 5)
    ridge = (dist > 0) & (dist >= cv2.dilate(dist, np.ones((3, 3), np.uint8)) - 1e-6)
    return float(max(1.0, 2.0 * np.median(dist[ridge]) - 1.0))


# --------------------------------------------------------------------------
# 2. Lines and components
# --------------------------------------------------------------------------
def runs(active: np.ndarray) -> list[tuple[int, int]]:
    """Half-open [start, end) intervals where a 1-D boolean profile is true."""
    edges = np.flatnonzero(np.diff(np.concatenate(([0], active.astype(np.int8), [0]))))
    return [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2])]


def find_lines(binary: np.ndarray, cfg: SegmentConfig = SEGMENT) -> list[tuple[int, int]]:
    """Text lines from the horizontal projection profile.

    A row of dots can form a band of its own, so a band much shorter than the
    tallest one is merged into its nearest neighbour.
    """
    bands = [list(r) for r in runs(binary.any(axis=1))]
    if not bands:
        return []
    tallest = max(b - a for a, b in bands)
    while len(bands) > 1:
        i = min(range(len(bands)), key=lambda j: bands[j][1] - bands[j][0])
        if bands[i][1] - bands[i][0] >= cfg.line_merge_ratio * tallest:
            break
        gaps = {}
        if i > 0:
            gaps[i - 1] = bands[i][0] - bands[i - 1][1]
        if i + 1 < len(bands):
            gaps[i + 1] = bands[i + 1][0] - bands[i][1]
        j = min(gaps, key=gaps.get)
        lo, hi = min(i, j), max(i, j)
        bands[lo : hi + 1] = [[bands[lo][0], bands[hi][1]]]
    return [(a, b) for a, b in bands]


def connected_components(binary: np.ndarray) -> tuple[np.ndarray, list[Component]]:
    n, labels, stats, centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)
    comps = [
        Component(i, *(int(v) for v in stats[i]), *(float(v) for v in centroids[i]))
        for i in range(1, n)
    ]
    return labels, comps


# --------------------------------------------------------------------------
# 3. Dot / diacritic grouping
# --------------------------------------------------------------------------
def column_cells(comps: list[Component]) -> list[list[Component]]:
    """Projection-profile cells: components linked by overlapping columns.
    Two cells are always separated by at least one empty column."""
    cells: list[list[Component]] = []
    right = -1
    for c in sorted(comps, key=lambda c: c.x):
        if cells and c.x < right:
            cells[-1].append(c)
        else:
            cells.append([c])
        right = max(right, c.x + c.w)
    return cells


def split_bodies_and_marks(
    comps: list[Component], cfg: SegmentConfig = SEGMENT
) -> tuple[list[Component], list[Component]]:
    """Separate letter bodies from dots, hamzas and other small marks.

    The test uses the longest side rather than the area: an alef has little ink
    but is as tall as its neighbours, while a blob of merged dots is compact.
    Letter sizes vary, so there are two thresholds: a component that stands
    alone in its columns is accepted as a (small) letter at a lower size.
    """
    if not comps:
        return [], []
    largest = max(c.area for c in comps)
    letter_size = float(np.median([c.size for c in comps if c.area >= 0.3 * largest]))
    bodies = [c for c in comps if c.size >= cfg.mark_size_ratio * letter_size]
    for cell in column_cells(comps):
        if not any(c in bodies for c in cell):
            biggest = max(cell, key=lambda c: c.size)
            if biggest.size >= cfg.lone_body_ratio * letter_size:
                bodies.append(biggest)
    return bodies, [c for c in comps if c not in bodies]


def _contour_points(labels: np.ndarray, comp: Component) -> np.ndarray:
    """Boundary pixels of one component as an (n, 2) float array of x, y."""
    roi = labels[comp.y : comp.y + comp.h, comp.x : comp.x + comp.w] == comp.label
    contours, _ = cv2.findContours(
        roi.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE, offset=(comp.x, comp.y)
    )
    return np.concatenate([c.reshape(-1, 2) for c in contours]).astype(np.float32)


def group_marks(
    labels: np.ndarray,
    bodies: list[Component],
    marks: list[Component],
    cfg: SegmentConfig = SEGMENT,
) -> list[list[Component]]:
    """Attach every mark to exactly one body.

    cost = distance from the mark to the nearest *ink* of the body
         + weight * horizontal offset between the mark and the body's centre

    Ink distance alone fails when the tail of a neighbour sweeps under a dot;
    the horizontal term pulls the dot back to the letter it is centred on. An
    empty column is stronger evidence than either distance, so a mark only
    leaves its projection cell when that cell holds no body.
    """
    groups = [[b] for b in bodies]
    if not bodies:
        return [[m] for m in marks]
    outlines = [_contour_points(labels, b) for b in bodies]
    cell_of = {c.label: i for i, cell in enumerate(column_cells(bodies + marks)) for c in cell}
    for m in marks:
        same_cell = [cell_of[b.label] == cell_of[m.label] for b in bodies]
        point = np.array([m.cx, m.cy], np.float32)
        costs = []
        for b, outline, near in zip(bodies, outlines, same_cell):
            if any(same_cell) and not near:
                costs.append(np.inf)
                continue
            ink = float(np.sqrt(((outline - point) ** 2).sum(axis=1).min()))
            costs.append(ink + cfg.mark_dx_weight * abs(m.cx - (b.x + b.w / 2)))
        groups[int(np.argmin(costs))].append(m)
    return groups


def merge_stacked_bodies(
    bodies: list[Component], cfg: SegmentConfig = SEGMENT
) -> list[list[Component]]:
    """Re-join letters whose pen stroke is broken (tah's stem, kaf's bar): two
    bodies that share most of their columns belong to the same letter."""
    groups: list[list[Component]] = []
    for b in sorted(bodies, key=lambda c: -c.w):
        for g in groups:
            x0, x1 = min(c.x for c in g), max(c.x + c.w for c in g)
            shared = min(x1, b.x + b.w) - max(x0, b.x)
            if shared >= cfg.body_overlap_merge * b.w:
                g.append(b)
                break
        else:
            groups.append([b])
    return groups


# --------------------------------------------------------------------------
# 4. Cursive splitting (experimental)
# --------------------------------------------------------------------------
def cursive_cuts(body: np.ndarray, stroke: float, cfg: SegmentConfig = SEGMENT) -> list[int]:
    """Cut columns for a connected word part, from its projection profile.

    A column is a candidate link when its ink is one stroke thick, is a single
    run, and lies on the baseline (the strongest row of the horizontal profile).
    """
    mask = body > 0
    h, w = mask.shape
    if w < 2:
        return []
    rows = cv2.GaussianBlur(mask.sum(axis=1).astype(np.float32).reshape(-1, 1), (1, 3), 0).ravel()
    baseline = int(np.argmax(rows))
    count = mask.sum(axis=0)
    top = mask.argmax(axis=0)
    bottom = h - 1 - mask[::-1].argmax(axis=0)
    link = (
        (count > 0)
        & (count <= cfg.link_thickness * stroke)
        & (bottom - top + 1 == count)
        & (np.abs((top + bottom) / 2 - baseline) <= stroke)
    )
    min_piece = cfg.min_piece_frac * h
    cuts: list[int] = []
    for a, b in runs(link):
        cut = (a + b) // 2
        previous = cuts[-1] if cuts else 0
        if a > 0 and b < w and cut - previous >= min_piece and w - cut >= min_piece:
            cuts.append(cut)
    return cuts


def _split_cursive(
    labels: np.ndarray, comps: list[Component], stroke: float, cfg: SegmentConfig
) -> tuple[np.ndarray, list[Component]]:
    bodies, _ = split_bodies_and_marks(comps, cfg)
    separated = (labels > 0).astype(np.uint8) * 255
    for b in bodies:
        roi = (labels[b.y : b.y + b.h, b.x : b.x + b.w] == b.label).astype(np.uint8)
        for cut in cursive_cuts(roi, stroke, cfg):
            column = separated[b.y : b.y + b.h, b.x + cut]
            column[roi[:, cut] > 0] = 0
    return connected_components(separated)


# --------------------------------------------------------------------------
# 5. CNN tiles and the full pipeline
# --------------------------------------------------------------------------
def normalize_glyph(ink: np.ndarray, threshold: int = 50) -> np.ndarray:
    """Tight crop -> longest side 26 px -> centred on a 32x32 black tile.

    The same function prepares the AHCD training images and the crops found by
    the segmenter, so both reach the CNN with identical size and position.
    """
    tile = np.zeros((IMAGE_SIZE, IMAGE_SIZE), np.uint8)
    peak = int(ink.max()) if ink.size else 0
    if peak == 0:
        return tile
    ys, xs = np.nonzero(ink >= min(threshold, peak))
    crop = ink[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    h, w = crop.shape
    scale = GLYPH_BOX / max(h, w)
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    crop = cv2.resize(crop, size, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    crop = cv2.normalize(crop, None, 0, 255, cv2.NORM_MINMAX) if crop.min() < crop.max() else crop
    y, x = (IMAGE_SIZE - size[1]) // 2, (IMAGE_SIZE - size[0]) // 2
    tile[y : y + size[1], x : x + size[0]] = crop
    return tile


def segment_image(
    image: np.ndarray,
    method: str = "cc",
    cursive: bool = False,
    cfg: SegmentConfig = SEGMENT,
) -> SegmentationResult:
    """Segment a page, line or word into letters in right-to-left order.

    method   "cc": connected components + mark grouping (default).
             "projection": cut every line at empty columns (baseline method).
    cursive  also cut joined letters at baseline links (experimental).
    """
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, got {method!r}")
    gray = to_gray(image)
    if max(gray.shape) > cfg.max_side:
        f = cfg.max_side / max(gray.shape)
        gray = cv2.resize(gray, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    ink = ink_map(gray, cfg)
    binary = binarize(ink, cfg)
    stroke = stroke_width(binary)
    labels, comps = connected_components(binary)
    specks = [c for c in comps if c.area < max(3.0, cfg.speck_stroke_frac * stroke**2)]
    if specks:
        binary[np.isin(labels, [c.label for c in specks])] = 0
        labels, comps = connected_components(binary)
    result = SegmentationResult(gray, ink, binary, stroke_width=stroke)
    result.owner = np.full(gray.shape, -1, np.int32)
    if not comps:
        return result

    lines = find_lines(binary, cfg)
    if cursive:
        labels, comps = _split_cursive(labels, comps, stroke, cfg)

    for line_no, (top, bottom) in enumerate(lines):
        members = [c for c in comps if top <= c.cy < bottom]
        if method == "cc":
            groups = _group_by_components(labels, members, cfg)
        else:
            groups = _group_by_projection(binary[top:bottom], members)
        # Arabic reads right to left: sort by the centre of the letter body.
        groups.sort(key=lambda g: -(g[0].x + g[0].w / 2))
        for group in groups:
            _add_glyph(result, labels, group, line_no)
    return result


def _group_by_components(
    labels: np.ndarray, comps: list[Component], cfg: SegmentConfig
) -> list[list[Component]]:
    bodies, marks = split_bodies_and_marks(comps, cfg)
    with_marks = {g[0].label: g for g in group_marks(labels, bodies, marks, cfg)}
    return [
        [c for c in stack] + [m for b in stack for m in with_marks[b.label][1:]]
        for stack in merge_stacked_bodies(bodies, cfg)
    ]


def _group_by_projection(line: np.ndarray, comps: list[Component]) -> list[list[Component]]:
    groups = []
    for a, b in runs(line.any(axis=0)):
        inside = [c for c in comps if a <= c.cx < b]
        if inside:
            groups.append(sorted(inside, key=lambda c: -c.area))
    return groups


def _add_glyph(
    result: SegmentationResult, labels: np.ndarray, group: list[Component], line: int
) -> None:
    x0, y0 = min(c.x for c in group), min(c.y for c in group)
    x1, y1 = max(c.x + c.w for c in group), max(c.y + c.h for c in group)
    # Look one pixel beyond the box to keep the soft edge of the strokes.
    h, w = labels.shape
    xa, ya, xb, yb = max(0, x0 - 1), max(0, y0 - 1), min(w, x1 + 1), min(h, y1 + 1)
    mask = np.isin(labels[ya:yb, xa:xb], [c.label for c in group])
    result.owner[ya:yb, xa:xb][mask] = len(result.glyphs)
    soft = cv2.dilate(mask.astype(np.uint8), np.ones((3, 3), np.uint8))
    tile = normalize_glyph(result.ink[ya:yb, xa:xb] * soft)
    result.glyphs.append(Glyph((x0, y0, x1 - x0, y1 - y0), tile, line, len(group) - 1))
