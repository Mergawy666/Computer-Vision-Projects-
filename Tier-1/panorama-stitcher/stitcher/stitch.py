"""The full pipeline.

    detect + describe -> match all pairs (ratio test) -> RANSAC homographies
    -> image graph: largest component, spanning tree, reference photo, order
    -> focal length + rotations -> planar or cylindrical projection
    -> inverse warping -> gain compensation -> blending -> crop
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from . import graph
from .blend import apply_gains, blend, gain_compensation
from .camera import (CylindricalProjector, PlanarProjector, ProjectionError, angular_span_deg,
                     estimate_focal, rotations_to_ref)
from .config import Config
from .crop import crop
from .features import Features, detect
from .warp import Patch, warp_image


class StitchError(RuntimeError):
    """Raised when the photos cannot be stitched (e.g. no overlap found)."""


@dataclass
class StitchResult:
    pano: np.ndarray
    mask: np.ndarray                      # valid pixels of the (uncropped) canvas
    order: List[int]                      # input indices, left to right
    used: List[int]
    dropped: List[int]                    # photos that did not overlap the rest
    projection: str                       # "planar" | "cylindrical"
    focal: Optional[float]                # estimated focal length in (resized) pixels
    focal_residual: float
    reference: int
    edges: List[graph.Edge]               # every valid overlapping pair
    tree: List[graph.Edge]                # the pairs actually used for alignment
    tried: List[Tuple[int, int, int, int]]
    rotations: Dict[int, np.ndarray]
    H_to_ref: Dict[int, np.ndarray]
    images: List[np.ndarray]              # the (resized) inputs
    features: List[Features]
    patches: Dict[int, Patch]
    canvas_size: Tuple[int, int]
    crop_box: Tuple[int, int, int, int]
    timings: Dict[str, float] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)

    @property
    def kept_fraction(self) -> float:
        x0, y0, x1, y1 = self.crop_box
        return float((self.mask[y0:y1, x0:x1]).sum() / max(self.mask.sum(), 1))


def resize_all(images: Sequence[np.ndarray], max_dim: int) -> List[np.ndarray]:
    """One common scale for every photo, so the focal length is the same in all of them."""
    longest = max(max(im.shape[:2]) for im in images)
    s = min(1.0, max_dim / float(longest))
    if s == 1.0:
        return [im.copy() for im in images]
    return [cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) for im in images]


class Stitcher:
    def __init__(self, cfg: Optional[Config] = None):
        self.cfg = cfg or Config()

    def stitch(self, images: Sequence[np.ndarray]) -> StitchResult:
        cfg = self.cfg
        n = len(images)
        if n < 2:
            raise StitchError("need at least two photos")
        T: Dict[str, float] = {}
        t0 = time.perf_counter()

        imgs = resize_all(images, cfg.max_input_dim)
        feats = [detect(im, cfg) for im in imgs]
        T["features"] = time.perf_counter() - t0

        t1 = time.perf_counter()
        edges, tried = graph.match_all(feats, cfg)
        T["matching"] = time.perf_counter() - t1
        if not edges:
            raise StitchError("no pair of photos overlaps enough (try more overlap or --detector sift)")

        t2 = time.perf_counter()
        comp = graph.largest_component(n, edges)
        if len(comp) < 2:
            raise StitchError("could not connect the photos into one panorama")
        dropped = [i for i in range(n) if i not in comp]
        cedges = [e for e in edges if e.i in comp and e.j in comp]
        tree = graph.max_spanning_tree(comp, cedges)
        ref = graph.choose_reference(comp, tree)
        H_ref, parent, bfs = graph.traverse(ref, comp, tree)

        sizes = {i: (imgs[i].shape[1], imgs[i].shape[0]) for i in range(n)}
        fallback = float(max(max(s) for s in sizes.values()))
        f, resid = estimate_focal(cedges, sizes, fallback)
        R = rotations_to_ref(ref, parent, bfs, tree, f, sizes)
        span = angular_span_deg(R, f, [sizes[k] for k in comp])
        warns: List[str] = []
        if dropped:
            warns.append(f"{len(dropped)} photo(s) did not overlap the others and were left out: {dropped}")
        if len(comp) > 2 and resid > 0.05:
            warns.append("pure-rotation model fits poorly (moving camera or parallax) - expect ghosting")

        proj, mode = None, cfg.projection
        max_px = cfg.max_canvas_px
        want_cyl = mode == "cylindrical" or (mode == "auto" and span > cfg.auto_planar_limit_deg)
        if not want_cyl:
            try:
                proj, name = PlanarProjector(H_ref, sizes, max_px), "planar"
            except ProjectionError as e:
                if mode == "planar":
                    raise StitchError(str(e))
                want_cyl = True
        if want_cyl:
            proj, name = CylindricalProjector(R, f, sizes, max_px), "cylindrical"
        T["geometry"] = time.perf_counter() - t2

        t3 = time.perf_counter()
        patches = {i: warp_image(imgs[i], proj, i) for i in comp}
        T["warp"] = time.perf_counter() - t3

        t4 = time.perf_counter()
        plist = [patches[i] for i in comp]
        size = (proj.canvas_w, proj.canvas_h)
        if cfg.gain and len(plist) > 1:
            apply_gains(plist, gain_compensation(plist))
        pano, mask = blend(plist, size, cfg.blend, cfg.bands)
        T["blend"] = time.perf_counter() - t4

        pano_c, box = crop(pano, mask, cfg.crop)
        order = sorted(comp, key=proj.centre_u)
        T["total"] = time.perf_counter() - t0
        return StitchResult(pano_c, mask, order, list(comp), dropped, name, f, resid, ref, cedges, tree, tried,
                            R, H_ref, imgs, feats, patches, size, box, T, warns)
