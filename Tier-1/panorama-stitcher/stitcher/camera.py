"""Rotating-camera model: focal length, rotations, and the two projections.

A hand-held panorama is (almost) a pure rotation about the camera centre, so
every pairwise homography has the form  H = K R K^-1.  That lets us
  1. estimate the focal length f (the only f that makes K^-1 H K a rotation),
  2. recover each photo's rotation R, and
  3. paint the panorama on a CYLINDER instead of a plane - essential once the
     field of view passes ~90 degrees, where a flat panorama blows up.

Both projections expose the same interface and use INVERSE mapping: for every
output pixel we compute where it comes from in the source photo.
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import numpy as np

from .graph import Edge, edge_homography


class ProjectionError(RuntimeError):
    pass


def K_matrix(f: float, size: Tuple[int, int]) -> np.ndarray:
    return np.array([[f, 0, size[0] / 2.0], [0, f, size[1] / 2.0], [0, 0, 1.0]])


def _rotation_error(H: np.ndarray, Ki: np.ndarray, Kj: np.ndarray) -> float:
    M = np.linalg.inv(Ki) @ H @ Kj
    d = np.linalg.det(M)
    if d <= 1e-12:
        return 10.0
    M = M / np.cbrt(d)
    return float(np.linalg.norm(M.T @ M - np.eye(3)) ** 2)


def estimate_focal(edges: Sequence[Edge], sizes: Sequence[Tuple[int, int]], fallback: float) -> Tuple[float, float]:
    """1-D search for the focal length (pixels) that makes every K^-1 H K a rotation.

    Returns ``(f, residual)``; a large residual means the pure-rotation model
    does not fit (e.g. only two photos with a tiny rotation) and ``f`` is a guess.
    """
    if not edges:
        return fallback, float("inf")
    w = np.array([e.inliers for e in edges], float)
    w /= w.sum()

    def cost(f: float) -> float:
        return sum(wi * _rotation_error(e.H, K_matrix(f, sizes[e.i]), K_matrix(f, sizes[e.j]))
                   for wi, e in zip(w, edges))

    lo, hi = 0.3 * fallback, 6.0 * fallback
    grid = np.geomspace(lo, hi, 90)
    costs = [cost(f) for f in grid]
    k = int(np.argmin(costs))
    a, b = grid[max(k - 1, 0)], grid[min(k + 1, len(grid) - 1)]
    g = (np.sqrt(5) - 1) / 2                      # golden-section refinement
    c, d = b - g * (b - a), a + g * (b - a)
    for _ in range(40):
        if cost(c) < cost(d):
            b = d
        else:
            a = c
        c, d = b - g * (b - a), a + g * (b - a)
    f = (a + b) / 2
    return float(f), cost(f)


def nearest_rotation(M: np.ndarray) -> np.ndarray:
    U, _, Vt = np.linalg.svd(M)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        R = U @ np.diag([1, 1, -1]) @ Vt
    return R


def rotations_to_ref(ref: int, parent: Dict[int, Optional[int]], order: Sequence[int],
                     tree: Sequence[Edge], f: float, sizes) -> Dict[int, np.ndarray]:
    """Rotation of every camera relative to the reference (cam rays -> reference frame)."""
    by_pair = {frozenset((e.i, e.j)): e for e in tree}
    R = {ref: np.eye(3)}
    for node in order:
        p = parent[node]
        if p is None:
            continue
        H = edge_homography(by_pair[frozenset((p, node))], p, node)       # child -> parent pixels
        M = np.linalg.inv(K_matrix(f, sizes[p])) @ H @ K_matrix(f, sizes[node])
        M = M / np.cbrt(np.linalg.det(M))
        R[node] = R[p] @ nearest_rotation(M)
    return R


def angular_span_deg(R: Dict[int, np.ndarray], f: float, sizes) -> float:
    """Total horizontal field of view covered by the series (axis spread + one photo's FOV)."""
    axes = np.array([R[k][:, 2] for k in R])
    cosang = np.clip(axes @ axes.T, -1, 1)
    spread = np.degrees(np.arccos(cosang)).max()
    fov = max(2 * np.degrees(np.arctan(s[0] / (2 * f))) for s in sizes)
    return float(spread + fov)


# ------------------------------------------------------------ projections ---
def _border(w: int, h: int, n: int = 60) -> np.ndarray:
    t = np.linspace(0, 1, n)
    top = np.c_[t * (w - 1), np.zeros(n)]
    bot = np.c_[t * (w - 1), np.full(n, h - 1)]
    left = np.c_[np.zeros(n), t * (h - 1)]
    right = np.c_[np.full(n, w - 1), t * (h - 1)]
    return np.vstack([top, bot, left, right])


class Projector:
    """Maps between source photos and the output canvas."""
    canvas_w: int
    canvas_h: int
    scale: float

    def _setup(self, uv: np.ndarray, max_px: int) -> None:
        u0, v0 = uv.min(axis=0)
        u1, v1 = uv.max(axis=0)
        area = max((u1 - u0) * (v1 - v0), 1.0)
        self.scale = float(min(1.0, np.sqrt(max_px / area)))
        self.u0, self.v0 = float(u0), float(v0)
        self.canvas_w = int(np.ceil((u1 - u0) * self.scale)) + 1
        self.canvas_h = int(np.ceil((v1 - v0) * self.scale)) + 1

    def bbox(self, i: int, pad: int = 3) -> Tuple[int, int, int, int]:
        c = (self.forward(i, _border(*self.sizes[i])) - np.array([self.u0, self.v0])) * self.scale
        x0 = max(int(np.floor(c[:, 0].min())) - pad, 0)
        y0 = max(int(np.floor(c[:, 1].min())) - pad, 0)
        x1 = min(int(np.ceil(c[:, 0].max())) + pad + 1, self.canvas_w)
        y1 = min(int(np.ceil(c[:, 1].max())) + pad + 1, self.canvas_h)
        return x0, y0, x1, y1

    def inverse_map(self, i: int, x0: int, y0: int, x1: int, y1: int):
        xs, ys = np.meshgrid(np.arange(x0, x1, dtype=np.float64), np.arange(y0, y1, dtype=np.float64))
        u = xs / self.scale + self.u0
        v = ys / self.scale + self.v0
        sx, sy, ok = self.backward(i, u, v)
        w, h = self.sizes[i]
        valid = ok & (sx >= 0) & (sx <= w - 1) & (sy >= 0) & (sy <= h - 1)
        sx = np.where(valid, sx, -1).astype(np.float32)
        sy = np.where(valid, sy, -1).astype(np.float32)
        return sx, sy, valid

    def centre_u(self, i: int) -> float:
        w, h = self.sizes[i]
        return float(self.forward(i, np.array([[w / 2.0, h / 2.0]]))[0, 0])


class PlanarProjector(Projector):
    """Every photo warped onto the plane of the reference photo with H (inverse mapping)."""

    def __init__(self, H_to_ref: Dict[int, np.ndarray], sizes: Dict[int, Tuple[int, int]], max_px: int):
        self.H, self.sizes = H_to_ref, sizes
        self.Hinv = {k: np.linalg.inv(v) for k, v in H_to_ref.items()}
        pts = []
        for k in H_to_ref:
            w, h = sizes[k]
            corners = np.array([[0, 0, 1], [w, 0, 1], [w, h, 1], [0, h, 1]], float) @ H_to_ref[k].T
            if (corners[:, 2] < 0.05).any():
                raise ProjectionError("a photo falls (nearly) at infinity on the reference plane - use cylindrical")
            pts.append(corners[:, :2] / corners[:, 2:3])
        uv = np.vstack(pts)
        span = uv.max(axis=0) - uv.min(axis=0)
        tot = sum(w * h for w, h in sizes.values())
        if span[0] * span[1] > 6 * tot:
            raise ProjectionError("planar panorama would be extremely stretched - use cylindrical")
        self._setup(uv, max_px)

    def forward(self, i, pts):
        p = np.c_[pts, np.ones(len(pts))] @ self.H[i].T
        return p[:, :2] / p[:, 2:3]

    def backward(self, i, u, v):
        P = np.stack([u.ravel(), v.ravel(), np.ones(u.size)], 0)
        q = self.Hinv[i] @ P
        ok = np.abs(q[2]) > 1e-9
        qz = np.where(ok, q[2], 1.0)
        return (q[0] / qz).reshape(u.shape), (q[1] / qz).reshape(u.shape), ok.reshape(u.shape)


class CylindricalProjector(Projector):
    """Rays are rotated into the reference frame and unrolled onto a cylinder of radius f."""

    def __init__(self, R: Dict[int, np.ndarray], f: float, sizes: Dict[int, Tuple[int, int]], max_px: int):
        self.R, self.f, self.sizes = R, f, sizes
        uv = np.vstack([self.forward(k, _border(*sizes[k])) for k in R])
        self._setup(uv, max_px)

    def forward(self, i, pts):
        w, h = self.sizes[i]
        rays = np.c_[(pts[:, 0] - w / 2) / self.f, (pts[:, 1] - h / 2) / self.f, np.ones(len(pts))] @ self.R[i].T
        theta = np.arctan2(rays[:, 0], rays[:, 2])
        hh = rays[:, 1] / np.hypot(rays[:, 0], rays[:, 2])
        return np.c_[self.f * theta, self.f * hh]

    def backward(self, i, u, v):
        theta, hh = u / self.f, v / self.f
        ray = np.stack([np.sin(theta), hh, np.cos(theta)], -1) @ self.R[i]       # = R^T @ ray
        ok = ray[..., 2] > 1e-3
        z = np.where(ok, ray[..., 2], 1.0)
        w, h = self.sizes[i]
        return self.f * ray[..., 0] / z + w / 2, self.f * ray[..., 1] / z + h / 2, ok
