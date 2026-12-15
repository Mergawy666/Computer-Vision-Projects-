"""Step 3: homography estimation with RANSAC.

``find_homography`` can use OpenCV or the from-scratch implementation below
(normalised DLT + RANSAC), so the maths is visible and testable.
"""

from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np

from .config import Config


def project(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Apply a homography to (N, 2) points."""
    p = np.c_[pts, np.ones(len(pts))] @ H.T
    return p[:, :2] / p[:, 2:3]


def _normalise(pts: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    c = pts.mean(axis=0)
    d = np.sqrt(((pts - c) ** 2).sum(axis=1)).mean()
    s = np.sqrt(2) / max(d, 1e-12)
    T = np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1]])
    return np.c_[pts, np.ones(len(pts))] @ T.T, T


def dlt(src: np.ndarray, dst: np.ndarray) -> Optional[np.ndarray]:
    """Normalised direct linear transform: least-squares H with dst ~ H @ src."""
    if len(src) < 4:
        return None
    ps, Ts = _normalise(src.astype(np.float64))
    pd, Td = _normalise(dst.astype(np.float64))
    A = []
    for (x, y, _), (u, v, _) in zip(ps, pd):
        A.append([-x, -y, -1, 0, 0, 0, u * x, u * y, u])
        A.append([0, 0, 0, -x, -y, -1, v * x, v * y, v])
    _, _, Vt = np.linalg.svd(np.array(A))
    H = np.linalg.inv(Td) @ Vt[-1].reshape(3, 3) @ Ts
    return H / H[2, 2] if abs(H[2, 2]) > 1e-12 else None


def _non_degenerate(p: np.ndarray) -> bool:
    """No three of the four points may be (almost) collinear."""
    for a, b, c in ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)):
        v1, v2 = p[b] - p[a], p[c] - p[a]
        if abs(v1[0] * v2[1] - v1[1] * v2[0]) < 5.0:
            return False
    return True


def ransac_homography(src: np.ndarray, dst: np.ndarray, thresh: float = 3.0, max_iters: int = 4000,
                      confidence: float = 0.999, seed: int = 0) -> Tuple[Optional[np.ndarray], np.ndarray]:
    """RANSAC: fit H to random 4-point samples, keep the one with most inliers."""
    n = len(src)
    mask = np.zeros(n, bool)
    if n < 4:
        return None, mask
    rng = np.random.default_rng(seed)
    best_H, best_cnt, iters, it = None, 0, max_iters, 0
    while it < iters:
        it += 1
        idx = rng.choice(n, 4, replace=False)
        if not (_non_degenerate(src[idx]) and _non_degenerate(dst[idx])):
            continue
        H = dlt(src[idx], dst[idx])
        if H is None:
            continue
        with np.errstate(all="ignore"):
            err = np.linalg.norm(project(H, src) - dst, axis=1)
        inl = err < thresh
        cnt = int(inl.sum())
        if cnt > best_cnt:
            best_H, best_cnt, mask = H, cnt, inl
            w = max(cnt / n, 1e-3)                       # adapt the iteration count
            iters = min(max_iters, int(np.log(1 - confidence) / np.log(max(1 - w ** 4, 1e-12))) + 1)
    if best_H is None or best_cnt < 4:
        return None, np.zeros(n, bool)
    for _ in range(2):                                   # refit on all inliers, re-evaluate
        H = dlt(src[mask], dst[mask])
        if H is None:
            break
        with np.errstate(all="ignore"):
            new = np.linalg.norm(project(H, src) - dst, axis=1) < thresh
        if new.sum() < mask.sum():
            break
        best_H, mask = H, new
    return best_H, mask


def find_homography(src: np.ndarray, dst: np.ndarray, cfg: Config) -> Tuple[Optional[np.ndarray], np.ndarray]:
    """Return (H, inlier_mask) with ``dst ~ H @ src``."""
    src, dst = np.asarray(src, np.float64), np.asarray(dst, np.float64)
    if len(src) < 4:
        return None, np.zeros(len(src), bool)
    if cfg.ransac == "numpy":
        return ransac_homography(src, dst, cfg.ransac_thresh, seed=cfg.seed)
    H, m = cv2.findHomography(src, dst, cv2.RANSAC, cfg.ransac_thresh, maxIters=5000, confidence=0.999)
    if H is None:
        return None, np.zeros(len(src), bool)
    return H / H[2, 2], m.ravel().astype(bool)
