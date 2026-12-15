"""Step 5: exposure compensation and blending (none / feather / multi-band).

All blenders work on ``Patch`` objects (a photo already warped onto its part of
the canvas) and never allocate one full-size array per photo, so a 6-photo
panorama stays comfortably in memory.
"""

from __future__ import annotations

from typing import List, Sequence, Tuple

import cv2
import numpy as np

from .warp import Patch


# --------------------------------------------------------- gain compensation ---
def _overlap(a: Patch, b: Patch):
    x0, y0, x1, y1 = max(a.x0, b.x0), max(a.y0, b.y0), min(a.x1, b.x1), min(a.y1, b.y1)
    if x1 <= x0 or y1 <= y0:
        return None
    sa = (slice(y0 - a.y0, y1 - a.y0), slice(x0 - a.x0, x1 - a.x0))
    sb = (slice(y0 - b.y0, y1 - b.y0), slice(x0 - b.x0, x1 - b.x0))
    m = a.mask[sa] & b.mask[sb]
    return sa, sb, m


def gain_compensation(patches: Sequence[Patch], sigma_n: float = 10.0, sigma_g: float = 0.1) -> np.ndarray:
    """Per-photo, per-channel gains that make overlapping regions agree (Brown & Lowe).

    Minimises  sum_ij N_ij [ (g_i I_ij - g_j I_ji)^2 / sigma_n^2 + (1 - g_i)^2 / sigma_g^2 ]
    where I_ij is the mean intensity of photo i inside its overlap with j. The
    second term keeps the gains near 1 so everything does not drift darker.
    """
    n = len(patches)
    gains = np.ones((n, 3))
    N = np.zeros((n, n))
    I = np.zeros((n, n, 3))
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            ov = _overlap(patches[i], patches[j])
            if ov is None:
                continue
            sa, _, m = ov
            cnt = int(m.sum())
            if cnt < 100:
                continue
            N[i, j] = cnt
            I[i, j] = patches[i].img[sa][m].mean(axis=0)
    for c in range(3):
        A = np.zeros((n, n))
        b = np.zeros(n)
        for i in range(n):
            for j in range(n):
                if N[i, j] == 0:
                    continue
                A[i, i] += N[i, j] * (2 * I[i, j, c] ** 2 / sigma_n ** 2 + 1 / sigma_g ** 2)
                A[i, j] -= 2 * N[i, j] * I[i, j, c] * I[j, i, c] / sigma_n ** 2
                b[i] += N[i, j] / sigma_g ** 2
        A += np.eye(n) * 1e-6
        b += 1e-6
        gains[:, c] = np.clip(np.linalg.solve(A, b), 0.5, 2.0)
    return gains


def apply_gains(patches: Sequence[Patch], gains: np.ndarray) -> None:
    for p, g in zip(patches, gains):
        p.img = np.clip(p.img.astype(np.float32) * g.astype(np.float32), 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- helpers ---
def _coverage(patches: Sequence[Patch], size: Tuple[int, int]) -> np.ndarray:
    w, h = size
    cov = np.zeros((h, w), bool)
    for p in patches:
        cov[p.y0:p.y1, p.x0:p.x1] |= p.mask
    return cov


def _distance(mask: np.ndarray) -> np.ndarray:
    """Distance of every valid pixel to the nearest invalid one (the 'feather' weight)."""
    padded = cv2.copyMakeBorder(mask.astype(np.uint8), 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    return cv2.distanceTransform(padded, cv2.DIST_L2, 3)[1:-1, 1:-1]


def best_index_map(patches: Sequence[Patch], size: Tuple[int, int]) -> np.ndarray:
    """For every canvas pixel: which photo is furthest from its own border there?

    These regions are the 'seam-less' decision: each pixel belongs to the photo
    that sees it most centrally. The boundaries between them are the seams.
    """
    w, h = size
    best = np.full((h, w), -1, np.int16)
    best_d = np.zeros((h, w), np.float32)
    for k, p in enumerate(patches):
        d = _distance(p.mask)
        view_d = best_d[p.y0:p.y1, p.x0:p.x1]
        view_b = best[p.y0:p.y1, p.x0:p.x1]
        better = p.mask & (d > view_d)
        view_d[better] = d[better]
        view_b[better] = k
    return best


# ------------------------------------------------------------------ blenders ---
def blend_none(patches: Sequence[Patch], size: Tuple[int, int]):
    """Plain overwrite - later photos paint over earlier ones (shows the raw seams)."""
    w, h = size
    out = np.zeros((h, w, 3), np.uint8)
    for p in patches:
        view = out[p.y0:p.y1, p.x0:p.x1]
        view[p.mask] = p.img[p.mask]
    return out, _coverage(patches, size)


def blend_feather(patches: Sequence[Patch], size: Tuple[int, int]):
    """Weighted average with weight = distance to the photo's border (soft cross-fade)."""
    w, h = size
    acc = np.zeros((h, w, 3), np.float32)
    wsum = np.zeros((h, w), np.float32)
    for p in patches:
        d = _distance(p.mask).astype(np.float32)
        acc[p.y0:p.y1, p.x0:p.x1] += p.img.astype(np.float32) * d[:, :, None]
        wsum[p.y0:p.y1, p.x0:p.x1] += d
    out = acc / np.maximum(wsum, 1e-6)[:, :, None]
    return np.clip(out, 0, 255).astype(np.uint8), wsum > 0


def _fill_invalid(img: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Extend colours outward into the empty area so pyramid levels do not bleed black.

    Done on a 1/8-scale copy (cheap), then pasted back only where the photo has no pixels.
    """
    h, w = mask.shape
    sw, sh = max(w // 8, 1), max(h // 8, 1)
    m = mask.astype(np.float32)
    num = cv2.resize(img.astype(np.float32) * m[:, :, None], (sw, sh), interpolation=cv2.INTER_AREA)
    den = cv2.resize(m, (sw, sh), interpolation=cv2.INTER_AREA)
    col = num / np.maximum(den, 1e-5)[:, :, None]
    known = den > 0.5
    for sigma in (2, 8, 32, 128):
        bn = cv2.GaussianBlur(col * known[:, :, None], (0, 0), sigma)
        bd = cv2.GaussianBlur(known.astype(np.float32), (0, 0), sigma)
        new = (~known) & (bd > 1e-3)
        col[new] = (bn / np.maximum(bd, 1e-5)[:, :, None])[new]
        known = known | new
    up = cv2.resize(col, (w, h), interpolation=cv2.INTER_LINEAR)
    out = img.astype(np.float32)
    out[~mask] = up[~mask]
    return out


def _gauss_pyr(img: np.ndarray, levels: int) -> List[np.ndarray]:
    pyr = [img]
    for _ in range(levels):
        pyr.append(cv2.pyrDown(pyr[-1]))
    return pyr


def _lap_pyr(img: np.ndarray, levels: int) -> List[np.ndarray]:
    g = _gauss_pyr(img, levels)
    lap = [g[k] - cv2.pyrUp(g[k + 1], dstsize=(g[k].shape[1], g[k].shape[0])) for k in range(levels)]
    lap.append(g[levels])
    return lap


def blend_multiband(patches: Sequence[Patch], size: Tuple[int, int], bands: int = 5):
    """Burt-Adelson multi-band blending for any number of photos.

    Low frequencies (exposure, colour) are blended over a wide zone, high
    frequencies (edges, texture) over a narrow one, so seams vanish without
    ghosting. Each photo's weight is 1 where it is the 'best' photo and 0
    elsewhere; blurring that mask differently per level gives the cross-fade
    width for that frequency band.
    """
    w, h = size
    levels = int(max(1, min(bands, np.floor(np.log2(min(w, h))) - 3)))
    M = 2 ** levels
    Wp, Hp = int(np.ceil(w / M) * M), int(np.ceil(h / M) * M)
    best = best_index_map(patches, size)

    acc = [np.zeros((Hp >> k, Wp >> k, 3), np.float32) for k in range(levels + 1)]
    wacc = [np.zeros((Hp >> k, Wp >> k), np.float32) for k in range(levels + 1)]

    for idx, p in enumerate(patches):
        xa, ya = (p.x0 // M) * M, (p.y0 // M) * M                      # align to the pyramid grid
        xb, yb = int(np.ceil(p.x1 / M) * M), int(np.ceil(p.y1 / M) * M)
        ph, pw = yb - ya, xb - xa
        img = np.zeros((ph, pw, 3), np.uint8)
        msk = np.zeros((ph, pw), bool)
        oy, ox = p.y0 - ya, p.x0 - xa
        img[oy:oy + p.img.shape[0], ox:ox + p.img.shape[1]] = p.img
        msk[oy:oy + p.mask.shape[0], ox:ox + p.mask.shape[1]] = p.mask

        wt = np.zeros((ph, pw), np.float32)
        sub = best[max(ya, 0):min(yb, h), max(xa, 0):min(xb, w)]
        wt[: sub.shape[0], : sub.shape[1]] = (sub == idx).astype(np.float32)
        wt *= msk

        lap = _lap_pyr(_fill_invalid(img, msk), levels)
        wpy = _gauss_pyr(wt, levels)
        for k in range(levels + 1):
            y0k, x0k = ya >> k, xa >> k
            hk, wk = lap[k].shape[:2]
            acc[k][y0k:y0k + hk, x0k:x0k + wk] += lap[k] * wpy[k][:, :, None]
            wacc[k][y0k:y0k + hk, x0k:x0k + wk] += wpy[k]

    bands_out = [acc[k] / np.maximum(wacc[k], 1e-6)[:, :, None] for k in range(levels + 1)]
    out = bands_out[levels]
    for k in range(levels - 1, -1, -1):
        out = cv2.pyrUp(out, dstsize=(bands_out[k].shape[1], bands_out[k].shape[0])) + bands_out[k]
    out = np.clip(out[:h, :w], 0, 255).astype(np.uint8)
    cov = _coverage(patches, size)
    out[~cov] = 0
    return out, cov


def blend(patches: Sequence[Patch], size: Tuple[int, int], mode: str, bands: int = 5):
    if mode == "none":
        return blend_none(patches, size)
    if mode == "feather":
        return blend_feather(patches, size)
    if mode == "multiband":
        return blend_multiband(patches, size, bands)
    raise ValueError("blend must be 'none', 'feather' or 'multiband'")
