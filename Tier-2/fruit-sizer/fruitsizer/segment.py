"""Produce segmentation: colour distance to the background -> Otsu -> morphology -> local edge (-> GrabCut).

Plain Otsu on the grey image fails on a lemon on white paper and turns every
shadow into fruit. So Otsu is applied to a better image: how far each pixel's
colour is from the background colour *at that place*, after allowing the
background to be darkened by a shadow.
"""

from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np

from .config import Config


def _lab(bgr: np.ndarray) -> np.ndarray:
    """Float BGR (0-255) -> float Lab."""
    return cv2.cvtColor((np.clip(bgr, 0, 255) / 255.0).astype(np.float32), cv2.COLOR_BGR2LAB)


def background_model(img: np.ndarray, ignore: Optional[np.ndarray] = None) -> np.ndarray:
    """Smooth background colour for every pixel: a quadratic surface fitted to non-produce pixels.

    Starts from the most common colour and repeatedly refits to the pixels that agree with it.
    """
    h, w = img.shape[:2]
    f = min(1.0, 200.0 / max(h, w))
    sm = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA).astype(np.float32)
    sh, sw = sm.shape[:2]
    ok = np.ones((sh, sw), bool)
    if ignore is not None:
        ok = cv2.resize(ignore, (sw, sh), interpolation=cv2.INTER_AREA) == 0
    yy, xx = np.mgrid[0:sh, 0:sw].astype(np.float32)
    x, y = xx / sw - 0.5, yy / sh - 0.5
    A = np.stack([np.ones_like(x), x, y, x * x, y * y, x * y], -1).reshape(-1, 6)
    px, use = sm.reshape(-1, 3), ok.ravel()

    # most common colour: peak of a coarse Lab histogram, so produce may cover a good part of the photo
    lab = _lab(sm).reshape(-1, 3)
    bins = np.round(lab / np.array([12.0, 8.0, 8.0])).astype(int)
    keys, inv, cnt = np.unique(bins[use], axis=0, return_inverse=True, return_counts=True)
    mode = lab[use][inv.ravel() == cnt.argmax()].mean(axis=0)
    inlier = use & (np.linalg.norm((lab - mode) * np.array([0.5, 1, 1]), axis=1) < 14)
    coef = None
    for limit in (12.0, 9.0, 8.0, 8.0):
        if inlier.sum() < 60:
            break
        n_terms = 6 if inlier.sum() > 0.25 * use.sum() else 3     # too little background: plane instead of quadratic
        coef = np.zeros((6, 3))
        coef[:n_terms] = np.linalg.lstsq(A[inlier][:, :n_terms], px[inlier], rcond=None)[0]
        fit = (A @ coef).astype(np.float32)
        inlier = use & (np.linalg.norm(_lab(fit.reshape(sh, sw, 3)).reshape(-1, 3) - lab, axis=1) < limit)
    if coef is None:
        return np.broadcast_to(np.median(px[use], axis=0), img.shape).astype(np.float32)
    fit = np.clip(A @ coef, 1, 255).reshape(sh, sw, 3).astype(np.float32)
    return cv2.resize(fit, (w, h), interpolation=cv2.INTER_CUBIC)


def colour_distance(img: np.ndarray, bg: np.ndarray, cfg: Config) -> np.ndarray:
    """Lab distance to the background, ignoring shadow.

    A shadow multiplies the background colour by some s < 1 without changing its
    hue. For each pixel the best s in [shadow_min, 1] is found, and the distance
    is measured to the background darkened by exactly that much.
    """
    smooth = cv2.GaussianBlur(img, (0, 0), cfg.blur_sigma).astype(np.float32)
    s = (smooth * bg).sum(axis=2) / np.maximum((bg * bg).sum(axis=2), 1.0)
    s = np.clip(s, cfg.shadow_min, 1.0)
    return np.linalg.norm(_lab(smooth) - _lab(bg * s[:, :, None]), axis=2)


def otsu_threshold(dist: np.ndarray, valid: np.ndarray, cfg: Config) -> float:
    """Otsu on the distance image, kept inside [otsu_min, otsu_max].

    The limits matter: without produce Otsu would split noise, and with one very
    vivid fruit it would set the bar too high for a pale one.
    """
    d = np.clip(dist[valid > 0] * 2.0, 0, 255).astype(np.uint8)
    t, _ = cv2.threshold(d.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return float(np.clip(t / 2.0, cfg.otsu_min, cfg.otsu_max))


def _disk(diameter: float) -> np.ndarray:
    k = max(3, int(round(diameter)) | 1)
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))


def clean(mask: np.ndarray, px_per_mm: float, cfg: Config) -> np.ndarray:
    """Close gaps, fill holes, then open. Kernels are in millimetres, so photo resolution does not matter."""
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, _disk(cfg.close_mm * px_per_mm))
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    filled = np.zeros_like(mask)
    cv2.drawContours(filled, cnts, -1, 255, -1)
    return cv2.morphologyEx(filled, cv2.MORPH_OPEN, _disk(cfg.open_mm * px_per_mm))


def refine_edges(dist: np.ndarray, mask: np.ndarray, px_per_mm: float, cfg: Config) -> np.ndarray:
    """Re-decide a band around every outline with a threshold that fits the skin right next to it.

    One threshold cannot suit a whole photo: a bright yellow apple tints the paper around it (the
    threshold must be high), while the shaded rim of a dark red one hardly differs from its shadow
    (it must be low). So each place uses a fraction of the colour distance found just inside it.
    """
    if cfg.edge_band_mm <= 0 or not mask.any():
        return mask
    # blobs too small to be produce are left out, so that a speck or a bit of shadow cannot grow into an item
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    small = [i for i in range(1, n) if min(stats[i][2:4]) < 1.3 * cfg.min_size_mm * px_per_mm]
    everything, mask = mask, np.where(np.isin(labels, small), 0, mask).astype(np.uint8)
    band = _disk(2 * cfg.edge_band_mm * px_per_mm)
    skin = np.where(mask > 0, dist, 0).astype(np.float32)
    level = cv2.dilate(cv2.medianBlur(skin, 5), band)                 # strongest distance of the skin nearby
    level = cv2.blur(level, (band.shape[1], band.shape[0]))
    local = dist > np.maximum(cfg.edge_fraction * level, cfg.otsu_min)
    inside, near = cv2.erode(mask, band) > 0, cv2.dilate(mask, band) > 0
    new = clean(((inside | (local & near)) * 255).astype(np.uint8), px_per_mm, cfg)
    # this step may trim or extend an item, never break it up (brown patches on the rim): then keep Otsu's outline
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        box = np.s_[y:y + h, x:x + w]
        own = labels[box] == i
        _, _, parts, _ = cv2.connectedComponentsWithStats(np.where(own, new[box], 0).astype(np.uint8))
        sizes = np.sort(parts[1:, cv2.CC_STAT_AREA])[::-1]
        if len(sizes) == 0 or sizes[0] < 0.9 * area or sizes[1:].sum() > 0.02 * area:
            new[box][own] = 255
    # anything that newly appeared without touching an item is background or a scrap, not produce
    _, labels = cv2.connectedComponents(new)
    new[~np.isin(labels, np.unique(labels[(mask > 0) & (new > 0)]))] = 0
    return cv2.bitwise_or(new, cv2.subtract(everything, mask))


def grabcut_refine(img: np.ndarray, mask: np.ndarray, px_per_mm: float, cfg: Config) -> np.ndarray:
    """Re-decide a thin band around every outline with GrabCut; inside and outside stay fixed."""
    out = mask.copy()
    band = _disk(2 * cfg.grabcut_band_mm * px_per_mm)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    pad = int(3 * cfg.grabcut_band_mm * px_per_mm) + 4
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < (cfg.min_size_mm * px_per_mm) ** 2 / 2:
            continue
        x0, y0 = max(x - pad, 0), max(y - pad, 0)
        x1, y1 = min(x + w + pad, img.shape[1]), min(y + h + pad, img.shape[0])
        m = (labels[y0:y1, x0:x1] == i).astype(np.uint8)
        sure_fg, maybe = cv2.erode(m, band), cv2.dilate(m, band)
        gc = np.full(m.shape, cv2.GC_BGD, np.uint8)
        gc[maybe > 0] = cv2.GC_PR_BGD
        gc[m > 0] = cv2.GC_PR_FGD
        gc[sure_fg > 0] = cv2.GC_FGD
        if not (gc == cv2.GC_FGD).any() or not (gc == cv2.GC_BGD).any():
            continue
        cv2.setRNGSeed(0)                               # GrabCut starts from random clusters: keep runs repeatable
        cv2.grabCut(img[y0:y1, x0:x1].copy(), gc, None, np.zeros((1, 65)), np.zeros((1, 65)), cfg.grabcut_iters, cv2.GC_INIT_WITH_MASK)
        new = ((gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD)).astype(np.uint8)
        if 0.7 < new.sum() / max(m.sum(), 1) < 1.4:     # otherwise GrabCut has failed: keep Otsu's outline
            roi = out[y0:y1, x0:x1]
            roi[m > 0] = 0
            roi[new > 0] = 255
    return out


def segment(img: np.ndarray, px_per_mm: float, cfg: Config,
            exclude: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray, float, np.ndarray]:
    """Return (mask, distance image, threshold used, background image)."""
    valid = np.full(img.shape[:2], 255, np.uint8) if exclude is None else cv2.bitwise_not(exclude)
    bg = background_model(img, exclude)
    dist = colour_distance(img, bg, cfg)
    t = otsu_threshold(dist, valid, cfg)
    mask = ((dist > t) & (valid > 0)).astype(np.uint8) * 255
    mask = clean(mask, px_per_mm, cfg)
    mask = refine_edges(dist, mask, px_per_mm, cfg)
    mask[valid == 0] = 0
    if cfg.method == "grabcut":
        mask = clean(grabcut_refine(img, mask, px_per_mm, cfg), px_per_mm, cfg)
        mask[valid == 0] = 0
    elif cfg.method != "otsu":
        raise ValueError(f"unknown segmentation method: {cfg.method}")
    return mask, dist, t, bg
