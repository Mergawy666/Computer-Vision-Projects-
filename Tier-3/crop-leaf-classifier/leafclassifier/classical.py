"""Classical baseline: colour histograms + texture statistics -> KNN / Random Forest."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from PIL import Image
from skimage.color import rgb2hsv
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import Config
from .data import Sample, load_rgb

_LBP = ((8, 1), (16, 2))  # (points, radius) at two scales
_GLCM_DISTANCES = (1, 3)
_GLCM_PROPERTIES = ("contrast", "homogeneity", "energy", "correlation", "dissimilarity")


def feature_names(cfg: Config) -> list[str]:
    names = [f"rgb_{c}_{i}" for c in "rgb" for i in range(cfg.hist_bins)]
    names += [f"hsv_{c}_{i}" for c in "hsv" for i in range(cfg.hist_bins)]
    names += [f"lbp_p{p}r{r}_{i}" for p, r in _LBP for i in range(p + 2)]
    names += [f"glcm_{prop}_d{d}" for prop in _GLCM_PROPERTIES for d in _GLCM_DISTANCES]
    return names


def extract_features(image: Image.Image, cfg: Config) -> np.ndarray:
    """One fixed-length vector per image. All spatial layout is discarded."""
    size = (cfg.classical_size, cfg.classical_size)
    rgb = np.asarray(image.convert("RGB").resize(size, Image.BILINEAR))
    features: list[np.ndarray] = []

    for pixels in (rgb / 255.0, rgb2hsv(rgb)):
        for channel in range(3):
            hist, _ = np.histogram(pixels[..., channel], bins=cfg.hist_bins, range=(0, 1))
            features.append(hist / hist.sum())

    gray = np.asarray(Image.fromarray(rgb).convert("L"))
    for points, radius in _LBP:
        codes = local_binary_pattern(gray, points, radius, method="uniform")
        hist = np.bincount(codes.astype(int).ravel(), minlength=points + 2)
        features.append(hist / hist.sum())

    angles = (0, np.pi / 4, np.pi / 2, 3 * np.pi / 4)
    glcm = graycomatrix(gray // 8, _GLCM_DISTANCES, angles, levels=32, symmetric=True, normed=True)
    for prop in _GLCM_PROPERTIES:
        features.append(graycoprops(glcm, prop).mean(axis=1))  # average over angles

    return np.nan_to_num(np.concatenate(features)).astype(np.float32)


def _features_from_path(path: str | Path, cfg: Config) -> np.ndarray:
    return extract_features(load_rgb(path), cfg)


def extract_many(samples: list[Sample], cfg: Config, n_jobs: int = -1) -> np.ndarray:
    jobs = (delayed(_features_from_path)(s.path, cfg) for s in samples)
    return np.stack(Parallel(n_jobs=n_jobs, batch_size=32)(jobs))


def build_baselines(cfg: Config) -> dict[str, Pipeline | RandomForestClassifier]:
    return {
        # Distances need comparable feature scales; tree splits do not.
        "KNN": make_pipeline(
            StandardScaler(),
            KNeighborsClassifier(n_neighbors=cfg.knn_neighbors, weights="distance"),
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=cfg.rf_trees,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=cfg.seed,
        ),
    }
