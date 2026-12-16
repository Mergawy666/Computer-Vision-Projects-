import numpy as np
from PIL import Image
from synthetic import draw_leaf

from leafclassifier.classical import extract_features, feature_names
from leafclassifier.config import Config


def test_feature_vector_matches_names_and_histograms_sum_to_one():
    cfg = Config()
    vector = extract_features(draw_leaf("Early_blight", np.random.default_rng(0)), cfg)
    names = feature_names(cfg)
    assert vector.shape == (len(names),) and np.isfinite(vector).all()
    for start in range(0, 6 * cfg.hist_bins, cfg.hist_bins):
        assert np.isclose(vector[start : start + cfg.hist_bins].sum(), 1, atol=1e-5)


def test_flat_image_gives_finite_features():
    assert np.isfinite(extract_features(Image.new("RGB", (64, 64), (9, 90, 9)), Config())).all()


def test_colour_histograms_cannot_see_spatial_layout():
    """The limitation the README describes: shuffled pixels, identical colour features."""
    cfg = Config()
    size = cfg.classical_size
    pixels = np.asarray(draw_leaf("Early_blight", np.random.default_rng(1), size))
    shuffled = np.random.default_rng(2).permutation(pixels.reshape(-1, 3)).reshape(pixels.shape)
    a = extract_features(Image.fromarray(pixels), cfg)
    b = extract_features(Image.fromarray(shuffled), cfg)
    colour = 6 * cfg.hist_bins
    np.testing.assert_allclose(a[:colour], b[:colour], atol=1e-6)
    assert np.abs(a[colour:] - b[colour:]).max() > 0.05  # texture features do react


def test_baselines_learn_synthetic_diseases(experiment):
    metrics = experiment["baseline"]["metrics"]
    assert set(metrics) == {"KNN", "Random Forest"}
    assert metrics["Random Forest"]["accuracy"] > 0.7  # chance is 0.25
