import numpy as np
from PIL import Image

from medscreen.plots import blend, explanation_grid


def test_blend_leaves_cold_areas_alone_and_never_hides_the_xray():
    image = np.tile(np.linspace(0, 1, 32), (32, 1))
    heat = np.zeros((32, 32))
    heat[:8] = 1
    result = blend(image, heat)
    assert np.allclose(result[8:], image[8:, :, None])
    assert not np.allclose(result[:8], image[:8, :, None])
    assert np.ptp(result[0].sum(axis=1)) > 0.5  # anatomy still visible under full heat


def test_blend_handles_empty_and_negative_maps():
    image = np.full((8, 8), 0.5)
    for heat in (np.zeros((8, 8)), np.full((8, 8), -1.0)):
        assert np.allclose(blend(image, heat), 0.5)


def test_figure_shows_xray_through_heat_at_full_size(tmp_path):
    """At 224 px matplotlib 3.10.0 once drew the heatmap fully opaque."""
    image, heat = np.full((224, 224), 0.8), np.zeros((224, 224))
    heat[:56, :56] = 1
    example = {"kind": "TP", "probability": 0.9, "subtype": "virus", "image": image, "cam": heat, "occlusion": heat}
    explanation_grid([example] * 6, tmp_path / "grid.png")
    grey = np.asarray(Image.open(tmp_path / "grid.png").convert("L"))
    assert (grey < 30).mean() < 0.05
