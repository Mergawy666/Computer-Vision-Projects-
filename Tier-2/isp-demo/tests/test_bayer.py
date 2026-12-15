import numpy as np
import pytest

from minisp import config
from minisp.bayer import cfa_channels, colorize_mosaic, mosaic, shrink_mosaic, simulate_sensor


@pytest.mark.parametrize("pattern", config.BAYER_PATTERNS)
def test_cfa_matches_pattern_name(pattern):
    cfa = cfa_channels(5, 7, pattern)
    assert cfa.shape == (5, 7)
    assert "".join("RGB"[i] for i in cfa[:2, :2].ravel()) == pattern
    np.testing.assert_array_equal(cfa[0], cfa[2])


def test_unknown_pattern_is_rejected():
    with pytest.raises(ValueError, match="Unknown Bayer pattern"):
        cfa_channels(4, 4, "RGBG")


def test_mosaic_keeps_the_right_channel():
    rgb = np.broadcast_to(np.array([10, 20, 30]), (4, 4, 3))
    np.testing.assert_array_equal(mosaic(rgb, "RGGB")[:2, :2], [[10, 20], [20, 30]])
    np.testing.assert_array_equal(mosaic(rgb, "GBRG")[:2, :2], [[20, 30], [10, 20]])


def test_colorize_keeps_every_sample():
    plane = np.arange(1, 17, dtype=np.float32).reshape(4, 4)
    np.testing.assert_array_equal(colorize_mosaic(plane, "GRBG").sum(axis=-1), plane)


def test_simulated_sensor_levels():
    black = simulate_sensor(np.zeros((8, 8, 3), np.uint8), noise=False)
    white = simulate_sensor(np.full((8, 8, 3), 255, np.uint8), noise=False)
    assert black.dtype == np.uint16
    assert (black == config.DEFAULT_BLACK_LEVEL).all()
    assert white[0, 1] == config.WHITE_LEVEL  # green is the most sensitive channel
    assert white[0, 0] < white[1, 1] < white[0, 1]


def test_shrinking_does_not_mix_colours():
    rgb = np.broadcast_to(np.float32([100, 200, 300]), (64, 96, 3))
    small = shrink_mosaic(mosaic(rgb, "RGGB"), 48)
    assert small.shape == (32, 48)
    np.testing.assert_allclose(small, mosaic(rgb[:32, :48], "RGGB"))
