import cv2
import numpy as np
import pytest

from minisp import config, stages
from minisp.bayer import cfa_channels, mosaic
from minisp.metrics import psnr


def test_black_level_maps_pedestal_and_white():
    raw = np.array([[0, 256, 4095]], np.uint16)  # 0 would wrap around in uint16 maths
    np.testing.assert_allclose(stages.subtract_black_level(raw, 256), [[0, 0, 1]])


@pytest.mark.parametrize("level", [-1, config.WHITE_LEVEL])
def test_black_level_rejects_bad_values(level):
    with pytest.raises(ValueError):
        stages.subtract_black_level(np.zeros((2, 2)), level)


@pytest.mark.parametrize("method", config.DEMOSAIC_METHODS)
@pytest.mark.parametrize("pattern", config.BAYER_PATTERNS)
def test_demosaic_restores_flat_colour(pattern, method):
    rgb = np.broadcast_to(np.float32([0.2, 0.5, 0.8]), (16, 18, 3))
    out = stages.demosaic(mosaic(rgb, pattern), pattern, method)
    np.testing.assert_allclose(out, rgb, atol=1e-4)  # includes the image borders


@pytest.mark.parametrize("pattern", config.BAYER_PATTERNS)
def test_bilinear_keeps_measured_samples(pattern):
    plane = np.random.default_rng(0).random((12, 14), np.float32)
    out = stages.demosaic_bilinear(plane, pattern)
    cfa = cfa_channels(*plane.shape, pattern)
    for channel in range(3):
        np.testing.assert_allclose(out[..., channel][cfa == channel], plane[cfa == channel])


def test_bilinear_agrees_with_opencv():
    plane = np.random.default_rng(0).integers(0, 65536, (32, 32), np.uint16)
    expected = cv2.demosaicing(plane, cv2.COLOR_BayerBG2RGB)  # OpenCV's name for RGGB
    ours = stages.demosaic_bilinear(plane.astype(np.float32), "RGGB")
    np.testing.assert_allclose(ours[2:-2, 2:-2], expected[2:-2, 2:-2], atol=1)


def test_unknown_demosaic_method():
    with pytest.raises(ValueError, match="Unknown demosaic"):
        stages.demosaic(np.zeros((4, 4), np.float32), "RGGB", "magic")


def test_gray_world_equalises_channel_means():
    rng = np.random.default_rng(0)
    rgb = rng.uniform(0.2, 0.6, (50, 50, 3)) * [0.5, 1.0, 0.7]
    gains = stages.gray_world_gains(rgb)
    assert gains[1] == 1.0
    means = stages.white_balance(rgb, gains).mean(axis=(0, 1))
    np.testing.assert_allclose(means, means[1], rtol=1e-3)


def test_gray_world_ignores_clipped_pixels():
    rgb = np.full((10, 10, 3), [0.2, 0.4, 0.2])
    rgb[:5] = 1.0
    np.testing.assert_allclose(stages.gray_world_gains(rgb), (2, 1, 2))


def test_gray_world_survives_black_image():
    assert stages.gray_world_gains(np.zeros((4, 4, 3))) == (1, 1, 1)


def test_white_balance_scales_and_clips():
    out = stages.white_balance(np.full((1, 1, 3), 0.4, np.float32), (2.0, 1.0, 4.0))
    np.testing.assert_allclose(out[0, 0], [0.8, 0.4, 1.0])


def test_gamma():
    x = np.linspace(0, 1, 11, dtype=np.float32)
    np.testing.assert_allclose(stages.gamma_correct(x, 1.0), x)
    np.testing.assert_allclose(stages.gamma_correct(x, 2.0), np.sqrt(x), rtol=1e-5)
    with pytest.raises(ValueError):
        stages.gamma_correct(x, 0)


def test_psnr_known_value():
    a, b = np.zeros((4, 4, 3), np.uint8), np.full((4, 4, 3), 255, np.uint8)
    assert psnr(a, a) == float("inf")
    assert psnr(a, b) == 0
