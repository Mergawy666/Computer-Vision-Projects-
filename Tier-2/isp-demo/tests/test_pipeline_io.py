from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from minisp import STAGES, ISPParams, RawFrame, config, io, run_isp
from minisp.bayer import mosaic
from minisp.metrics import psnr, ssim
from minisp.pipeline import auto_gains
from minisp.scenes import SCENES


@pytest.mark.parametrize("name", ["landscape", "color_chart"])
def test_round_trip_recovers_the_original(name):
    frame = io.simulate_frame(SCENES[name]())
    result = run_isp(frame, ISPParams(frame.black_level, frame.as_shot_gains))
    assert tuple(result.images) == STAGES
    for image in result.images.values():
        assert image.dtype == np.uint8 and image.shape == frame.reference.shape
    assert psnr(result.final, frame.reference) > 28
    assert ssim(result.final, frame.reference) > 0.9


def test_gray_world_finds_the_simulated_cast_on_a_gray_scene():
    frame = io.simulate_frame(SCENES["fine_detail"]())
    np.testing.assert_allclose(auto_gains(frame, frame.black_level), frame.as_shot_gains, rtol=0.03)


def test_large_image_is_reduced_and_small_one_rejected():
    frame = io.simulate_frame(np.zeros((1501, 2001, 3), np.uint8))
    assert max(frame.mosaic.shape) == config.MAX_SIDE
    assert frame.reference.shape[:2] == frame.mosaic.shape
    with pytest.raises(ValueError, match="too small"):
        io.simulate_frame(np.zeros((4, 4, 3), np.uint8))


def test_mosaic_png_round_trip(tmp_path):
    data = np.random.default_rng(0).integers(0, 4096, (32, 40), np.uint16)
    frame = RawFrame(data, "GBRG", black_level=200, as_shot_gains=(2.0, 1.0, 1.5))
    path = tmp_path / "صورة.png"  # non-ASCII names must work
    io.save_mosaic(path, frame)
    loaded = io.load_any(path)
    np.testing.assert_array_equal(loaded.mosaic, data)
    assert (loaded.pattern, loaded.black_level) == ("GBRG", 200)
    assert loaded.as_shot_gains == (2.0, 1.0, 1.5)


@pytest.mark.parametrize("bits", [10, 12, 14, 16])
def test_untagged_mosaic_bit_depth_is_inferred(tmp_path, bits):
    data = np.zeros((16, 16), np.uint16)
    data[0, 0] = 2**bits - 1
    path = tmp_path / "mosaic.png"
    cv2.imwrite(str(path), data)
    loaded = io.load_any(path, pattern="BGGR")
    assert loaded.pattern == "BGGR"
    assert loaded.mosaic.max() == pytest.approx(config.WHITE_LEVEL)


def test_eight_bit_gray_is_a_mosaic_only_on_request(tmp_path):
    path = tmp_path / "gray.png"
    cv2.imwrite(str(path), np.full((16, 16), 255, np.uint8))
    assert io.load_any(path).reference is not None
    assert io.load_any(path, "bayer mosaic").reference is None


def test_unreadable_file_gives_a_clear_error(tmp_path):
    path = tmp_path / "broken.jpg"
    path.write_bytes(b"not an image")
    with pytest.raises(ValueError, match="Could not read"):
        io.load_any(path)


@pytest.mark.parametrize("flip", [0, 3, 5, 6])
def test_camera_raw_scaling_and_rotation(monkeypatch, flip):
    """Uses a fake 14-bit RAW file whose four channels have different offsets."""
    rawpy = pytest.importorskip("rawpy")
    black = [510, 511, 512, 515]  # R, G, B, second G
    colors = np.tile(np.array([[0, 1], [3, 2]], np.uint8), (16, 24))
    signal = np.array([1000, 4000, 2000, 4000])
    data = (signal + black)[colors].astype(np.uint16)

    class FakeRaw:
        raw_pattern = colors[:2, :2]
        raw_image_visible, raw_colors_visible = data, colors
        sizes = SimpleNamespace(flip=flip)
        color_desc, white_level = b"RGBG", 16383
        black_level_per_channel = black
        camera_whitebalance = [512.0, 256.0, 384.0, 256.0]

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def extract_thumb(self):
            raise rawpy.LibRawNoThumbnailError

    monkeypatch.setattr(rawpy, "imread", lambda _: FakeRaw())
    frame = io.load_any("photo.NEF")
    assert frame.mosaic.shape == ((48, 32) if flip in (5, 6) else (32, 48))
    assert frame.as_shot_gains == (2.0, 1.0, 1.5)
    assert frame.reference is None
    flat = np.broadcast_to(np.float32([1000, 4000, 2000]), (*frame.mosaic.shape, 3))
    recovered = (frame.mosaic - frame.black_level) * 16383 / config.WHITE_LEVEL
    np.testing.assert_allclose(recovered, mosaic(flat, frame.pattern), atol=0.01)


def test_bundled_real_example():
    frame = io.load_real_example()
    assert frame.mosaic.shape == frame.reference.shape[:2]
    final = run_isp(frame, ISPParams(frame.black_level, frame.as_shot_gains)).final
    assert np.corrcoef(final.ravel(), frame.reference.ravel())[0, 1] > 0.8
