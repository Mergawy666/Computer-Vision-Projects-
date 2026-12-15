import numpy as np
import pytest

gr = pytest.importorskip("gradio")

from minisp import STAGES, app, config  # noqa: E402


@pytest.fixture(scope="module")
def loaded():
    return app.on_load("Landscape (simulated)", None, "auto", "RGGB")


def render(frame, stage=STAGES[-1], black=256, gains=(2.0, 1.0, 1.5), gamma=2.2, jpeg=None):
    return app.on_render(frame, stage, black, *gains, gamma, "bilinear", jpeg)


def test_app_builds():
    assert isinstance(app.build_app(), gr.Blocks)


@pytest.mark.parametrize("sample", [*app.SAMPLES, app.REAL_SAMPLE])
def test_every_sample_loads_and_renders(sample):
    frame, black, red, green, blue, gamma, note = app.on_load(sample, None, "auto", "GRBG")
    assert note and gamma == config.DEFAULT_GAMMA
    outputs = render(frame, black=black, gains=(red, green, blue))
    assert len(outputs[2]) == len(STAGES)
    assert "PSNR" in outputs[-1]


def test_stage_selector_and_sliders_change_the_picture(loaded):
    frame = loaded[0]
    views = [render(frame, stage)[0] for stage in STAGES]
    for earlier, later in zip(views, views[1:]):
        assert not np.array_equal(earlier, later)
    base = render(frame)[0].mean(axis=(0, 1))
    assert render(frame, gains=(3.0, 1.0, 1.5))[0].mean(axis=(0, 1))[0] > base[0]
    assert render(frame, gamma=3.0)[0].mean() > base.mean()
    assert render(frame, black=600)[0].mean() < base.mean()


def test_white_balance_buttons(loaded):
    frame = loaded[0]
    assert app.on_gray_world(frame, 256, "bilinear")[1] == 1.0
    assert app.on_as_shot(frame) == [2.0, 1.0, 1.54]


def test_uploaded_jpeg_replaces_the_reference(loaded):
    outputs = render(loaded[0], jpeg=str(config.REAL_JPEG))
    assert "Uploaded camera JPEG" in outputs[-1]
    assert outputs[4].shape == outputs[3].shape


def test_bad_upload_is_reported(tmp_path):
    path = tmp_path / "x.png"
    path.write_bytes(b"nope")
    with pytest.raises(gr.Error):
        app.on_load("Landscape (simulated)", str(path), "auto", "RGGB")
