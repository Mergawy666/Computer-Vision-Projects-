import numpy as np
import pytest
import torch
from torch import nn

from medscreen.explain import border_share, grad_cam, occlusion_map, pick_examples, uniform_border_share
from medscreen.model import ScreeningModel


@pytest.fixture
def bright_spot_model():
    """Logit = mean brightness - 0.1, so the right explanation is known in advance."""
    model = ScreeningModel(nn.Conv2d(3, 1, 8, stride=8, bias=False), channels=1, dropout=0.0)
    model.mean.zero_()
    model.std.fill_(1)
    nn.init.constant_(model.features.weight, 1 / (3 * 64))
    nn.init.constant_(model.head[1].weight, 1.0)
    nn.init.constant_(model.head[1].bias, -0.1)
    return model.eval()


@pytest.fixture
def spot():
    image = torch.zeros(1, 64, 64)
    image[:, 8:24, 40:56] = 4.0
    return image


def test_grad_cam_finds_the_evidence(bright_spot_model, spot):
    cam = grad_cam(bright_spot_model, spot.unsqueeze(0))[0]
    row, col = divmod(int(cam.argmax()), 64)
    assert 8 <= row < 24 and 40 <= col < 56
    assert cam.max() == 1 and cam[40:, :30].max() == 0


def test_occlusion_finds_the_evidence(bright_spot_model, spot):
    heat = occlusion_map(bright_spot_model, spot)
    row, col = divmod(int(heat.argmax()), 64)
    assert 6 <= row < 26 and 38 <= col < 58


def test_normal_prediction_is_explained_by_evidence_for_normal(bright_spot_model, spot):
    """With a NORMAL verdict, brightness argues against the prediction, so nothing lights up."""
    cam = grad_cam(bright_spot_model, spot.unsqueeze(0), threshold_logit=5.0)[0]
    assert cam.max() == 0
    assert occlusion_map(bright_spot_model, spot, threshold_logit=5.0)[16, 48] < 0


def test_real_backbones_give_valid_maps_and_stay_frozen(model):
    images = torch.rand(2, 1, 64, 64)
    cams = grad_cam(model, images)
    assert cams.shape == (2, 64, 64) and cams.min() >= 0 and cams.max() <= 1
    assert occlusion_map(model, images[0]).shape == (64, 64)
    assert all(p.grad is None for p in model.parameters())


def test_border_share():
    even = torch.ones(1, 100, 100)
    centre = torch.zeros(1, 100, 100)
    centre[:, 40:60, 40:60] = 1
    shares = border_share(torch.cat([even, centre, 1 - even]), 0.15)
    assert shares[0].item() == pytest.approx(uniform_border_share(0.15)) == pytest.approx(0.51)
    assert shares[1] == 0 and torch.isnan(shares[2])


def test_examples_are_typical_hits_and_worst_errors():
    kinds = np.array(["TP", "TP", "TP", "FP", "FP", "FN", "TN"])
    p = np.array([0.6, 0.9, 0.99, 0.7, 0.95, 0.1, 0.05])
    assert pick_examples(kinds, p, 1) == [1, 4, 5]
