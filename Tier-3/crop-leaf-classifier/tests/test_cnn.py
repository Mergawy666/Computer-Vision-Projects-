import numpy as np
import pytest
import torch
from PIL import Image

from leafclassifier.cnn import LeafNet, eval_transform, load_checkpoint
from leafclassifier.gradcam import grad_cam, overlay


@pytest.mark.parametrize("arch", ["mobilenet_v2", "resnet18"])
def test_only_the_head_trains(arch):
    torch.manual_seed(0)
    model = LeafNet(5, arch, pretrained=False).train()
    before = {k: v.clone() for k, v in model.features.state_dict().items()}
    head_before = model.head[1].weight.clone()
    optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.1)
    logits = model(torch.randn(4, 3, 64, 64))
    assert logits.shape == (4, 5)
    torch.nn.functional.cross_entropy(logits, torch.tensor([0, 1, 2, 3])).backward()
    optimizer.step()
    # state_dict includes BatchNorm running statistics, not just weights
    assert all(torch.equal(before[k], v) for k, v in model.features.state_dict().items())
    assert not torch.equal(head_before, model.head[1].weight)


def test_cnn_learns_synthetic_diseases(experiment):
    history = experiment["deep"]["history"]
    assert history[-1]["train_loss"] < history[0]["train_loss"]
    assert experiment["deep"]["metrics"]["accuracy"] > 0.75  # chance is 0.25


def test_checkpoint_reproduces_predictions(experiment, cfg):
    model, classes, loaded = load_checkpoint(experiment["out"] / "models" / "cnn.pt")
    assert classes == experiment["run"]["classes"] and loaded == cfg
    x = torch.randn(2, 3, 96, 96)
    with torch.no_grad():
        torch.testing.assert_close(model(x), experiment["deep"]["model"].eval()(x))


def test_eval_transform_keeps_aspect_ratio():
    assert eval_transform(96)(Image.new("RGB", (400, 300))).shape == (3, 96, 96)


class _TwoChannels(torch.nn.Module):
    """'Features' = pooled red and green channels, so the right heatmap is known."""

    def forward(self, x):
        return torch.nn.functional.avg_pool2d(x[:, :2], 8)


def test_gradcam_points_at_the_evidence():
    model = LeafNet(2, "resnet18", pretrained=False)
    model.features = _TwoChannels()
    model.head = torch.nn.Linear(2, 2, bias=False)
    model.head.weight.data = torch.tensor([[1.0, -1.0], [-1.0, 1.0]])
    image = torch.zeros(1, 3, 64, 64)
    image[0, 0, 8:16, 48:56] = 1  # red patch, top right: evidence for class 0
    image[0, 1, 48:56, 8:16] = 1  # green patch, bottom left: evidence for class 1
    for target, (row, column) in ((0, (12, 52)), (1, (52, 12))):
        heatmap = grad_cam(model, image, torch.tensor([target]))[0][0]
        peak = np.unravel_index(heatmap.argmax(), heatmap.shape)
        assert abs(peak[0] - row) <= 4 and abs(peak[1] - column) <= 4
        assert heatmap.max() == pytest.approx(1) and heatmap.min() >= 0


def test_gradcam_agrees_with_model_and_handles_blank_map(experiment):
    model = experiment["deep"]["model"]
    x = torch.randn(3, 3, 96, 96)
    heatmaps, probabilities = grad_cam(model, x)
    assert heatmaps.shape == (3, 96, 96) and np.isfinite(heatmaps).all()
    with torch.no_grad():
        np.testing.assert_allclose(probabilities, model(x).softmax(1).numpy(), atol=1e-5)

    blank = LeafNet(2, "resnet18", pretrained=False)
    blank.features = _TwoChannels()
    blank.head = torch.nn.Linear(2, 2)
    assert (grad_cam(blank, torch.zeros(1, 3, 16, 16))[0] == 0).all()


def test_overlay_colours_only_the_hot_area():
    image = Image.new("RGB", (10, 10), (10, 200, 30))
    heatmap = np.zeros((10, 10))
    heatmap[0, 0] = 1
    result = np.asarray(overlay(image, heatmap)).astype(int)
    assert np.ptp(result[9, 9]) == 0  # cold: plain grey
    assert np.ptp(result[0, 0]) > 30  # hot: coloured
