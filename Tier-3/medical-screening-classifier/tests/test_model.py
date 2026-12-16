import urllib.error

import pytest
import torch

from medscreen import model as model_module
from medscreen.config import Config
from medscreen.model import build_model, load_head, save_head


def test_one_logit_per_image(model):
    assert model(torch.rand(3, 1, 64, 64)).shape == (3,)


def test_only_the_head_is_trainable(model):
    names = [n for n, p in model.named_parameters() if p.requires_grad]
    assert names and all(n.startswith("head.") for n in names)


def test_backbone_does_not_drift_in_training(model):
    """BatchNorm running statistics would change if the backbone were in train mode."""
    before = {k: v.clone() for k, v in model.features.state_dict().items()}
    head_before = model.head[1].weight.clone()
    model.train()
    assert model.head.training and not any(m.training for m in model.features.modules())
    optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.1)
    model(torch.rand(4, 1, 64, 64)).sum().backward()
    optimizer.step()
    assert all(torch.equal(before[k], v) for k, v in model.features.state_dict().items())
    assert not torch.equal(head_before, model.head[1].weight)


def test_unknown_arch_is_rejected():
    with pytest.raises(ValueError, match="resnet18"):
        build_model(Config(arch="vgg99", weights="none"))


def test_saved_head_gives_identical_predictions(model, tmp_path):
    arch = "mobilenet_v2" if model.head[1].in_features == 1280 else "resnet18"
    cfg = Config(arch=arch, weights="none", image_size=64)
    torch.nn.init.normal_(model.head[1].weight)
    save_head(model, cfg, 0.3, tmp_path / "head.pt")
    restored, saved = load_head(tmp_path / "head.pt")
    images = torch.rand(2, 1, 64, 64)
    assert torch.allclose(model.eval()(images), restored(images))
    assert saved["threshold"] == 0.3
    assert (tmp_path / "head.pt").stat().st_size < 50_000


def _no_internet(monkeypatch):
    real = model_module.BACKBONES["resnet18"]

    def constructor(weights=None):
        if weights is not None:
            raise urllib.error.URLError("no internet")
        return real[0](weights=None)

    monkeypatch.setitem(model_module.BACKBONES, "resnet18", (constructor, *real[1:]))


def test_offline_error_tells_user_to_enable_internet(monkeypatch):
    _no_internet(monkeypatch)
    monkeypatch.setattr(model_module, "_find_offline_weights", lambda arch: None)
    with pytest.raises(RuntimeError, match="Settings > Internet"):
        build_model(Config())


def test_offline_falls_back_to_attached_weights(monkeypatch, tmp_path):
    from torchvision.models import resnet18

    source = resnet18(weights=None)
    torch.save(source.state_dict(), tmp_path / "resnet18-f37072fd.pth")
    _no_internet(monkeypatch)
    find = model_module._find_offline_weights
    monkeypatch.setattr(model_module, "_find_offline_weights", lambda arch: find(arch, str(tmp_path)))
    assert torch.equal(build_model(Config()).features[0].weight, source.conv1.weight)
