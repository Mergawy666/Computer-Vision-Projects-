from dataclasses import replace

import numpy as np
import pytest
import torch

from arabicocr.config import TRAIN
from arabicocr.data import load_ahcd, to_tiles
from arabicocr.model import build_model, load_checkpoint, predict_proba, save_checkpoint, to_tensor
from arabicocr.train import augment, fit


@pytest.mark.parametrize("arch", ["cnn", "resnet18"])
def test_output_shape(arch):
    assert build_model(arch).eval()(torch.zeros(2, 1, 32, 32)).shape == (2, 28)


def test_probabilities_and_empty_batch():
    model = build_model()
    p = predict_proba(model, np.zeros((3, 32, 32), np.uint8))
    assert p.shape == (3, 28) and np.allclose(p.sum(1), 1, atol=1e-5)
    assert predict_proba(model, np.zeros((0, 32, 32), np.uint8)).shape == (0, 28)
    with pytest.raises(ValueError):
        to_tensor(np.zeros((1, 28, 28), np.uint8))


def test_checkpoint_round_trip(tmp_path):
    model = build_model()
    x = np.random.default_rng(0).integers(0, 255, (4, 32, 32), dtype=np.uint8)
    save_checkpoint(tmp_path / "m.pt", model, "cnn", note="test")
    assert np.allclose(predict_proba(model, x), predict_proba(load_checkpoint(tmp_path / "m.pt"), x))
    with pytest.raises(FileNotFoundError):
        load_checkpoint(tmp_path / "missing.pt")


def test_augmentation_keeps_shape_range_and_background():
    torch.manual_seed(0)
    x = torch.full((64, 1, 32, 32), -1.0)
    x[:, :, 8:24, 14:18] = 1.0
    y = augment(x, TRAIN)
    assert y.shape == x.shape and y.min() >= -1 - 1e-5 and y.max() <= 1 + 1e-5
    assert torch.all(y[:, :, 0, 0] < -0.99)  # corners stay background
    assert not torch.equal(x, y)


def test_augmentation_never_mirrors():
    torch.manual_seed(0)
    x = torch.full((128, 1, 32, 32), -1.0)
    x[:, :, 4:28, 4:8] = 1.0  # ink on the left
    y = augment(x, TRAIN)
    assert torch.all(y[..., :16].mean((1, 2, 3)) > y[..., 16:].mean((1, 2, 3)))


def test_training_learns_synthetic_letters(fake_ahcd):
    data = load_ahcd(fake_ahcd[0])
    x, y = to_tiles(data.x_train[:1344]), data.y_train[:1344]
    xv, yv = to_tiles(data.x_test[:280]), data.y_test[:280]
    cfg = replace(TRAIN, epochs=4, batch_size=64)
    _, history = fit(x, y, xv, yv, cfg, device="cpu", log=lambda s: None)
    assert history.val_acc[-1] > 0.5  # chance is 0.036
    assert len(history.train_loss) == 4 and 1 <= history.best_epoch <= 4
