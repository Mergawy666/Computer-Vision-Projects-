import pytest
import torch

from medscreen.config import Config
from medscreen.model import build_model
from medscreen.synthetic import write_dataset

torch.set_num_threads(2)


@pytest.fixture(scope="session")
def dataset(tmp_path_factory):
    return write_dataset(tmp_path_factory.mktemp("xray"), train=28, test=10)


@pytest.fixture(scope="session")
def cfg(dataset, tmp_path_factory):
    """Tiny, offline, CPU-sized settings."""
    return Config(
        data_dir=str(dataset),
        results_dir=str(tmp_path_factory.mktemp("results")),
        weights="none",
        image_size=64,
        epochs=3,
        batch_size=16,
        val_fraction=0.25,
        bootstrap_samples=50,
    )


@pytest.fixture(scope="session")
def experiment(cfg):
    """One full run shared by the tests that inspect its output."""
    from medscreen.pipeline import run

    return run(cfg, log=lambda *_: None)


@pytest.fixture(params=["resnet18", "mobilenet_v2"])
def model(request):
    return build_model(Config(arch=request.param, weights="none"))
