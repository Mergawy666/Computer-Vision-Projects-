import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent))

from synthetic import make_dataset  # noqa: E402

from leafclassifier import cnn, pipeline  # noqa: E402
from leafclassifier.config import Config  # noqa: E402
from leafclassifier.data import discover_dataset, make_splits  # noqa: E402


@pytest.fixture(scope="session")
def cfg():
    return Config(
        pretrained=False, image_size=96, epochs=12, batch_size=16, num_workers=0,
        rf_trees=60, frames_per_group=2, max_per_class=None, dropout=0.0, learning_rate=3e-3,
    )


@pytest.fixture(scope="session")
def dataset(tmp_path_factory):
    root = tmp_path_factory.mktemp("input")
    make_dataset(root / "plantvillage" / "color", per_class=40)
    return root


@pytest.fixture(scope="session")
def splits(dataset, cfg):
    return make_splits(discover_dataset(dataset, "Tomato")[1], cfg)


def pretend_pretrained(cfg, folder):
    """Offline stand-in for ImageNet weights.

    Tests cannot download the real ones, and an untrained backbone carries almost
    no signal. So the whole network is first trained on *other* synthetic leaves;
    then its backbone is frozen and a fresh head is attached, as in real transfer.
    """
    cnn.seed_everything(cfg.seed)
    make_dataset(folder, per_class=60, seed=99)
    source = make_splits(discover_dataset(folder, "Tomato")[1], cfg)
    teacher = cnn.LeafNet(len(source.classes), cfg.arch, False, cfg.hidden_units, cfg.dropout)
    for parameter in teacher.features.parameters():
        parameter.requires_grad = True
    optimizer = torch.optim.AdamW(teacher.parameters(), lr=1e-3)
    loader = cnn.make_loader(source.train, cfg, train=True)
    torch.nn.Module.train(teacher.features, True)
    for _ in range(8):
        for images, labels in loader:
            loss = torch.nn.functional.cross_entropy(
                teacher.classify(teacher.features(images)), labels
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    student = cnn.LeafNet(len(source.classes), cfg.arch, False, cfg.hidden_units, cfg.dropout)
    student.features.load_state_dict(teacher.features.state_dict())
    return student


@pytest.fixture(scope="session")
def experiment(splits, cfg, tmp_path_factory):
    """One full run of the real pipeline, shared by the tests that inspect it."""
    out = tmp_path_factory.mktemp("run")
    baseline = pipeline.run_classical(splits, cfg, out / "models")
    model = pretend_pretrained(cfg, tmp_path_factory.mktemp("pretraining"))
    deep = pipeline.run_cnn(splits, cfg, out / "models", torch.device("cpu"), model)
    run = pipeline.write_results(splits, cfg, baseline, deep, "cpu", out / "results")
    return {"out": out, "baseline": baseline, "deep": deep, "run": run}
