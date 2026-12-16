import shutil

import numpy as np
import pytest
import torch
from PIL import Image

from medscreen.config import Config
from medscreen.data import augment, find_dataset_root, index_split, load_data, load_image, parse_name, split_by_patient


@pytest.mark.parametrize(
    "prefix",
    [
        "chest-xray-pneumonia/chest_xray",
        "datasets/paultimothymooney/chest-xray-pneumonia/chest_xray",
    ],
)
def test_finds_kaggle_layouts(tmp_path, dataset, prefix):
    root = tmp_path / prefix
    shutil.copytree(dataset, root)
    shutil.copytree(dataset, root / "chest_xray")  # the archive's nested duplicate
    shutil.copytree(dataset, root.parent / "__MACOSX")
    assert find_dataset_root(str(tmp_path)) == root


def test_missing_dataset_says_what_to_attach(tmp_path):
    with pytest.raises(FileNotFoundError, match="paultimothymooney/chest-xray-pneumonia"):
        find_dataset_root(str(tmp_path))


@pytest.mark.parametrize(
    "name, label, expected",
    [
        ("person63_bacteria_306.jpeg", 1, ("person63", "bacteria")),
        ("person1_virus_11.jpeg", 1, ("person1", "virus")),
        ("IM-0115-0001.jpeg", 0, ("IM-0115", "normal")),
        ("IM-0001-0001-0002.jpeg", 0, ("IM-0001", "normal")),
        ("NORMAL2-IM-0329-0001.jpeg", 0, ("NORMAL2-IM-0329", "normal")),
        ("scan.jpeg", 1, ("scan", "unknown")),
    ],
)
def test_parse_name(name, label, expected):
    assert parse_name(name, label) == expected


def test_index_ignores_macos_and_non_image_files(tmp_path):
    for name in ("NORMAL", "PNEUMONIA"):
        (tmp_path / "train" / name).mkdir(parents=True)
    folder = tmp_path / "train" / "PNEUMONIA"
    for name in ("person1_virus_1.jpeg", "._person1_virus_1.jpeg", ".DS_Store", "notes.txt"):
        (folder / name).write_bytes(b"")
    assert [s.patient for s in index_split(tmp_path, "train")] == ["person1"]


def test_split_keeps_patients_apart_and_both_classes(dataset):
    train, val = split_by_patient(index_split(dataset, "train"), 0.25, seed=1)
    assert not {s.patient for s in train} & {s.patient for s in val}
    assert {s.label for s in train} == {s.label for s in val} == {0, 1}
    assert len(train) + len(val) == 56


def test_load_data_keeps_test_folder_whole(cfg):
    bundle = load_data(cfg)
    assert len(bundle.test) == 20 and bundle.is_synthetic
    assert bundle.train.images.dtype == torch.uint8 and bundle.train.images.shape[1:] == (1, 64, 64)
    assert bundle.shared_patients == set()


def test_shared_patients_are_detected(tmp_path, dataset, cfg):
    root = shutil.copytree(dataset, tmp_path / "d")
    source = next((root / "train" / "PNEUMONIA").iterdir())
    shutil.copy(source, root / "test" / "PNEUMONIA" / source.name)
    bundle = load_data(Config(data_dir=str(root), image_size=32, val_fraction=0.25))
    assert bundle.shared_patients == {parse_name(source, 1)[0]}


def test_colour_and_odd_shapes_load_as_square_grey(tmp_path):
    path = tmp_path / "rgb.jpeg"
    Image.fromarray(np.full((50, 120, 3), 200, np.uint8)).save(path)
    image = load_image(path, 64)
    assert image.shape == (64, 64) and abs(int(image.mean()) - 200) <= 2


def test_batches_cover_everything_once(cfg):
    data = load_data(cfg).train
    labels = torch.cat([y for _, y in data.batches(7, torch.Generator().manual_seed(0))])
    assert len(labels) == len(data) and labels.sum() == data.labels.sum()


def test_augment_changes_images_but_not_shape_or_range():
    torch.manual_seed(0)
    images = torch.rand(4, 1, 32, 32)
    result = augment(images, Config())
    assert result.shape == images.shape and result.min() >= 0 and result.max() <= 1
    assert not torch.allclose(result, images)


def test_augment_never_mirrors():
    """The heart must stay on its own side."""
    torch.manual_seed(0)
    images = torch.zeros(64, 1, 32, 32)
    images[..., 22:30] = 1
    result = augment(images, Config())
    assert (result[..., 16:].mean(dim=(1, 2, 3)) > result[..., :16].mean(dim=(1, 2, 3))).all()


def test_augment_with_zero_limits_is_identity():
    images = torch.rand(2, 1, 32, 32)
    still = Config(rotate_degrees=0.0, translate=0.0, scale=0.0, contrast=0.0)
    assert torch.allclose(augment(images, still), images, atol=1e-4)
