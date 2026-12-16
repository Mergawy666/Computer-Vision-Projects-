from collections import Counter

import pytest
from PIL import Image

from leafclassifier.config import Config
from leafclassifier.data import discover_dataset, group_key, load_rgb, make_splits, pretty_class


def _touch(folder, names):
    folder.mkdir(parents=True, exist_ok=True)
    for name in names:
        (folder / name).touch()


def test_discovery_prefers_color_over_other_variants(tmp_path):
    base = tmp_path / "datasets" / "someone" / "plantvillage-dataset" / "plantvillage dataset"
    for variant in ("color", "grayscale", "segmented"):
        for cls in ("Tomato___healthy", "Tomato___Late_blight", "Potato___healthy"):
            _touch(base / variant / cls, ["a.JPG", "b.jpg"])
    root, files = discover_dataset(tmp_path, "Tomato")
    assert root == base / "color"
    assert sorted(files) == ["Tomato___Late_blight", "Tomato___healthy"]


def test_discovery_does_not_mix_nested_duplicate(tmp_path):
    for parent in ("PlantVillage", "plantvillage/PlantVillage"):
        for cls in ("Tomato_healthy", "Tomato_Late_blight"):
            _touch(tmp_path / parent / cls, ["a.JPG", "notes.txt"])
    root, files = discover_dataset(tmp_path, "Tomato")
    assert root == tmp_path / "PlantVillage"
    assert all(len(paths) == 1 for paths in files.values())


def test_discovery_prefers_train_over_test_split(tmp_path):
    for part in ("test", "train", "valid"):
        for cls in ("Potato___healthy", "Potato___Late_blight"):
            _touch(tmp_path / "ds" / part / cls, ["a.jpg"])
    assert discover_dataset(tmp_path, "Potato")[0].name == "train"


def test_discovery_error_says_what_to_do(tmp_path):
    _touch(tmp_path / "cats", ["a.jpg"])
    with pytest.raises(FileNotFoundError, match="Add Input"):
        discover_dataset(tmp_path, "Tomato")


@pytest.mark.parametrize(
    "folder, expected",
    [
        ("Tomato___Early_blight", "Early blight"),
        ("Tomato_healthy", "Healthy"),
        ("Tomato__Tomato_YellowLeaf__Curl_Virus", "YellowLeaf Curl Virus"),
        ("Tomato___Spider_mites Two-spotted_spider_mite", "Spider mites Two-spotted spider mite"),
    ],
)
def test_pretty_class(folder, expected):
    assert pretty_class(folder, "Tomato") == expected


def test_group_key_joins_neighbouring_frames_and_augmented_copies():
    a = group_key("0a1b___RS_HL 0571.JPG", 10)
    assert a == group_key("ffff___RS_HL 0578.JPG", 10)
    assert a == group_key("0a1b___RS_HL 0571_new30degFlipLR.JPG", 10)
    assert a != group_key("0a1b___RS_HL 0581.JPG", 10)
    assert a != group_key("0a1b___GHLB2 Leaf 0571.JPG", 10)
    assert group_key("leaf_flipLR.jpg", 10) == group_key("leaf.jpg", 10)


def test_splits_do_not_share_files_or_groups(splits, cfg):
    parts = (splits.train, splits.val, splits.test)
    for field in ("path", "group"):
        sets = [{getattr(s, field) for s in part} for part in parts]
        assert not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])
    assert sum(map(len, parts)) == 160
    for _, train, val, test in splits.counts():
        assert train > val >= 4 and test >= 4


def test_split_is_deterministic_and_respects_cap(dataset):
    files = discover_dataset(dataset, "Tomato")[1]
    cfg = Config(max_per_class=12, frames_per_group=2)
    first, second = make_splits(files, cfg), make_splits(files, cfg)
    assert first == second
    everything = first.train + first.val + first.test
    assert set(Counter(s.label for s in everything).values()) == {12}


def test_tiny_class_is_rejected(tmp_path):
    for cls in ("Tomato_healthy", "Tomato_Late_blight"):
        _touch(tmp_path / cls, ["a.jpg", "b.jpg"])
    with pytest.raises(ValueError, match="fewer than 3"):
        make_splits(discover_dataset(tmp_path, "Tomato")[1], Config())


def test_load_rgb_handles_alpha_and_exif_rotation(tmp_path):
    Image.new("RGBA", (8, 8), (0, 255, 0, 128)).save(tmp_path / "a.png")
    assert load_rgb(tmp_path / "a.png").mode == "RGB"
    exif = Image.Exif()
    exif[0x0112] = 6  # rotated 90 degrees
    Image.new("RGB", (40, 20)).save(tmp_path / "b.jpg", exif=exif)
    assert load_rgb(tmp_path / "b.jpg").size == (20, 40)


@pytest.mark.parametrize(
    "bad", [{"arch": "vgg"}, {"val_fraction": 0}, {"epochs": 0}, {"test_fraction": 0.7}]
)
def test_config_rejects_bad_values(bad):
    with pytest.raises(ValueError):
        Config(**bad)
