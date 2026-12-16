"""Find PlantVillage on disk and split it without leaking near-duplicates."""

from __future__ import annotations

import os
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from .config import IMAGE_EXTENSIONS, Config

# Folders that hold altered or partial copies of the data. They are used only
# when nothing better is attached.
_AVOID = {"grayscale", "gray", "segmented", "augmented", "test", "valid", "val", "validation"}


@dataclass(frozen=True)
class Sample:
    path: str
    label: int
    group: str


@dataclass
class Splits:
    classes: list[str]
    train: list[Sample]
    val: list[Sample]
    test: list[Sample]

    def counts(self) -> list[tuple[str, int, int, int]]:
        per = [Counter(s.label for s in part) for part in (self.train, self.val, self.test)]
        return [(c, per[0][i], per[1][i], per[2][i]) for i, c in enumerate(self.classes)]


def load_rgb(path: str | Path) -> Image.Image:
    """Open an image upright (phones store rotation in EXIF) and in RGB."""
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def pretty_class(folder: str, crop: str) -> str:
    """'Tomato__Tomato_YellowLeaf__Curl_Virus' -> 'YellowLeaf Curl Virus'."""
    words = re.sub(r"[_\s]+", " ", folder).strip()
    while words.lower().startswith(crop.lower() + " "):
        words = words[len(crop) + 1 :]
    return words[:1].upper() + words[1:]


def discover_dataset(search_root: str | Path, crop: str) -> tuple[Path, dict[str, list[str]]]:
    """Return the best folder under ``search_root`` holding ``<crop>...`` class folders.

    Kaggle copies of PlantVillage differ in nesting and several ship the same
    images more than once (a nested duplicate, or color/grayscale/segmented
    variants). Exactly one parent folder is chosen, so copies are never mixed.
    """
    search_root = Path(search_root)
    if not search_root.is_dir():
        raise FileNotFoundError(f"{search_root} is not a folder")

    candidates: dict[Path, dict[str, list[str]]] = defaultdict(dict)
    seen_folders: list[str] = []
    for folder, subfolders, files in os.walk(search_root, followlinks=True):
        subfolders.sort()
        images = [f for f in files if Path(f).suffix.lower() in IMAGE_EXTENSIONS]
        if not images:
            continue
        path = Path(folder)
        seen_folders.append(path.name)
        if path.name.lower().startswith(crop.lower()):
            candidates[path.parent][path.name] = [str(path / f) for f in sorted(images)]

    candidates = {p: c for p, c in candidates.items() if len(c) >= 2}
    if not candidates:
        found = ", ".join(sorted(set(seen_folders))[:8]) or "no image folders at all"
        raise FileNotFoundError(
            f"No parent folder with at least two '{crop}*' class folders under {search_root}. "
            f"Found: {found}. On Kaggle, use Add Input and attach a PlantVillage dataset."
        )

    def rank(parent: Path):
        relative = parent.relative_to(search_root)
        tokens = set(re.split(r"[^a-z]+", str(relative).lower()))
        classes = candidates[parent]
        total = sum(len(v) for v in classes.values())
        return (len(tokens & _AVOID), -len(classes), -total, len(relative.parts), str(relative))

    best = min(candidates, key=rank)
    return best, candidates[best]


def group_key(path: str | Path, frames_per_group: int) -> str:
    """Key shared by photos that probably show the same physical leaf.

    PlantVillage names look like ``<uuid>___RS_HL 0571.JPG``: a source code and
    a camera frame number. Leaves were photographed several times, so nearby
    frames are near-duplicates. Offline-augmented copies (``..._90deg.JPG``)
    keep the original frame number and therefore land in the same group.
    """
    stem = Path(path).stem
    if "___" in stem:
        shot = stem.split("___", 1)[1]
        match = re.match(r"(.*?[ _])(\d+)", shot)
        if match:
            source = match.group(1).strip(" _").lower()
            return f"{source}#{int(match.group(2)) // frames_per_group}"
    return image_key(path)


def image_key(path: str | Path) -> str:
    """File stem without the suffixes that offline augmentation adds."""
    stem = Path(path).stem
    return re.sub(r"(_(new)?\d+deg(flip(lr|tb))?|_flip(lr|tb))+$", "", stem, flags=re.I).lower()


def make_splits(class_files: dict[str, list[str]], cfg: Config) -> Splits:
    """Stratified train/val/test split in which no group crosses a boundary."""
    rng = np.random.default_rng(cfg.seed)
    folders = sorted(class_files)
    parts: dict[str, list[Sample]] = {"train": [], "val": [], "test": []}

    for label, folder in enumerate(folders):
        groups: dict[str, list[str]] = defaultdict(list)
        for path in class_files[folder]:
            groups[group_key(path, cfg.frames_per_group)].append(path)
        if len(groups) < 10:  # too few capture sessions to split by; fall back to single images
            groups = defaultdict(list)
            for path in class_files[folder]:
                groups[image_key(path)].append(path)
        if len(groups) < 3:
            raise ValueError(f"Class '{folder}' has fewer than 3 distinct images")

        keys = sorted(groups)
        rng.shuffle(keys)

        if cfg.max_per_class is not None:  # cap by whole groups
            kept, total = [], 0
            for key in keys:
                if total >= cfg.max_per_class and len(kept) >= 3:
                    break
                kept.append(key)
                total += len(groups[key])
            keys = kept

        total = sum(len(groups[k]) for k in keys)
        want = {"test": cfg.test_fraction * total, "val": cfg.val_fraction * total}
        have: Counter = Counter()
        for position, key in enumerate(keys):
            remaining = len(keys) - position
            if have["test"] < want["test"] and remaining > 2:
                part = "test"
            elif have["val"] < want["val"] and (remaining > 1 or not have["val"]):
                part = "val"
            else:
                part = "train"
            have[part] += len(groups[key])
            parts[part] += [Sample(p, label, f"{folder}/{key}") for p in groups[key]]

    classes = [pretty_class(f, cfg.crop) for f in folders]
    if len(set(classes)) != len(classes):
        classes = folders
    return Splits(classes, parts["train"], parts["val"], parts["test"])
