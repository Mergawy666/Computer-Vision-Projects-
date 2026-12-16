"""Every tunable number in the project lives here."""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class Config:
    # Data
    crop: str = "Tomato"  # class-folder prefix: "Tomato" (10 classes) or "Potato" (3)
    max_per_class: int | None = 800  # cap on images per class; None uses everything
    val_fraction: float = 0.15
    test_fraction: float = 0.15
    frames_per_group: int = 10  # consecutive camera frames kept in the same split
    seed: int = 42

    # Classical baseline
    classical_size: int = 128
    hist_bins: int = 32
    knn_neighbors: int = 5
    rf_trees: int = 300

    # CNN
    arch: str = "mobilenet_v2"  # or "resnet18"
    pretrained: bool = True
    image_size: int = 224
    hidden_units: int = 256
    dropout: float = 0.3
    epochs: int = 6
    batch_size: int = 64
    learning_rate: float = 2e-3
    weight_decay: float = 1e-4
    num_workers: int = 4

    # Inference
    low_confidence: float = 0.60

    def __post_init__(self) -> None:
        if self.arch not in ("mobilenet_v2", "resnet18"):
            raise ValueError(f"Unknown arch {self.arch!r}; use 'mobilenet_v2' or 'resnet18'")
        if not (0 < self.val_fraction < 1 and 0 < self.test_fraction < 1):
            raise ValueError("val_fraction and test_fraction must be between 0 and 1")
        if self.val_fraction + self.test_fraction >= 0.8:
            raise ValueError("val_fraction + test_fraction leaves too little training data")
        if self.epochs < 1 or self.frames_per_group < 1:
            raise ValueError("epochs and frames_per_group must be at least 1")

    def to_dict(self) -> dict:
        return asdict(self)


# ImageNet statistics expected by the pretrained torchvision backbones.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
