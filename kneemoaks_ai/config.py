"""Settings, read from a YAML file. Every field has a default suited to one modern GPU."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import yaml


@dataclass
class Config:
    # each scan is read in its own slices, at this pixel size (kept as acquired when within 10%)
    pixel_mm: float = 0.36
    image_size: int = 448  # largest image side; only a larger scan loses its outermost pixels
    thin_slice_mm: float = 1.0  # scans with thinner slices are read at every second slice (with both neighbours)
    # the shared grid that lines the scans up and carries the regions: slices (medial->lateral), SI, AP
    spacing_mm: float = 0.7
    shape: list[int] = field(default_factory=lambda: [160, 232, 232])
    cell: int = 2  # the model grades from cells of this many grid voxels (1.4 mm)
    # scans read per knee (see series.py); the first one present defines the grid
    series: list[str] = field(default_factory=lambda: ["sag_3d"])
    register: bool = True  # rigidly line up each scan with the reference scan
    series_dropout: float = 0.15  # in training, the chance of hiding each scan (at least one stays)
    # labels
    min_abnormal: int = 10  # targets with fewer abnormal training labels are not modeled
    # model
    backbone: str = "resnet34"
    pretrained: bool = True
    slice_stride: int = 2  # one layer of cells every N grid slices
    rim_mm: float = 5.6  # how far outside a region the model may look (osteophytes, extrusion)
    width: int = 128  # feature channels after the backbone
    embed: int = 192  # per-voxel embedding used for pooling
    # training
    epochs: int = 30
    batch_size: int = 2
    lr: float = 3e-4
    backbone_lr: float = 1e-4
    weight_decay: float = 1e-4
    warmup_epochs: float = 1.0
    seg_weight: float = 0.5
    dice_weight: float = 1.0  # overlap (Dice) term of the region loss: every region counts the same, however small
    region_balance: float = 0.5  # a cell of a region weighs 1 / size ** this, so small regions are not skipped
    teacher_regions: float = 0.5  # chance of pooling over the true regions instead of predicted ones
    label_smoothing: float = 0.05
    class_weight_power: float = 0.0  # extra weight for rare grades: 1 / count ** power
    # how much each kind of finding counts in training (1 when not listed), e.g. {"Meniscus": 4}
    category_weights: dict[str, float] = field(default_factory=dict)
    ordinal_weight: float = 1.0  # how much a miss by several grades counts beyond a miss by one
    workers: int = 6
    amp: bool = True
    seed: int = 7
    grad_clip: float = 2.0
    patience: int = 8  # stop after this many epochs without validation improvement
    # augmentation
    shift_vox: int = 10
    gamma_range: list[float] = field(default_factory=lambda: [0.8, 1.25])

    @staticmethod
    def load(path: str | Path | None) -> "Config":
        cfg = Config()
        if path:
            data = yaml.safe_load(Path(path).read_text()) or {}
            known = {f.name for f in fields(Config)}
            unknown = set(data) - known
            if unknown:
                raise ValueError(f"unknown settings in {path}: {sorted(unknown)}")
            for k, v in data.items():
                setattr(cfg, k, v)
        return cfg

    def to_dict(self) -> dict:
        return asdict(self)
