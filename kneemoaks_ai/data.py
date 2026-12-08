"""Torch dataset over the prepared cache."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from . import regions
from .config import Config
from .labels import Target, wide_matrix


def load_prepared(work: Path) -> tuple[pd.DataFrame, list[Target], pd.DataFrame]:
    """manifest (usable scans only), targets, and the study x target label matrix."""
    work = Path(work)
    targets = [Target.from_dict(d) for d in json.loads((work / "targets.json").read_text())]
    manifest = pd.read_csv(work / "manifest.csv", dtype={"patient_id": str, "participant": str})
    manifest = manifest[manifest.status.fillna("").str.match(r"^(ok|cached)")]
    long = pd.read_csv(work / "targets_long.csv", dtype={"study_id": str})
    y = wide_matrix(long, [t for t in targets if t.modeled])
    return manifest.reset_index(drop=True), targets, y


class KneeDataset(Dataset):
    def __init__(self, manifest: pd.DataFrame, y: pd.DataFrame, cfg: Config, train: bool, stride: int):
        self.rows = manifest.to_dict("records")
        self.y = y
        self.cfg = cfg
        self.train = train
        self.stride = stride
        self.rng = np.random.default_rng()

    def __len__(self) -> int:
        return len(self.rows)

    def _augment(self, imgs: np.ndarray, present: np.ndarray, seg: np.ndarray | None):
        """One shift for every scan and the mask; contrast changes and dropout per scan."""
        c = self.cfg
        s = c.shift_vox
        if s > 0:
            dd, dh, dw = (int(v) for v in self.rng.integers(-s, s + 1, size=3))
            dd = int(np.clip(dd, -s // 2, s // 2))
            imgs = np.stack([_shift(im, (dd, dh, dw), 0) for im in imgs])
            if seg is not None:
                seg = _shift(seg, (dd, dh, dw), 0)
        out = np.empty_like(imgs)
        for k, im in enumerate(imgs):
            g = float(self.rng.uniform(*c.gamma_range))
            a = float(self.rng.uniform(0.85, 1.15))
            b = float(self.rng.uniform(-12, 12))
            f = im.astype(np.float32) / 255.0
            f = np.power(f, g) * 255.0 * a + b
            if self.rng.random() < 0.3:
                f += self.rng.normal(0, 4.0, size=f.shape).astype(np.float32)
            out[k] = np.clip(f, 0, 255).astype(np.uint8)
        present = present.copy()
        if c.series_dropout > 0 and present.sum() > 1:
            drop = (self.rng.random(len(present)) < c.series_dropout) & present
            if drop.sum() >= present.sum():  # always keep one
                drop[self.rng.choice(np.flatnonzero(present))] = False
            present &= ~drop
            out[drop] = 0
        return out, present, seg

    def __getitem__(self, i: int):
        r = self.rows[i]
        imgs, present, seg = load_cached(r["file"], len(self.cfg.series))
        if self.train:
            imgs, present, seg = self._augment(imgs, present, seg)
        H, W = imgs.shape[2:]
        if seg is not None:
            seg_ds = seg[:: self.stride, 2:H:4, 2:W:4].astype(np.int64)
            has_seg = True
        else:
            Dp = len(range(0, imgs.shape[1], self.stride))
            seg_ds = np.full((Dp, H // 4, W // 4), regions.IGNORE, dtype=np.int64)
            has_seg = False
        sid = r["study_id"]
        yv = self.y.loc[sid].to_numpy() if sid in self.y.index else np.full(self.y.shape[1], -1)
        return {
            "image": torch.from_numpy(np.ascontiguousarray(imgs)),
            "present": torch.from_numpy(present.astype(bool)),
            "seg": torch.from_numpy(np.ascontiguousarray(seg_ds)),
            "has_seg": torch.tensor(has_seg),
            "y": torch.from_numpy(yv.astype(np.int64)),
            "idx": torch.tensor(i),
        }


def load_cached(file: str | Path, n_series: int) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """(images (S, D, H, W), present (S,), seg or None) from a cache file; older single-scan files are read as one scan."""
    z = np.load(file)
    if "images" in z:
        imgs, present = z["images"], z["present"].astype(bool)
    else:
        imgs, present = z["image"][None], np.ones(1, bool)
    if imgs.shape[0] != n_series:
        raise ValueError(f"{file} holds {imgs.shape[0]} scans but the model reads {n_series}; prepare again with this config")
    seg = z["seg"] if z["seg"].size else None
    return imgs, present, seg


def _shift(a: np.ndarray, shift, fill) -> np.ndarray:
    out = np.full_like(a, fill)
    src = []
    dst = []
    for n, s in zip(a.shape, shift):
        if s >= 0:
            src.append(slice(0, n - s))
            dst.append(slice(s, n))
        else:
            src.append(slice(-s, n))
            dst.append(slice(0, n + s))
    out[tuple(dst)] = a[tuple(src)]
    return out


def onehot_regions(seg: torch.Tensor, n: int) -> torch.Tensor:
    """(B, D', h, w) labels with IGNORE -> (B, n, D', h, w) one-hot (ignored voxels all zero)."""
    valid = seg != regions.IGNORE
    s = torch.where(valid, seg, torch.zeros_like(seg))
    oh = torch.nn.functional.one_hot(s, n).permute(0, 4, 1, 2, 3).float()
    return oh * valid.unsqueeze(1)
