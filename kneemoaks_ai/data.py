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
from .imaging import Scan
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
    def __init__(self, manifest: pd.DataFrame, y: pd.DataFrame, cfg: Config, train: bool):
        self.rows = manifest.to_dict("records")
        self.y = y
        self.cfg = cfg
        self.train = train
        self.rng = np.random.default_rng()

    def __len__(self) -> int:
        return len(self.rows)

    def _augment(self, scans: list[Scan | None], seg: np.ndarray | None):
        """One shift of the shared grid for every scan and the regions; contrast changes and dropout per scan."""
        c = self.cfg
        s = c.shift_vox
        if s > 0:
            v = [int(x) for x in self.rng.integers(-s, s + 1, size=3)]
            v[0] = int(np.clip(v[0], -s // 2, s // 2))
            t = np.eye(4)
            t[:3, 3] = v
            scans = [x and Scan(x.data, x.to_scan @ t, x.slice_mm) for x in scans]
            if seg is not None:
                seg = _shift(seg, tuple(-x for x in v), 0)
        here = [k for k, x in enumerate(scans) if x is not None]
        if c.series_dropout > 0 and len(here) > 1:
            drop = [k for k in here if self.rng.random() < c.series_dropout]
            if len(drop) == len(here):  # always keep one
                drop.remove(int(self.rng.choice(here)))
            scans = [None if k in drop else x for k, x in enumerate(scans)]
        out: list[Scan | None] = []
        for x in scans:
            if x is None:
                out.append(None)
                continue
            g = float(self.rng.uniform(*c.gamma_range))
            a, b = float(self.rng.uniform(0.85, 1.15)), float(self.rng.uniform(-12, 12))
            lut = np.clip((np.arange(256) / 255.0) ** g * 255.0 * a + b, 0, 255)
            if self.rng.random() < 0.3:
                f = lut.astype(np.float32)[x.data] + self.rng.normal(0, 4.0, size=x.data.shape).astype(np.float32)
                d = np.clip(f, 0, 255).astype(np.uint8)
            else:
                d = lut.astype(np.uint8)[x.data]
            pad = [int(q) for q in self.rng.integers(0, 8, size=2)]  # so a structure doesn't always meet the same cells
            m = np.eye(4)
            m[1, 3], m[2, 3] = pad
            size = c.image_size
            d = np.pad(d, ((0, 0), (pad[0], 0), (pad[1], 0)))[:, : max(size, x.data.shape[1]), : max(size, x.data.shape[2])]
            out.append(Scan(d, m @ x.to_scan, x.slice_mm))
        return out, seg

    def __getitem__(self, i: int):
        r = self.rows[i]
        scans, seg = load_cached(r["file"], self.cfg.series)
        if self.train:
            scans, seg = self._augment(scans, seg)
        sid = r["study_id"]
        yv = self.y.loc[sid].to_numpy() if sid in self.y.index else np.full(self.y.shape[1], -1)
        return {"scans": scans, "seg": cell_regions(seg, self.cfg), "y": yv.astype(np.int64), "idx": i}


def grid_cells(cfg: Config) -> tuple[int, int, int]:
    """How many cells the shared grid has (slices, rows, columns)."""
    D, H, W = cfg.shape
    return len(range(0, D, cfg.slice_stride)), H // cfg.cell, W // cfg.cell


def cell_regions(seg: np.ndarray | None, cfg: Config) -> np.ndarray | None:
    """The region at each cell's position (see model.py: slice_stride * i, cell * j + cell // 2)."""
    if seg is None:
        return None
    c, (_, h, w) = cfg.cell, grid_cells(cfg)
    return seg[:: cfg.slice_stride, c // 2 :: c, c // 2 :: c][:, :h, :w].astype(np.int64)


def pack(scans: list[list[Scan | None]], cfg: Config) -> dict[str, torch.Tensor]:
    """A batch of knees for the model: every slice of every scan in one stack, and where each one belongs.

    ``pix`` (slices, H, W) uint8, padded to one size; ``win`` (N, 3): the slices the encoder reads, each with its two
    neighbours; ``span`` (B, S, 3): first window, number of windows and slice step of each scan (0 windows: not
    there); ``map`` (B, S, 4, 4): grid voxel -> (slice, row, column); ``size`` (B, S, 3): the scan's real size.
    """
    B, S = len(scans), len(cfg.series)
    real = [x for row in scans for x in row if x is not None]
    H = -(-max(x.data.shape[1] for x in real) // 32) * 32
    W = -(-max(x.data.shape[2] for x in real) // 32) * 32
    pix = np.zeros((sum(x.data.shape[0] for x in real), H, W), np.uint8)
    win, at = [], 0
    span, maps, size = np.zeros((B, S, 3), np.int64), np.tile(np.eye(4, dtype=np.float32), (B, S, 1, 1)), np.zeros((B, S, 3), np.float32)
    for b, row in enumerate(scans):
        for k, x in enumerate(row):
            if x is None:
                continue
            n, h, w = x.data.shape
            pix[at : at + n, :h, :w] = x.data
            step = 2 if x.slice_mm < cfg.thin_slice_mm else 1
            c = np.arange(0, n, step)
            span[b, k] = len(win), len(c), step
            win.extend((at + np.clip(np.stack([c - 1, c, c + 1], 1), 0, n - 1)).tolist())
            maps[b, k], size[b, k] = x.to_scan, (n, h, w)
            at += n
    return {"pix": torch.from_numpy(pix), "win": torch.tensor(win, dtype=torch.long), "span": torch.from_numpy(span),
            "map": torch.from_numpy(maps), "size": torch.from_numpy(size)}


class Collate:
    def __init__(self, cfg: Config):
        self.cfg = cfg

    def __call__(self, items: list[dict]) -> dict:
        none = np.full(grid_cells(self.cfg), regions.IGNORE, np.int64)
        return {
            "scans": pack([x["scans"] for x in items], self.cfg),
            "seg": torch.from_numpy(np.stack([none if x["seg"] is None else x["seg"] for x in items])),
            "has_seg": torch.tensor([x["seg"] is not None for x in items]),
            "y": torch.from_numpy(np.stack([x["y"] for x in items])),
            "idx": torch.tensor([x["idx"] for x in items]),
        }


def to_device(scans: dict[str, torch.Tensor], dev) -> dict[str, torch.Tensor]:
    return {k: v.to(dev, non_blocking=True) for k, v in scans.items()}


def load_cached(file: str | Path, roles: list[str]) -> tuple[list[Scan | None], np.ndarray | None]:
    """(one Scan or None per role, regions on the shared grid or None) from a cache file."""
    z = np.load(file)
    if "images" in z or "image" in z:
        raise ValueError(f"{file} was prepared by the older version, which shrank the scans; prepare again into a new folder")
    scans = [Scan(z[f"scan_{r}"], z[f"map_{r}"], float(z[f"mm_{r}"])) if f"scan_{r}" in z else None for r in roles]
    if not any(x is not None for x in scans):
        raise ValueError(f"{file} has none of the scans {roles}")
    seg = z["seg"] if z["seg"].size else None
    return scans, seg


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
