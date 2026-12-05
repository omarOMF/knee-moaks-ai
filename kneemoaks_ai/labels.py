"""Read MOAKS grades from 3DReasonKnee's question files into one table.

3DReasonKnee ships ``data/generate_data/{train,val,test}.json``: one record per question, with
an ``image`` path such as ``/data/images/9010308/00M/20040915_10243212_1.nii.gz`` and a
``final_diagnosis`` JSON string such as::

    {"bounding_box": [...], "final_diagnosis": {"patella_medial_BML": {"Size_of_BML_(including_cyst)": 0, ...}}}

Every ``<region key>/<field>`` pair becomes a target. The files are large (the training file is
about 0.8 GB, most of it reasoning text), so they are streamed rather than loaded.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Iterator

import pandas as pd

from . import regions

_IMAGE_RE = re.compile(r"images/(?P<pid>[^/]+)/(?P<time>[^/]+)/(?P<stem>[^/]+?)\.nii(\.gz)?$")


def study_id_from_image(path: str) -> str | None:
    """``/data/images/9010308/00M/20040915_10243212_1.nii.gz`` -> ``9010308/00M/20040915_10243212_1``."""
    m = _IMAGE_RE.search(path.replace("\\", "/"))
    if not m:
        return None
    return f"{m['pid']}/{m['time']}/{m['stem']}"


def study_id_from_split_row(row: dict) -> str:
    return (
        f"{row['patient_id']}/{row['time']}/{row['study_folder']}_{row['series_folder']}_{row['knee_side']}"
    )


def iter_records(path: Path) -> Iterator[dict]:
    """Records from a JSON array, JSON lines, or a parquet file."""
    path = Path(path)
    if path.suffix == ".parquet":
        df = pd.read_parquet(path, columns=["image", "final_diagnosis"])
        for rec in df.to_dict("records"):
            yield rec
        return
    with open(path, "rb") as fh:
        head = fh.read(4096).lstrip()
    if head.startswith(b"["):
        import ijson

        with open(path, "rb") as fh:
            for rec in ijson.items(fh, "item", use_float=True):
                yield rec
        return
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def parse_diagnosis(value) -> dict[str, dict]:
    """The ``{region: {field: value}}`` part of a ``final_diagnosis`` value."""
    if isinstance(value, str):
        value = value.strip()
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            # Some answers carry text around the JSON: take the outermost object.
            a, b = value.find("{"), value.rfind("}")
            if a < 0 or b <= a:
                return {}
            try:
                value = json.loads(value[a : b + 1])
            except json.JSONDecodeError:
                return {}
    if not isinstance(value, dict):
        return {}
    inner = value.get("final_diagnosis", value)
    if not isinstance(inner, dict):
        return {}
    return {k: v for k, v in inner.items() if isinstance(v, dict)}


def to_int(v) -> int | None:
    if isinstance(v, bool):
        return int(v)
    if isinstance(v, (int, float)):
        return int(round(float(v)))
    if isinstance(v, str):
        s = v.strip().lower()
        if s in ("yes", "true", "present"):
            return 1
        if s in ("no", "false", "absent", "none", "normal"):
            return 0
        try:
            return int(round(float(s)))
        except ValueError:
            return None
    return None


def target_name(region_key: str, fld: str) -> str:
    return f"{region_key}/{fld}"


def split_target(name: str) -> tuple[str, str]:
    region_key, fld = name.split("/", 1)
    return region_key, fld


@dataclass
class ReadStats:
    records: int = 0
    no_image: int = 0
    no_diagnosis: int = 0
    non_numeric: int = 0
    conflicts: int = 0
    keys: Counter = field(default_factory=Counter)


def read_targets(files: dict[str, Path], max_records: int | None = None) -> tuple[pd.DataFrame, ReadStats]:
    """Long table: study_id, split, target, value."""
    stats = ReadStats()
    values: dict[tuple[str, str], int] = {}
    split_of: dict[str, str] = {}
    for split, path in files.items():
        for i, rec in enumerate(iter_records(path)):
            if max_records and i >= max_records:
                break
            stats.records += 1
            sid = study_id_from_image(str(rec.get("image", "")))
            if sid is None:
                stats.no_image += 1
                continue
            diag = parse_diagnosis(rec.get("final_diagnosis"))
            if not diag:
                stats.no_diagnosis += 1
                continue
            split_of.setdefault(sid, split)
            for region_key, fields in diag.items():
                for fld, raw in fields.items():
                    v = to_int(raw)
                    if v is None:
                        stats.non_numeric += 1
                        continue
                    name = target_name(region_key, fld)
                    stats.keys[name] += 1
                    old = values.get((sid, name))
                    if old is not None and old != v:
                        stats.conflicts += 1
                        v = max(old, v)
                    values[(sid, name)] = v
    rows = [(sid, split_of[sid], t, v) for (sid, t), v in values.items()]
    df = pd.DataFrame(rows, columns=["study_id", "split", "target", "value"])
    return df, stats


@dataclass
class Target:
    name: str
    region_key: str
    field: str
    n_classes: int
    counts: list[int]
    roi: tuple[str, ...]
    category: str
    label: str
    structure: str
    modeled: bool = True

    def to_dict(self) -> dict:
        d = self.__dict__.copy()
        d["roi"] = list(self.roi)
        return d

    @staticmethod
    def from_dict(d: dict) -> "Target":
        d = dict(d)
        d["roi"] = tuple(d["roi"])
        return Target(**d)


def build_vocabulary(df: pd.DataFrame, min_abnormal: int = 10, max_classes: int = 12) -> list[Target]:
    """One Target per name, with class counts from the training split.

    Targets with fewer than ``min_abnormal`` non-zero training labels are kept in the list but
    marked ``modeled=False``: too rare to learn, reported as such.
    """
    out: list[Target] = []
    train = df[df.split == "train"]
    for name, g in df.groupby("target", sort=True):
        region_key, fld = split_target(name)
        vmax = int(g.value.clip(lower=0).max())
        n_classes = max(2, min(vmax + 1, max_classes))
        tv = train[train.target == name].value.clip(0, n_classes - 1)
        counts = [int((tv == c).sum()) for c in range(n_classes)]
        modeled = sum(counts[1:]) >= min_abnormal and counts[0] > 0
        out.append(
            Target(
                name=name,
                region_key=region_key,
                field=fld,
                n_classes=n_classes,
                counts=counts,
                roi=regions.roi_of(region_key),
                category=regions.category_of(region_key),
                label=regions.pretty_name(region_key, fld),
                structure=regions.structure_of(region_key),
                modeled=modeled,
            )
        )
    return out


def wide_matrix(df: pd.DataFrame, targets: Iterable[Target]) -> pd.DataFrame:
    """study_id x target, -1 where missing."""
    names = [t.name for t in targets]
    w = df.pivot_table(index="study_id", columns="target", values="value", aggfunc="max")
    w = w.reindex(columns=names)
    return w.fillna(-1).astype(int)


def summarize(stats: ReadStats, targets: list[Target], df: pd.DataFrame) -> str:
    lines = [
        f"records read: {stats.records}",
        f"studies: {df.study_id.nunique()} "
        + " ".join(f"{s}={n}" for s, n in df.groupby('split').study_id.nunique().items()),
        f"targets: {len(targets)} ({sum(t.modeled for t in targets)} common enough to model)",
    ]
    if stats.no_image or stats.no_diagnosis or stats.non_numeric or stats.conflicts:
        lines.append(
            f"skipped: {stats.no_image} without image path, {stats.no_diagnosis} without diagnosis, "
            f"{stats.non_numeric} non-numeric values; {stats.conflicts} conflicting duplicates (kept the higher)"
        )
    by_cat = defaultdict(list)
    for t in targets:
        by_cat[t.category].append(t)
    for cat, ts in sorted(by_cat.items()):
        lines.append(f"  {cat}: {len(ts)} targets")
        for t in ts:
            flag = "" if t.modeled else "  (too rare, not modeled)"
            roi = ",".join(t.roi)
            lines.append(f"    {t.name:<70} classes={t.n_classes} train counts={t.counts} roi={roi}{flag}")
    return "\n".join(lines)
