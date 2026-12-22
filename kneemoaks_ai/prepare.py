"""Build the training cache: per knee, its scans on one standardized grid + region mask + targets.

3DReasonKnee lists one DESS series per knee, with its mask and MOAKS grades. The other scans the
model reads (see series.py) are found in the same OAI study by their series descriptions, put on the
grid of the reference scan, and registered to it; the mask follows the DESS scan's transform.
"""

from __future__ import annotations

import json
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import imaging, labels, regions, series
from .config import Config


@dataclass
class Sources:
    reasonknee: Path  # the 3DReasonKnee "data" folder
    oai_images: Path | None  # OAI image packages (DICOM)
    nifti: Path | None  # already-converted NIfTI images, laid out like 3DReasonKnee's data/images
    masks: Path | None  # unzipped 3DReasonKnee masks


def split_files(reasonknee: Path) -> dict[str, Path]:
    d = Path(reasonknee) / "split_files"
    out = {s: d / f"{s}_split.csv" for s in ("train", "val", "test")}
    missing = [str(p) for p in out.values() if not p.exists()]
    if missing:
        raise FileNotFoundError("3DReasonKnee split files not found: " + ", ".join(missing))
    return out


def label_files(reasonknee: Path) -> dict[str, Path]:
    d = Path(reasonknee) / "generate_data"
    out = {}
    for s in ("train", "val", "test"):
        for ext in (".json", ".jsonl", ".parquet"):
            p = d / f"{s}{ext}"
            if p.exists():
                out[s] = p
                break
    if not out:
        raise FileNotFoundError(f"no question files in {d} (expected train.json, val.json, test.json)")
    return out


def find_masks_dir(src: Sources) -> Path | None:
    if src.masks and Path(src.masks).exists():
        return Path(src.masks)
    for cand in (Path(src.reasonknee) / "masks", Path(src.reasonknee).parent / "masks"):
        if cand.exists():
            return cand
    return None


def studies_table(src: Sources) -> pd.DataFrame:
    rows = []
    for split, f in split_files(src.reasonknee).items():
        df = pd.read_csv(f, dtype=str)
        df["split"] = split
        rows.append(df)
    df = pd.concat(rows, ignore_index=True)
    df["study_id"] = [labels.study_id_from_split_row(r) for r in df.to_dict("records")]
    df["participant"] = df["patient_id"].astype(str)
    return df.drop_duplicates("study_id")


def _stem(row: dict) -> str:
    return f"{row['study_folder']}_{row['series_folder']}_{row['knee_side']}"


def _nifti_path(row: dict, src: Sources) -> Path | None:
    if not src.nifti:
        return None
    for ext in (".nii.gz", ".nii"):
        p = Path(src.nifti) / str(row["patient_id"]) / str(row["time"]) / f"{_stem(row)}{ext}"
        if p.exists():
            return p
    return None


def _index_files(folder: Path | None, suffixes=(".nii.gz", ".nii")) -> dict[str, Path]:
    out: dict[str, Path] = {}
    if folder is None:
        return out
    for p in Path(folder).rglob("*"):
        if p.is_file() and p.name.endswith(suffixes):
            out.setdefault(p.name, p)
    return out


def _mask_path(row: dict, masks: dict[str, Path]) -> Path | None:
    lf = str(row.get("label_filepath", "") or "")
    if not lf or lf == "nan":
        return None
    return masks.get(Path(lf).name)


def _to_nifti(folder: Path, dest: Path) -> Path:
    return imaging.series_to_nifti({"path": Path(folder), "files": imaging.dicom_files(Path(folder)), "uid": ""}, dest)


def _prepare_one(args) -> dict:
    row, nifti, dess, others, mask, cfg, out_dir = args
    sid = row["study_id"]
    out = out_dir / "cache" / (sid.replace("/", "__") + ".npz")
    try:
        if out.exists():
            return {"study_id": sid, "status": "cached", "file": str(out)}
        base = out_dir / "nifti" / str(row["patient_id"]) / str(row["time"])
        files: dict[str, Path] = {}
        if nifti is not None:
            files["sag_3d"] = nifti
        elif dess is not None:
            files["sag_3d"] = imaging.dicom_to_nifti(dess, base / f"{_stem(row)}.nii.gz")
        for role, folder in (others or {}).items():
            if role in cfg.series and role not in files:
                files[role] = folder if Path(folder).is_file() else _to_nifti(folder, base / f"{_stem(row)}_{role}.nii.gz")
        roles = list(cfg.series)
        if mask is not None and "sag_3d" in files and "sag_3d" not in roles:
            roles.append("sag_3d")  # read only to carry the mask across
        if not any(r in files for r in cfg.series):
            return {"study_id": sid, "status": "image not found"}
        side = imaging.side_code(row["knee_side"])
        scans, seg, geo, reg = imaging.build_scans(
            files, roles, side, cfg.spacing_mm, tuple(cfg.shape), cfg.pixel_mm, cfg.image_size, mask_file=mask,
            lut=regions.mask_lut(), register=cfg.register,
        )
        if seg is not None:
            reg["meniscus_horns"] = regions.split_meniscus(seg)
        present = np.array([r in scans for r in cfg.series])
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out,
            **{f"scan_{r}": scans[r].data for r in cfg.series if r in scans},
            **{f"map_{r}": scans[r].to_scan for r in cfg.series if r in scans},
            **{f"mm_{r}": scans[r].slice_mm for r in cfg.series if r in scans},
            present=present,
            roles=np.array(cfg.series),
            seg=seg if seg is not None else np.zeros(0, np.uint8),
            geometry=json.dumps(geo.to_dict()),
            registration=json.dumps(reg),
        )
        have = ",".join(r for r, p in zip(cfg.series, present) if p)
        return {"study_id": sid, "status": "ok" if seg is not None else "ok (no mask)", "file": str(out), "scans": have,
                "shift_mm": max([v["shift_mm"] for v in reg.values() if isinstance(v, dict) and "shift_mm" in v], default=0.0),
                "horns": ",".join(sorted(set(reg.get("meniscus_horns", {}).values())))}
    except Exception as e:  # noqa: BLE001 - report and carry on with the other scans
        return {"study_id": sid, "status": f"error: {e}", "trace": traceback.format_exc(limit=3)}


def prepare(src: Sources, cfg: Config, out_dir: Path, workers: int = 4, limit: int | None = None,
            splits: tuple[str, ...] = ("train", "val", "test"), log=print,
            from_work: Path | None = None) -> pd.DataFrame:
    """``from_work``: prepare again exactly the knees another work folder holds, from the images it converted."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    import yaml

    (out_dir / "config.yaml").write_text(yaml.safe_dump(cfg.to_dict(), sort_keys=False))
    log("Reading MOAKS grades from 3DReasonKnee question files…")
    df_targets, stats = labels.read_targets(label_files(src.reasonknee))
    vocab = labels.build_vocabulary(df_targets, min_abnormal=cfg.min_abnormal)
    (out_dir / "targets.json").write_text(json.dumps([t.to_dict() for t in vocab], indent=1))
    df_targets.to_csv(out_dir / "targets_long.csv", index=False)
    (out_dir / "labels_summary.txt").write_text(labels.summarize(stats, vocab, df_targets))
    log(f"  {df_targets.study_id.nunique()} scans with grades, {len(vocab)} targets "
        f"({sum(t.modeled for t in vocab)} modeled)")

    studies = studies_table(src)
    studies = studies[studies.split.isin(splits)]
    studies = studies[studies.study_id.isin(set(df_targets.study_id))]
    if from_work:
        before = pd.read_csv(Path(from_work) / "manifest.csv", dtype=str)
        studies = studies[studies.study_id.isin(set(before.study_id[before.status.str.match(r"^(ok|cached)")]))]
        src = Sources(src.reasonknee, None, Path(from_work) / "nifti", src.masks)
    log(f"  {len(studies)} scans listed")

    series_index = None
    if src.oai_images:
        log(f"Indexing OAI series under {src.oai_images}…")
        series_index = imaging.index_series_folders(Path(src.oai_images))
        log(f"  {len(series_index)} series folders found")
    masks_dir = find_masks_dir(src)
    log(f"Masks: {masks_dir or 'not found (regions will be learned without them for those scans)'}")

    masks = _index_files(masks_dir)
    if masks_dir is not None:
        log(f"  {len(masks)} mask files")
    role_index = None
    if src.oai_images:
        # also finds the DESS when the unpacked folders don't follow OAI's <patient>/<date>/<series> layout
        log("Reading one DICOM header per series to find each knee's scans by series description…")
        role_index = series.index_oai_headers(Path(src.oai_images), log=log)
    jobs = []
    for r in studies.to_dict("records"):
        key = (str(r["patient_id"]), str(r["study_folder"]), str(r["series_folder"]))
        dess = series_index.get(key) if series_index else None
        found = (series.oai_roles_for(role_index, r["patient_id"], r["study_folder"], imaging.side_code(r["knee_side"]))
                 if role_index else {})
        dess = dess or found.get("sag_3d")
        others = {k: v for k, v in found.items() if k in cfg.series}
        if from_work:
            d = Path(from_work) / "nifti" / str(r["patient_id"]) / str(r["time"])
            others = {k: f for k in cfg.series if k != "sag_3d" and (f := d / f"{_stem(r)}_{k}.nii.gz").exists()}
        jobs.append((r, _nifti_path(r, src), dess, others, _mask_path(r, masks), cfg, out_dir))
    # with a partial download, work only on the knees that are here
    jobs = [j for j in jobs if j[1] is not None or j[2] is not None or j[3]]
    if limit:
        here = studies[studies.study_id.isin({j[0]["study_id"] for j in jobs})]
        studies = here.groupby("split").head(limit)  # keeps every column, including split
        jobs = [j for j in jobs if j[0]["study_id"] in set(studies.study_id)]
    log(f"  {len(jobs)} scans to prepare")
    results = []
    if workers <= 1:
        for i, j in enumerate(jobs, 1):
            results.append(_prepare_one(j))
            if i % 25 == 0 or i == len(jobs):
                log(f"  {i}/{len(jobs)}")
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_prepare_one, j) for j in jobs]
            for i, f in enumerate(as_completed(futs), 1):
                results.append(f.result())
                if i % 25 == 0 or i == len(jobs):
                    log(f"  {i}/{len(jobs)}")

    res = pd.DataFrame(results, columns=None if results else ["study_id", "status"])
    manifest = studies.merge(res, on="study_id", how="left")
    manifest["status"] = manifest.status.fillna("image not found")
    manifest.to_csv(out_dir / "manifest.csv", index=False)
    counts = manifest.status.fillna("not attempted").str.split(":").str[0].value_counts()
    log("Prepared: " + ", ".join(f"{k} {v}" for k, v in counts.items()))
    if "scans" in manifest:
        have = manifest.scans.dropna().value_counts()
        log("Scans per knee: " + ", ".join(f"{k} {v}" for k, v in have.items()))
    if "shift_mm" in manifest and manifest.shift_mm.notna().any():
        big = manifest.sort_values("shift_mm", ascending=False).head(5)
        log("Largest shifts (check these): " + ", ".join(f"{r.study_id} {r.shift_mm:.1f} mm" for r in big.itertuples() if r.shift_mm == r.shift_mm))
        log("Meniscal horns from: " + ", ".join(f"{k or 'none'} {v}" for k, v in manifest.horns.dropna().value_counts().items()))
    errs = manifest[manifest.status.fillna("").str.startswith("error")]
    if len(errs):
        log("First errors:")
        for r in errs.head(5).to_dict("records"):
            log(f"  {r['study_id']}: {r['status']}")
    return manifest
