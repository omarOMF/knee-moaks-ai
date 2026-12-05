"""Score one knee MRI with a trained model."""

from __future__ import annotations

import re
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import imaging, regions
from .labels import Target
from .model import load_checkpoint
from .train import pick_device


@dataclass
class Prediction:
    study: dict
    geometry: imaging.Geometry
    volume: np.ndarray  # (D, H, W) uint8, standardized
    regions: np.ndarray  # (D, H, W) uint8 seg class per voxel
    targets: list[Target]
    probs: np.ndarray  # (T, K)
    attention: np.ndarray  # (T, D', h, w) float16, each target's map scaled to max 1
    stride: int
    thresholds: dict[str, float] = field(default_factory=dict)
    model_info: dict = field(default_factory=dict)

    @property
    def grades(self) -> np.ndarray:
        """Abnormal when P(abnormal) passes the target's threshold (chosen on validation), then the likeliest grade."""
        from .metrics import decide

        return np.array([
            int(decide(self.probs[i : i + 1, : t.n_classes], self.thresholds.get(t.name, 0.5))[0])
            for i, t in enumerate(self.targets)
        ])

    @property
    def p_abnormal(self) -> np.ndarray:
        return 1.0 - self.probs[:, 0]

    def flagged(self, i: int) -> bool:
        t = self.targets[i]
        return bool(self.p_abnormal[i] >= self.thresholds.get(t.name, 0.5))

    def peak(self, i: int) -> tuple[int, int, int]:
        """Voxel (d, h, w) where target i's attention is highest."""
        a = self.attention[i]
        dp, hc, wc = np.unravel_index(int(np.argmax(a.astype(np.float32))), a.shape)
        D, H, W = self.volume.shape
        cell = H // a.shape[1]
        return (min(D - 1, dp * self.stride), min(H - 1, hc * cell + cell // 2), min(W - 1, wc * cell + cell // 2))


def _study_info(ds, series_dir: Path | None) -> dict:
    g = lambda tag: str(getattr(ds, tag, "") or "") if ds is not None else ""  # noqa: E731
    return {
        "patient_id": g("PatientID"),
        "accession_number": g("AccessionNumber"),
        "study_date": g("StudyDate"),
        "study_instance_uid": g("StudyInstanceUID"),
        "series_instance_uid": g("SeriesInstanceUID"),
        "series_description": g("SeriesDescription"),
        "frame_of_reference_uid": g("FrameOfReferenceUID"),
        "source": str(series_dir) if series_dir else "",
    }


def resolve_input(path: Path, side: str | None, prefer=("DESS",)) -> tuple[Path, str, dict, Path | None]:
    """(NIfTI file, side, study info, DICOM series folder) for a DICOM folder or NIfTI file."""
    path = Path(path)
    if path.is_file() and path.name.endswith((".nii", ".nii.gz")):
        if side is None:
            m = re.search(r"_([12])\.nii", path.name)
            if not m:
                raise ValueError("give the knee side (--side R or L) for a NIfTI input")
            side = imaging.side_code(m.group(1))
        return path, imaging.side_code(side), {"source": str(path)}, None
    if not path.is_dir():
        raise FileNotFoundError(path)
    if imaging.dicom_files(path) and imaging.read_header(path) is not None:
        series, ds = path, imaging.read_header(path)
    else:
        found = imaging.find_series(path, prefer)
        if not found:
            found = imaging.find_series(path, ("SAG",))
        if not found:
            raise FileNotFoundError(f"no {'/'.join(prefer)} or sagittal series under {path}")
        series, ds = found[0]
    s = side or imaging.side_from_header(ds)
    if s is None:
        raise ValueError("could not tell the knee side from the DICOM header; give --side R or L")
    tmp = Path(tempfile.mkdtemp(prefix="kneemoaks_")) / "volume.nii.gz"
    nifti = imaging.dicom_to_nifti(series, tmp)
    return nifti, imaging.side_code(s), _study_info(ds, series), series


@torch.no_grad()
def predict(checkpoint: Path, input_path: Path, side: str | None = None, device: str | None = None) -> Prediction:
    dev = pick_device(device)
    model, cfg, targets, extra = load_checkpoint(checkpoint, dev)
    nifti, s, info, _ = resolve_input(Path(input_path), side)
    vol, _, geo = imaging.standardize(nifti, s, cfg.spacing_mm, tuple(cfg.shape))
    info["knee_side"] = "Right" if s == "R" else "Left"
    x = torch.from_numpy(vol).unsqueeze(0).to(dev)
    out = model(x, return_maps=True)
    probs = out["logits"].float().softmax(-1)[0].cpu().numpy()
    att = out["attention"][0].float()
    att = att / att.flatten(1).amax(1).clamp_min(1e-12).view(-1, 1, 1, 1)
    sp = out["seg_probs"].float()
    D, H, W = vol.shape
    full = F.interpolate(sp, size=(D, H, W), mode="trilinear", align_corners=False)
    seg = full.argmax(1)[0].to(torch.uint8).cpu().numpy()
    return Prediction(
        study=info,
        geometry=geo,
        volume=vol,
        regions=seg,
        targets=model.targets,
        probs=probs,
        attention=att.cpu().numpy().astype(np.float16),
        stride=cfg.slice_stride,
        thresholds=extra.get("thresholds", {}),
        model_info={"backbone": cfg.backbone, "epoch": extra.get("epoch"), "val": extra.get("val"),
                    "checkpoint": str(checkpoint)},
    )


def reference_read(work: Path, study: str) -> Prediction:
    """The OAI readers' MOAKS grades and 3DReasonKnee's regions for one prepared scan, shaped like a
    prediction so the same report can show them. ``study`` is a study id or a row number of the manifest."""
    import json

    from . import regions as R
    from .data import load_prepared

    manifest, targets, y = load_prepared(Path(work))
    row = manifest.iloc[int(study)] if str(study).isdigit() else manifest[manifest.study_id == study].iloc[0]
    z = np.load(row["file"])
    vol, seg = z["image"], z["seg"]
    if seg.size == 0:
        raise ValueError(f"{row['study_id']} has no region mask")
    geo = imaging.Geometry.from_dict(json.loads(str(z["geometry"])))
    modeled = [t for t in targets if t.modeled]
    yv = y.loc[row["study_id"]] if row["study_id"] in y.index else None
    keep = [t for t in modeled if yv is not None and yv[t.name] >= 0]
    K = max(t.n_classes for t in keep)
    probs = np.zeros((len(keep), K), np.float32)
    stride, cell = 2, 4
    D, H, W = vol.shape
    coarse = seg[::stride, cell // 2 :: cell, cell // 2 :: cell]
    att = np.zeros((len(keep), *coarse.shape), np.float16)
    for i, t in enumerate(keep):
        probs[i, min(int(yv[t.name]), t.n_classes - 1)] = 1.0
        if t.roi in ((R.GLOBAL,), (R.KNEE,)):
            m = coarse != R.SEG_INDEX["background"]
        else:
            m = np.isin(coarse, [R.SEG_INDEX[n] for n in t.roi])
        att[i] = m.astype(np.float16)
    seg_show = np.where(seg == R.IGNORE, 0, seg).astype(np.uint8)
    side = "Right" if geo.side == "R" else "Left"
    return Prediction(
        study={"patient_id": str(row["patient_id"]), "study_date": str(row.get("study_folder", "")),
               "series_description": f"OAI {row.get('time', '')} DESS · reference read", "knee_side": side},
        geometry=geo, volume=vol, regions=seg_show, targets=keep, probs=probs, attention=att, stride=stride,
        thresholds={}, model_info={"backbone": "OAI readers", "epoch": None},
    )


def plugin_rows(pred: Prediction, reader: str = "AI") -> list[dict]:
    """Rows in the Weasis plugin's knee_moaks_long.csv layout, for the items that map faithfully."""
    from datetime import datetime

    by_item: dict[tuple[str, str], dict[str, int]] = {}
    names: dict[str, str] = {}
    for i, t in enumerate(pred.targets):
        pf = regions.plugin_field(t.region_key, t.field)
        if pf is None:
            continue
        key = (pf.item_id, pf.field)
        src = t.field.lower() if pf.field == "score" else "v"
        by_item.setdefault(key, {})[src] = int(pred.grades[i])
        names[pf.item_id] = t.label.split(" · ")[-1] if " · " in t.label else t.label
    head = {
        "saved_at": datetime.now().isoformat(timespec="seconds"),
        "status": "draft",
        "reader": reader,
        "patient_id": pred.study.get("patient_id", ""),
        "accession_number": pred.study.get("accession_number", ""),
        "study_date": pred.study.get("study_date", ""),
        "study_instance_uid": pred.study.get("study_instance_uid", ""),
        "series_instance_uid": pred.study.get("series_instance_uid", ""),
        "series_description": pred.study.get("series_description", ""),
        "knee_side": pred.study.get("knee_side", ""),
        "visit": pred.study.get("visit", "Baseline"),
    }
    rows = []
    for (item_id, fld), vals in sorted(by_item.items()):
        v = regions.plugin_value(regions.PluginField(item_id, fld), vals)
        if v is None:
            continue
        prefix = item_id.split(".")[0]
        loc = item_id.split(".", 1)[1] if "." in item_id else item_id
        rows.append({
            **head,
            "category": regions.PLUGIN_CATEGORY.get(prefix, prefix),
            "item_id": item_id,
            "location": loc,
            "item_name": names.get(item_id, item_id),
            "field": fld,
            "value": v,
            "meaning": "",
            "entered": "yes",
        })
    return rows


def write_outputs(pred: Prediction, out_dir: Path, eval_summary: dict | None = None, title_note: str = "") -> dict:
    """report.html, predictions.csv, knee_moaks_long.csv (plugin layout)."""
    import csv

    import pandas as pd

    from .report import write_report

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, t in enumerate(pred.targets):
        rows.append({
            "target": t.name,
            "label": t.label,
            "category": t.category,
            "structure": t.structure,
            "predicted_grade": int(pred.grades[i]),
            "p_abnormal": round(float(pred.p_abnormal[i]), 4),
            "flagged_abnormal": pred.flagged(i),
            **{f"p_grade_{k}": round(float(pred.probs[i, k]), 4) for k in range(t.n_classes)},
        })
    pd.DataFrame(rows).to_csv(out_dir / "predictions.csv", index=False)
    prow = plugin_rows(pred)
    if prow:
        with open(out_dir / "knee_moaks_long.csv", "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.DictWriter(fh, fieldnames=list(prow[0].keys()))
            w.writeheader()
            w.writerows(prow)
    report = write_report(pred, out_dir / "report.html", eval_summary=eval_summary, note=title_note)
    return {"report": report, "predictions": out_dir / "predictions.csv", "plugin_csv": out_dir / "knee_moaks_long.csv"}
