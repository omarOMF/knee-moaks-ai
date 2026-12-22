"""Score one knee MRI with a trained model, and write the result in formats any viewer can use.

Outputs (see :func:`write_outputs`): ``moaks.json`` (every MOAKS item with its grade, probabilities and
the scanner position where the model looked), ``moaks.csv`` (the same, one row per item), ``report.html``
(a self-contained interactive report) and, under ``exports/``, adapters for particular viewers (now the
Weasis plugin's CSV). Nothing in the model depends on a viewer.
"""

from __future__ import annotations

import re
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import imaging, regions, series
from .labels import Target
from .model import load_checkpoint
from .train import pick_device


@dataclass
class Prediction:
    study: dict
    geometry: imaging.Geometry
    volume: np.ndarray  # (D, H, W) uint8, standardized: the reference scan
    regions: np.ndarray  # (D, H, W) uint8 seg class per voxel
    targets: list[Target]
    probs: np.ndarray  # (T, K)
    heat: np.ndarray  # (T, D', h, w) float16: per target, the evidence map (what each location added to the grade), max 1
    stride: int
    thresholds: dict[str, float] = field(default_factory=dict)
    model_info: dict = field(default_factory=dict)
    volumes: dict[str, np.ndarray] = field(default_factory=dict)  # role -> (D, H, W) uint8, every scan read
    series_weights: np.ndarray | None = None  # (S, D', h8, w8): how much each scan counted, per location
    roles: list[str] = field(default_factory=list)
    scans: dict[str, dict] = field(default_factory=dict)  # role -> description, registration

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

    def relied_on(self, i: int) -> dict[str, float]:
        """How much each scan counted where target i's heat map peaks (shares summing to 1)."""
        if self.series_weights is None or not self.roles:
            return {}
        a = self.heat[i].astype(np.float32)
        dp, hc, wc = np.unravel_index(int(np.argmax(a)), a.shape)
        sw = self.series_weights
        h8 = min(sw.shape[2] - 1, hc * sw.shape[2] // a.shape[1])
        w8 = min(sw.shape[3] - 1, wc * sw.shape[3] // a.shape[2])
        v = sw[:, min(dp, sw.shape[1] - 1), h8, w8].astype(np.float64)
        v = v / max(v.sum(), 1e-9)
        return {r: round(float(x), 3) for r, x in zip(self.roles, v) if x > 0}

    def peak_mm(self, i: int) -> dict:
        """Target i's heat-map peak in scanner coordinates (RAS and DICOM's LPS, millimetres)."""
        d, h, w = self.peak(i)
        ras = self.geometry.affine @ np.array([d, h, w, 1.0])
        return {"ras": [round(float(v), 1) for v in ras[:3]], "lps": [round(float(-ras[0]), 1), round(float(-ras[1]), 1), round(float(ras[2]), 1)]}

    def peak(self, i: int) -> tuple[int, int, int]:
        """Voxel (d, h, w) where target i's heat map is highest."""
        a = self.heat[i]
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


def resolve_inputs(path: Path, side: str | None, roles: list[str], log=None) -> tuple[dict[str, Path], str, dict, dict]:
    """(role -> NIfTI file, side, study info, role -> series description) for a DICOM folder or a NIfTI file.

    In a DICOM folder every series is looked at; OAI series are recognised by name, clinical ones by plane
    and description (see series.py). A NIfTI file is read as the first role of the model.
    """
    path = Path(path)
    if path.is_file() and path.name.endswith((".nii", ".nii.gz")):
        if side is None:
            m = re.search(r"_([12])\.nii", path.name)
            if not m:
                raise ValueError("give the knee side (--side R or L) for a NIfTI input")
            side = imaging.side_code(m.group(1))
        return {roles[0]: path}, imaging.side_code(side), {"source": str(path)}, {roles[0]: path.name}
    if not path.is_dir():
        raise FileNotFoundError(path)
    found = imaging.scan_dicom(path)
    if not found:
        raise FileNotFoundError(f"no DICOM image series under {path}")
    s = imaging.side_code(side) if side else None
    if s is None:
        sides = {x["side"] for x in found if x["side"]}
        s = sides.pop() if len(sides) == 1 else None
    picked = series.assign(found, roles, s)
    if not picked:
        best = imaging.best_series(found)
        picked = {roles[0]: best}
        if log:
            log(f"No scan matched {roles} by name; reading '{best['description']}' as {roles[0]}")
    ref = picked[next(r for r in roles if r in picked)]
    s = s or imaging.side_from_header(ref["header"])
    if s is None:
        raise ValueError("could not tell the knee side from the DICOM headers; give --side R or L")
    tmp = Path(tempfile.mkdtemp(prefix="kneemoaks_"))
    files = {r: imaging.series_to_nifti(x, tmp / f"{r}.nii.gz") for r, x in picked.items()}
    info = _study_info(ref["header"], ref["path"])
    info["series_description"] = " + ".join(picked[r]["description"] for r in roles if r in picked)
    return files, imaging.side_code(s), info, {r: x["description"] for r, x in picked.items()}


def resolve_input(path: Path, side: str | None, prefer=("DESS",)) -> tuple[Path, str, dict, Path | None]:
    """One scan only (kept for the atlas and older callers): (NIfTI file, side, study info, DICOM series folder)."""
    files, s, info, _ = resolve_inputs(path, side, ["sag_3d", "sag_fs", "cor"])
    f = next(iter(files.values()))
    return f, s, info, None


@torch.no_grad()
def predict(checkpoint: Path, input_path: Path, side: str | None = None, device: str | None = None, log=None) -> Prediction:
    dev = pick_device(device)
    model, cfg, targets, extra = load_checkpoint(checkpoint, dev)
    files, s, info, descs = resolve_inputs(Path(input_path), side, list(cfg.series), log=log)
    found, _, geo, reg = imaging.build_scans(files, list(cfg.series), s, cfg.spacing_mm, tuple(cfg.shape), cfg.pixel_mm,
                                             cfg.image_size, register=cfg.register, log=log)
    scans = [found.get(k) for k in cfg.series]
    info["knee_side"] = "Right" if s == "R" else "Left"
    return _score(checkpoint, model, cfg, extra, dev, scans, geo, reg, info, descs)


def predict_prepared(checkpoint: Path, work: Path, study: str, device: str | None = None) -> Prediction:
    """The model's read of a knee that ``prepare`` has already lined up and cached."""
    import json

    from .data import load_cached, load_prepared

    dev = pick_device(device)
    model, cfg, _, extra = load_checkpoint(checkpoint, dev)
    manifest, _, _ = load_prepared(Path(work))
    row = manifest[manifest.study_id == study].iloc[0]
    scans, _ = load_cached(row["file"], cfg.series)
    z = np.load(row["file"])
    geo = imaging.Geometry.from_dict(json.loads(str(z["geometry"])))
    info = {"patient_id": str(row["patient_id"]), "study_date": str(row.get("study_folder", "")),
            "series_description": f"OAI {row.get('time', '')} · model read",
            "knee_side": "Right" if geo.side == "R" else "Left"}
    return _score(checkpoint, model, cfg, extra, dev, scans, geo, {}, info, {})


def heat_for_display(ev, targets, probs, thresholds) -> torch.Tensor:
    """Evidence (T, D', h, w) as a heat map from 0 to 1: single cells are blended with their neighbours, and a
    finding the model does not call abnormal stays faint, so that red always means a finding it reports."""
    k = torch.tensor([1.0, 2.0, 1.0], device=ev.device) / 4
    k = (k[:, None, None] * k[None, :, None] * k[None, None, :])[None, None]
    for _ in range(2):
        ev = F.conv3d(ev.unsqueeze(1), k, padding=1).squeeze(1)
    heat = ev / ev.flatten(1).amax(1).clamp_min(1e-12).view(-1, 1, 1, 1)
    p = torch.as_tensor(1.0 - probs[:, 0], device=ev.device, dtype=heat.dtype)
    t = torch.tensor([thresholds.get(x.name, 0.5) for x in targets], device=ev.device, dtype=heat.dtype)
    return heat * (p / t.clamp_min(1e-6)).clamp(0.01, 1.0).view(-1, 1, 1, 1)


@torch.no_grad()
def _score(checkpoint, model, cfg, extra, dev, scans, geo, reg, info, descs) -> Prediction:
    from .data import pack, to_device

    present = [x is not None for x in scans]
    images = [x.on_grid(geo.shape) if x is not None else None for x in scans]  # for the viewer only
    out = model(to_device(pack([scans], cfg), dev), return_maps=True)
    probs = out["logits"].float().softmax(-1)[0].cpu().numpy()
    ev = out["evidence"][0].float().clamp_min(0)
    heat = heat_for_display(ev, model.targets, probs, extra.get("thresholds", {}))
    sp = out["seg_probs"].float()
    D, H, W = geo.shape
    full = F.interpolate(sp, size=(D, H, W), mode="trilinear", align_corners=False)
    seg = full.argmax(1)[0].to(torch.uint8).cpu().numpy()
    roles = list(cfg.series)
    ref = next(i for i, p in enumerate(present) if p)
    return Prediction(
        study=info,
        geometry=geo,
        volume=images[ref],
        regions=seg,
        targets=model.targets,
        probs=probs,
        heat=heat.cpu().numpy().astype(np.float16),
        stride=cfg.slice_stride,
        thresholds=extra.get("thresholds", {}),
        model_info={"backbone": cfg.backbone, "epoch": extra.get("epoch"), "val": extra.get("val"),
                    "checkpoint": str(checkpoint), "scans_read": [r for r, p in zip(roles, present) if p]},
        volumes={r: images[i] for i, r in enumerate(roles) if present[i]},
        series_weights=out["series_weights"][0].cpu().numpy().astype(np.float16),
        roles=roles,
        scans={r: {"description": descs.get(r, ""), "registration": reg.get(r)} for r in roles if r in descs},
    )


def reference_read(work: Path, study: str) -> Prediction:
    """The OAI readers' MOAKS grades and 3DReasonKnee's regions for one prepared scan, shaped like a
    prediction so the same report can show them. ``study`` is a study id or a row number of the manifest."""
    import json

    from . import regions as R
    from .data import load_prepared

    manifest, targets, y = load_prepared(Path(work))
    row = manifest.iloc[int(study)] if str(study).isdigit() else manifest[manifest.study_id == study].iloc[0]
    from .config import Config
    from .data import load_cached

    z = np.load(row["file"])
    roles = [str(r) for r in z["roles"]] if "roles" in z else ["sag_3d"]
    scans, seg = load_cached(row["file"], roles)
    cfg = Config.load(Path(work) / "config.yaml")
    if seg is None:
        raise ValueError(f"{row['study_id']} has no region mask")
    volumes = {r: x.on_grid(seg.shape) for r, x in zip(roles, scans) if x is not None}
    vol = next(iter(volumes.values()))
    geo = imaging.Geometry.from_dict(json.loads(str(z["geometry"])))
    modeled = [t for t in targets if t.modeled]
    yv = y.loc[row["study_id"]] if row["study_id"] in y.index else None
    keep = [t for t in modeled if yv is not None and yv[t.name] >= 0]
    K = max(t.n_classes for t in keep)
    probs = np.zeros((len(keep), K), np.float32)
    stride, cell = cfg.slice_stride, cfg.cell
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
               "series_description": f"OAI {row.get('time', '')} · reference read", "knee_side": side},
        geometry=geo, volume=vol, regions=seg_show, targets=keep, probs=probs, heat=att, stride=stride,
        thresholds={}, model_info={"backbone": "OAI readers", "epoch": None}, volumes=volumes, roles=roles,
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


def moaks_items(pred: Prediction) -> list[dict]:
    """Every MOAKS item of a prediction, viewer-independent: what it is, the grade, and where the model looked."""
    items = []
    for i, t in enumerate(pred.targets):
        pf = regions.plugin_field(t.region_key, t.field)
        items.append({
            "target": t.name,
            "label": t.label,
            "category": t.category,
            "structure": t.structure,
            "subregion": regions.subregion_code(t.region_key) or "",
            "moaks_region": t.region_key,
            "moaks_field": t.field,
            "moaks_item": pf.item_id if pf else "",
            "grade": int(pred.grades[i]),
            "n_grades": t.n_classes,
            "p_abnormal": round(float(pred.p_abnormal[i]), 4),
            "probabilities": [round(float(x), 4) for x in pred.probs[i, : t.n_classes]],
            "flagged": pred.flagged(i),
            "threshold": round(float(pred.thresholds.get(t.name, 0.5)), 4),
            "peak_voxel": [int(v) for v in pred.peak(i)],
            "peak_mm": pred.peak_mm(i),
            "relied_on": pred.relied_on(i),
        })
    return items


def write_outputs(pred: Prediction, out_dir: Path, eval_summary: dict | None = None, title_note: str = "") -> dict:
    """moaks.json, moaks.csv and report.html; viewer adapters under exports/."""
    import csv
    import json
    from datetime import datetime

    import pandas as pd

    from .report import write_report

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    items = moaks_items(pred)
    doc = {
        "format": "kneemoaks-ai/moaks-v1",
        "created": datetime.now().isoformat(timespec="seconds"),
        "study": pred.study,
        "model": {k: v for k, v in pred.model_info.items() if k != "val"},
        "scans": pred.scans,
        "coordinates": "peak_* is where the heat map (evidence for the grade) is highest; peak_mm.lps is DICOM patient coordinates (mm); peak_voxel is (sagittal slice, row, column) "
                       "of the standardized grid, left knees mirrored",
        "items": items,
    }
    (out_dir / "moaks.json").write_text(json.dumps(doc, indent=1, default=str))
    flat = []
    for it in items:
        row = {k: v for k, v in it.items() if k not in ("probabilities", "peak_voxel", "peak_mm", "relied_on")}
        row.update({f"p_grade_{k}": p for k, p in enumerate(it["probabilities"])})
        row.update({"peak_lps_x": it["peak_mm"]["lps"][0], "peak_lps_y": it["peak_mm"]["lps"][1], "peak_lps_z": it["peak_mm"]["lps"][2]})
        row["relied_on"] = " ".join(f"{r}:{v:.2f}" for r, v in it["relied_on"].items())
        flat.append(row)
    pd.DataFrame(flat).to_csv(out_dir / "moaks.csv", index=False)
    files = {"json": out_dir / "moaks.json", "csv": out_dir / "moaks.csv"}
    prow = plugin_rows(pred)
    if prow:
        (out_dir / "exports").mkdir(exist_ok=True)
        f = out_dir / "exports" / "weasis_knee_moaks_long.csv"
        with open(f, "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.DictWriter(fh, fieldnames=list(prow[0].keys()))
            w.writeheader()
            w.writerows(prow)
        files["weasis"] = f
    files["report"] = write_report(pred, out_dir / "report.html", eval_summary=eval_summary, note=title_note, moaks_doc=doc)
    return files
