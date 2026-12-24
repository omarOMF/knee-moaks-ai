"""The whole pipeline on synthetic knees: DICOM (three series per knee) -> registered cache -> train ->
evaluate -> predict -> moaks.json / moaks.csv / report."""

import csv
import json

import numpy as np
import pandas as pd
import pytest

from kneemoaks_ai import regions
from kneemoaks_ai.config import Config
from kneemoaks_ai.evaluate import evaluate
from kneemoaks_ai.predict import predict, write_outputs
from kneemoaks_ai.prepare import Sources, prepare
from kneemoaks_ai.synthetic import make_dataset
from kneemoaks_ai.train import train

PLUGIN_LONG_COLUMNS = [
    "saved_at", "status", "reader", "patient_id", "accession_number", "study_date", "study_instance_uid",
    "series_instance_uid", "series_description", "knee_side", "visit",
    "category", "item_id", "location", "item_name", "field", "value", "meaning", "entered",
]


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    out = tmp_path_factory.mktemp("e2e")
    cfg = Config.load(None)
    cfg.spacing_mm, cfg.shape = 1.4, [48, 96, 96]
    cfg.pixel_mm, cfg.image_size, cfg.thin_slice_mm = 1.4, 128, 2.0
    cfg.backbone, cfg.pretrained, cfg.width, cfg.embed = "resnet18", False, 32, 48
    cfg.epochs, cfg.batch_size, cfg.workers, cfg.amp, cfg.min_abnormal = 2, 2, 0, False, 2
    cfg.series = ["sag_fs", "cor", "sag_3d"]
    data = make_dataset(out / "syn", n=18, seed=3, log=lambda *_: None)
    manifest = prepare(Sources(data, out / "syn" / "OAI", None, None), cfg, out / "work", workers=1, log=lambda *_: None)
    ckpt = train(out / "work", cfg, out / "run", device="cpu", log=lambda *_: None)
    return out, data, cfg, manifest, ckpt


def test_prepare_aligns_masks_with_images(run):
    from kneemoaks_ai.data import load_cached

    out, _, cfg, manifest, _ = run
    assert (manifest.status == "ok").all()
    assert (manifest.scans == "sag_fs,cor,sag_3d").all()
    for f in manifest.file:
        scans, seg = load_cached(f, cfg.series)
        assert seg.shape == (48, 96, 96)
        imgs = [x.on_grid(seg.shape) for x in scans]
        # the mask was drawn on DESS; after registration it must fit the fat-sat scan (the grid) too.
        # Cartilage is brighter than marrow on both; medians, so lesions drawn into the marrow don't decide it.
        marrow_t = np.isin(seg, [regions.SEG_INDEX[f"tibia_medial_{p}"] for p in ("anterior", "central", "posterior")])
        for k in (0, 2):
            cart = np.median(imgs[k][seg == regions.SEG_INDEX["tibia_cartilage"]])
            assert cart > np.median(imgs[k][marrow_t]) + 40, "cartilage should lie where the mask says it does"
        # marrow is dark on the fat-sat scan and bright on the coronal one
        marrow = seg == regions.SEG_INDEX["medial_central_femur"]
        assert imgs[1][marrow].mean() > imgs[0][marrow].mean() + 60
        # medial always at low slice index, whichever knee it is
        med = np.argwhere(seg == regions.SEG_INDEX["medial_central_femur"])[:, 0].mean()
        lat = np.argwhere(seg == regions.SEG_INDEX["lateral_central_femur"])[:, 0].mean()
        assert med < lat
        # each meniscus has its three parts, in order from front to back
        for side in ("medial", "lateral"):
            w = [np.argwhere(seg == regions.SEG_INDEX[f"{side}_meniscus{x}"])[:, 2].mean() for x in ("_anterior", "", "_posterior")]
            assert w[0] < w[1] < w[2]


def test_scans_keep_their_own_slices_and_edges(run):
    """The cache holds every slice and pixel of the NIfTI files; the coronal is stored from the front."""
    import nibabel as nib
    from kneemoaks_ai.data import load_cached
    from kneemoaks_ai.imaging import Geometry, native_slices

    out, _, cfg, manifest, _ = run
    for row in manifest.head(4).to_dict("records"):
        scans, _ = load_cached(row["file"], cfg.series)
        geo = Geometry.from_dict(json.loads(str(np.load(row["file"])["geometry"])))
        d = out / "work" / "nifti" / row["patient_id"] / row["time"]
        stem = f"{row['study_folder']}_{row['series_folder']}_{row['knee_side']}"
        for x, name, ax in zip(scans, (f"{stem}_sag_fs", f"{stem}_cor", stem), (0, 1, 0)):
            img = nib.as_closest_canonical(nib.load(d / f"{name}.nii.gz"))
            z = img.header.get_zooms()
            assert x.data.shape[0] == img.shape[ax]
            fov = [z[2] * img.shape[2], (z[1] if ax == 0 else z[0]) * img.shape[1 if ax == 0 else 0]]
            assert np.allclose(np.array(x.data.shape[1:]) * cfg.pixel_mm, fov, atol=cfg.pixel_mm * 1.1)
            # a scan voxel and its image voxel are the same point in the scanner
            vol, aff, _ = native_slices(img, "cor" if ax == 1 else "sag_fs", geo.side, z[2], 1024)
            p = np.array([vol.shape[0] // 2, vol.shape[1] // 3, vol.shape[2] // 3, 1])
            ijk = np.linalg.inv(img.affine) @ aff @ p
            assert np.allclose(ijk, ijk.round(), atol=1e-4)
            i, j, k = ijk.round().astype(int)[:3]
            assert vol[tuple(p[:3])] == np.asanyarray(img.dataobj)[i, j, k]


def test_evaluate_writes_tables(run):
    out, _, _, _, ckpt = run
    res = evaluate(out / "work", ckpt, out / "run" / "eval_test", device="cpu", n_boot=20, log=lambda *_: None)
    assert res["scans"] >= 2
    per = pd.read_csv(out / "run" / "eval_test" / "metrics_per_target.csv")
    assert len(per) > 10 and {"auc", "balanced_accuracy", "exact_accuracy", "kappa_qw"} <= set(per.columns)
    assert (out / "run" / "eval_test" / "roc_by_category.png").stat().st_size > 1000


def test_evaluate_compares_with_readers(run):
    out, _, _, _, ckpt = run
    res = evaluate(out / "work", ckpt, out / "run" / "eval_val", split="val", device="cpu", n_boot=10, log=lambda *_: None)
    feats = {(r["feature"], r["where"]) for r in res["readers"]}
    assert ("BML size", "femoral") in feats and ("Effusion-synovitis", "") in feats
    assert "Reader vs reader" in (out / "run" / "eval_val" / "summary.md").read_text()


def test_predict_from_dicom_writes_viewer_independent_outputs(run):
    out, data, _, _, ckpt = run
    row = pd.read_csv(data / "split_files" / "test_split.csv", dtype=str).iloc[0]
    study = out / "syn" / "OAI"  # a whole folder tree: predict must find the three series itself
    pred = predict(ckpt, study / "00mDESS" / "0.C.2" / row.patient_id, device="cpu")
    assert pred.study["knee_side"] == ("Right" if row.knee_side == "1" else "Left")
    assert set(pred.volumes) == {"sag_fs", "cor", "sag_3d"}
    assert pred.heat.shape[0] == len(pred.targets) and float(pred.heat.max()) <= 1.0
    files = write_outputs(pred, out / "report")
    doc = json.loads(files["json"].read_text())
    assert doc["format"] == "kneemoaks-ai/moaks-v1" and len(doc["items"]) == len(pred.targets)
    it = doc["items"][0]
    assert {"grade", "probabilities", "peak_mm", "relied_on", "subregion"} <= set(it)
    assert abs(sum(it["relied_on"].values()) - 1) < 0.01 and set(it["relied_on"]) <= {"sag_fs", "cor", "sag_3d"}
    flat = pd.read_csv(files["csv"])
    assert set(flat.target) == {t.name for t in pred.targets} and "peak_lps_x" in flat
    html = files["report"].read_text()
    assert html.startswith("<!DOCTYPE html>") and '"targets":[' in html and "/*__DATA__*/null" not in html
    data_js = json.loads(html.split("const DATA = ", 1)[1].split(";\nconst GRADE", 1)[0])
    assert data_js["dims"] == [48, 96, 96] and [s["role"] for s in data_js["scans"]] == ["sag_fs", "cor", "sag_3d"]
    assert data_js["moaks"]["format"] == "kneemoaks-ai/moaks-v1"
    # the Weasis plugin's CSV is one export among others
    with open(files["weasis"], encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    assert rows and list(rows[0].keys()) == PLUGIN_LONG_COLUMNS
    assert {r["reader"] for r in rows} == {"AI"}
    assert all(r["value"] != "" or r["item_id"].startswith("men.") for r in rows)


def test_predict_without_dess(run, tmp_path):
    """Clinical studies usually have no DESS: the model reads what is there."""
    import shutil

    out, data, _, _, ckpt = run
    row = pd.read_csv(data / "split_files" / "test_split.csv", dtype=str).iloc[0]
    src = out / "syn" / "OAI" / "00mDESS" / "0.C.2" / row.patient_id / row.study_folder
    for d in src.iterdir():
        if d.name != row.series_folder:  # everything but the DESS series
            shutil.copytree(d, tmp_path / d.name)
    pred = predict(ckpt, tmp_path, device="cpu")
    assert set(pred.volumes) == {"sag_fs", "cor"}
    assert np.isfinite(pred.probs).all()


def test_prepare_limit_keeps_split(run):
    # the cluster trial runs prepare with a limit, then train, which needs the split column
    out, data, cfg, _, _ = run
    m = prepare(Sources(data, out / "syn" / "OAI", None, None), cfg, out / "work_limit", workers=1, limit=1,
                log=lambda *_: None)
    assert m.groupby("split").size().max() == 1 and set(m.split) == {"train", "val", "test"}


def test_prepare_finds_scans_in_any_folder_layout(run):
    # NDA's per-series archives may unpack without OAI's <patient>/<date>/<series> folders
    import shutil

    out, data, cfg, _, _ = run
    flat = out / "flat_oai"
    for i, d in enumerate(sorted(p for p in (out / "syn" / "OAI").rglob("*") if p.is_dir() and any(f.is_file() for f in p.iterdir()))):
        shutil.copytree(d, flat / f"archive_{i:04d}" / "DICOM")
    m = prepare(Sources(data, flat, None, None), cfg, out / "work_flat", workers=1, limit=1, log=lambda *_: None)
    assert (m.status == "ok").all() and (m.scans == "sag_fs,cor,sag_3d").all()


def test_subset_download_then_prepare(run):
    # a small first run: list a few knees, "download" only those, and prepare just them
    import csv, shutil
    import pandas as pd
    from kneemoaks_ai import series
    from kneemoaks_ai.prepare import split_files

    out, data, cfg, _, _ = run
    files = split_files(data)
    src, rows = {}, [["src_subject_id", "visit", "image_description", "image_file"]]
    idx = series.index_oai_headers(out / "syn" / "OAI")
    for f in files.values():
        for r in pd.read_csv(f, dtype=str).to_dict("records"):
            (pid, visit, side), = series.reasonknee_knees([_one(out, r)])
            for role, p in series.oai_roles_for(idx, r["patient_id"], r["study_folder"], side).items():
                url = f"s3://x/{len(src)}.tar.gz"
                fam = {v: k for k, v in series.OAI_FAMILY.items()}[role]
                src[url] = p
                rows.append([pid, visit, f"{fam}_{'RIGHT' if side == 'R' else 'LEFT'}", url])
    man = out / "image03.txt"
    with open(man, "w", newline="") as fh:
        csv.writer(fh, delimiter="\t").writerows(rows)
    roles = ["sag_fs", "cor", "sag_3d"]
    def pick(n):
        sub = {k: (series.reasonknee_knees([f]), n) for k, f in files.items()}
        series.download_list(man, out / "sub", roles, subset=sub)
        return (out / "sub.txt").read_text().split()
    small, big = pick(1), pick(2)
    assert len(small) == 9 and set(small) < set(big)
    for i, u in enumerate(small):
        shutil.copytree(src[u], out / "part_oai" / f"a{i}")
    for limit in (None, 1):
        m = prepare(Sources(data, out / "part_oai", None, None), cfg, out / f"work_part{limit}", workers=1, limit=limit,
                    log=lambda *_: None)
        ok = m[m.status == "ok"]
        assert len(ok) == 3 and set(ok.split) == {"train", "val", "test"}
        assert (ok.scans == "sag_fs,cor,sag_3d").all()


def _one(out, row):
    import pandas as pd
    p = out / "one_row.csv"
    pd.DataFrame([row]).to_csv(p, index=False)
    return p


def test_examples_are_sorted_by_agreement(run):
    from kneemoaks_ai.examples import compare, pick, write_examples
    from kneemoaks_ai.predict import predict_prepared, reference_read

    out, _, _, manifest, ckpt = run
    f = write_examples(ckpt, out / "work", out / "examples", n=None, device="cpu", log=lambda *_: None)
    page = f.read_text()
    sids = pick(out / "work", None)
    assert set(sids) == set(manifest[manifest.split == "test"].study_id)
    assert not any(s.split("/")[0] in page for s in sids)
    want = []
    for s in sids:
        p, r = predict_prepared(ckpt, out / "work", s, "cpu"), reference_read(out / "work", s)
        assert (p.volume == r.volume).all()
        c = compare(p, r)
        assert 0 <= c["found"] <= c["abnormal"] <= c["items"] and c["same"] <= c["items"]
        want.append(c["agree"])
    names = sorted(x.name for x in (out / "examples").glob("knee*_model.html"))
    assert [n.split("_")[1] for n in names] == [f"{100 * a:.0f}pct" for a in sorted(want, reverse=True)]
    assert all(f"href='{n}'" in page for n in names) and not list((out / "examples").glob("tmp*"))


def test_prepare_again_the_same_knees(run):
    out, data, cfg, _, _ = run
    first = prepare(Sources(data, out / "syn" / "OAI", None, None), cfg, out / "work_a", workers=1, limit=1, log=lambda *_: None)
    again = prepare(Sources(data, None, None, None), cfg, out / "work_b", workers=1, log=lambda *_: None, from_work=out / "work_a")
    assert set(again.study_id) == set(first.study_id[first.status == "ok"]) and (again.status == "ok").all()
    a, b = (np.load(m.set_index("study_id").file[again.study_id[0]]) for m in (first, again))
    assert all((a[k] == b[k]).all() for k in ("scan_cor", "scan_sag_3d", "seg"))
    assert np.allclose(a["map_cor"], b["map_cor"], atol=1e-3)  # the alignment search rounds differently from run to run


def test_showcase_knees_are_chosen_by_how_the_model_did(run, tmp_path):
    import shutil

    from kneemoaks_ai.evaluate import evaluate
    from kneemoaks_ai.examples import showcase_knees, write_showcase

    out, _, _, manifest, ckpt = run
    here = tmp_path / "best.pt"
    shutil.copy(ckpt, here)
    with pytest.raises(FileNotFoundError):
        showcase_knees(here, out / "work", 1)
    evaluate(out / "work", here, tmp_path / "eval_test", device="cpu", n_boot=2, log=lambda *_: None)
    got = showcase_knees(here, out / "work", 1)
    ids = [s for v in got.values() for s in v]
    assert ids and len({s.split("/")[0] for s in ids}) == len(ids)
    assert set(ids) <= set(manifest[manifest.split == "test"].study_id)
    page = write_showcase(here, out / "work", tmp_path / "show", 1, "cpu", log=lambda *_: None).read_text()
    assert not any(s.split("/")[0] in page for s in ids)
    links = [p.name for p in (tmp_path / "show").glob("*_model.html")]
    assert len(links) == len(ids) and all(f"href='{n}'" in page for n in links)
