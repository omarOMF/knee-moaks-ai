"""The whole pipeline on synthetic knees: DICOM -> cache -> train -> evaluate -> predict -> report."""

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
    cfg.backbone, cfg.pretrained, cfg.width, cfg.embed = "resnet18", False, 32, 48
    cfg.epochs, cfg.batch_size, cfg.workers, cfg.amp, cfg.min_abnormal = 2, 2, 0, False, 2
    data = make_dataset(out / "syn", n=18, seed=3, log=lambda *_: None)
    manifest = prepare(Sources(data, out / "syn" / "OAI", None, None), cfg, out / "work", workers=1, log=lambda *_: None)
    ckpt = train(out / "work", cfg, out / "run", device="cpu", log=lambda *_: None)
    return out, data, cfg, manifest, ckpt


def test_prepare_aligns_masks_with_images(run):
    out, _, _, manifest, _ = run
    assert (manifest.status == "ok").all()
    for f in manifest.file:
        z = np.load(f)
        img, seg = z["image"], z["seg"]
        assert img.shape == seg.shape == (48, 96, 96)
        cart = img[seg == regions.SEG_INDEX["tibia_cartilage"]].mean()
        men = img[seg == regions.SEG_INDEX["medial_meniscus"]].mean()
        assert cart > men + 60, "cartilage should be bright and menisci dark where the mask says they are"
        # medial always at low slice index, whichever knee it is
        med = np.argwhere(seg == regions.SEG_INDEX["medial_central_femur"])[:, 0].mean()
        lat = np.argwhere(seg == regions.SEG_INDEX["lateral_central_femur"])[:, 0].mean()
        assert med < lat


def test_evaluate_writes_tables(run):
    out, _, _, _, ckpt = run
    res = evaluate(out / "work", ckpt, out / "run" / "eval_test", device="cpu", n_boot=20, log=lambda *_: None)
    assert res["scans"] >= 2
    per = pd.read_csv(out / "run" / "eval_test" / "metrics_per_target.csv")
    assert len(per) > 10 and {"auc", "balanced_accuracy", "exact_accuracy", "kappa_qw"} <= set(per.columns)
    assert (out / "run" / "eval_test" / "roc_by_category.png").stat().st_size > 1000


def test_predict_from_dicom_writes_report_and_plugin_csv(run):
    out, data, _, _, ckpt = run
    row = pd.read_csv(data / "split_files" / "test_split.csv", dtype=str).iloc[0]
    study = out / "syn" / "OAI"  # a whole folder tree: predict must find the DESS series itself
    pred = predict(ckpt, study / "00mDESS" / "0.C.2" / row.patient_id, device="cpu")
    assert pred.study["knee_side"] == ("Right" if row.knee_side == "1" else "Left")
    assert pred.attention.shape[0] == len(pred.targets)
    files = write_outputs(pred, out / "report")
    html = files["report"].read_text()
    assert html.startswith("<!DOCTYPE html>") and '"targets":[' in html and "/*__DATA__*/null" not in html
    with open(files["plugin_csv"], encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    assert rows and list(rows[0].keys()) == PLUGIN_LONG_COLUMNS
    assert {r["reader"] for r in rows} == {"AI"}
    assert all(r["value"] != "" or r["item_id"].startswith("men.") for r in rows)
    preds = pd.read_csv(files["predictions"])
    assert set(preds.target) == {t.name for t in pred.targets}
    assert json.loads(html.split("const DATA = ", 1)[1].split(";\nconst GRADE", 1)[0])["dims"] == [48, 96, 96]
