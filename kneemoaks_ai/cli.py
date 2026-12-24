"""kneemoaks-ai: automated MOAKS scoring of knee MRI.

  kneemoaks-ai oai-list  --image03 image03.txt --out LIST    which OAI series to download (one archive per series)
  kneemoaks-ai oai-unpack --archives DIR --out OAI          unpack the downloaded archives
  kneemoaks-ai inspect   --reasonknee DATA                  check the label files, list the MOAKS targets
  kneemoaks-ai prepare   --reasonknee DATA --oai OAI --out WORK   convert and cache the scans
  kneemoaks-ai train     --work WORK --out RUN              train the model
  kneemoaks-ai evaluate  --work WORK --checkpoint RUN/best.pt     held-out agreement with the readers
  kneemoaks-ai predict   --checkpoint RUN/best.pt --input SCAN --out DIR   score one knee, write the report
  kneemoaks-ai show      --work WORK --study ID --out DIR    a scan with its reference MOAKS read (no model)
  kneemoaks-ai regions   --input DICOM --out DIR            MOAKS subregions fitted onto any knee (no model)
  kneemoaks-ai series    --input DICOM                      list the series in a DICOM folder or zip
  kneemoaks-ai demo      [--out DIR]                        the whole pipeline on synthetic knees
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import webbrowser
from pathlib import Path

from .config import Config


def _log(msg: str):
    print(msg, flush=True)


def cmd_inspect(a):
    from . import labels
    from .prepare import label_files

    files = label_files(Path(a.reasonknee))
    _log("Question files: " + ", ".join(f"{k}={v.name}" for k, v in files.items()))
    df, stats = labels.read_targets(files, max_records=a.max_records)
    vocab = labels.build_vocabulary(df, min_abnormal=a.min_abnormal)
    _log(labels.summarize(stats, vocab, df))


def cmd_prepare(a):
    from .prepare import Sources, prepare

    cfg = Config.load(a.config)
    src = Sources(Path(a.reasonknee), Path(a.oai) if a.oai else None, Path(a.nifti) if a.nifti else None,
                  Path(a.masks) if a.masks else None)
    if not (src.oai_images or src.nifti or a.from_work):
        sys.exit("give --oai (DICOM image packages) or --nifti (converted images)")
    splits = tuple(s.strip() for s in a.splits.split(","))
    prepare(src, cfg, Path(a.out), workers=a.workers, limit=a.limit, splits=splits, log=_log,
            from_work=Path(a.from_work) if a.from_work else None)


def cmd_train(a):
    from .train import train

    cfg = Config.load(a.config or (Path(a.work) / "config.yaml"))
    if a.epochs:
        cfg.epochs = a.epochs
    if a.workers is not None:
        cfg.workers = a.workers
    if a.soft_tissue:
        cfg.category_weights = {"Meniscus": 4, "Meniscal extrusion": 4, "Ligaments and tendon": 2, "Synovitis": 2,
                                "Periarticular": 2}
    train(Path(a.work), cfg, Path(a.out), device=a.device, log=_log)


def cmd_evaluate(a):
    from .evaluate import evaluate

    out = Path(a.out or Path(a.checkpoint).parent / f"eval_{a.split}")
    evaluate(Path(a.work), Path(a.checkpoint), out, split=a.split, device=a.device, n_boot=a.bootstrap, log=_log)
    _log(f"Wrote {out}/summary.md, metrics_per_target.csv, agreement_vs_readers.csv and roc_by_category.png")


def cmd_predict(a):
    from .predict import predict, write_outputs

    t0 = time.time()
    pred = predict(Path(a.checkpoint), Path(a.input), side=a.side, device=a.device, log=_log)
    ev = _find_eval(Path(a.checkpoint))
    files = write_outputs(pred, Path(a.out), eval_summary=ev, title_note=a.note or "")
    _log(f"Scored in {time.time() - t0:.1f}s from {', '.join(pred.model_info.get('scans_read', []))}.")
    _log(f"  {files['json']}  {files['csv']}  {files['report']}")
    flagged = [(pred.targets[i].label, int(pred.grades[i]), float(pred.p_abnormal[i]))
               for i in range(len(pred.targets)) if pred.flagged(i)]
    for label, g, p in sorted(flagged, key=lambda x: -x[2])[:12]:
        _log(f"  {label:<52} grade {g}   P(abnormal) {p:.0%}")
    if a.open:
        webbrowser.open(Path(files["report"]).resolve().as_uri())


def _find_eval(ckpt: Path) -> dict | None:
    for name in ("eval_test", "eval_val"):
        f = ckpt.parent / name / "metrics_summary.json"
        if f.exists():
            return json.loads(f.read_text())
    return None


def cmd_show(a):
    from .predict import reference_read
    from .report import write_report

    pred = reference_read(Path(a.work), a.study)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    f = write_report(pred, out / "reference.html",
                     note="Reference read: the OAI readers' MOAKS grades and 3DReasonKnee's regions (no model). "
                          "Picking a finding shows the region it was read in.")
    _log(f"Report: {f}")
    if a.open:
        webbrowser.open(f.resolve().as_uri())


def cmd_examples(a):
    from .examples import write_examples, write_showcase

    if a.showcase:
        f = write_showcase(Path(a.checkpoint), Path(a.work), Path(a.out), n=a.n, device=a.device,
                           eval_summary=_find_eval(Path(a.checkpoint)), log=_log)
        _log(f"Open {f}")
        return
    f = write_examples(Path(a.checkpoint), Path(a.work), Path(a.out), n=None if a.all else a.n, device=a.device,
                       eval_summary=_find_eval(Path(a.checkpoint)), log=_log)
    _log(f"Open {f}")


def _unzip(path: Path) -> Path:
    """A folder for a zip (zips inside it are unpacked too)."""
    import tempfile
    import zipfile

    if not (path.is_file() and path.suffix.lower() == ".zip"):
        return path
    d = Path(tempfile.mkdtemp(prefix="kneemoaks_dicom_"))
    with zipfile.ZipFile(path) as z:
        z.extractall(d)
    for _ in range(2):
        inner = [p for p in d.rglob("*.zip") if "__MACOSX" not in p.parts]
        if not inner:
            break
        for p in inner:
            with zipfile.ZipFile(p) as z:
                z.extractall(p.with_suffix(""))
            p.unlink()
    return d


def cmd_series(a):
    from .imaging import best_series, list_series

    from .imaging import scan_dicom

    root = _unzip(Path(a.input))
    ss = scan_dicom(root, log=_log)
    best = best_series(ss)
    for s in ss:
        mark = "→" if s is best else " "
        _log(f"{mark} {s['description'] or '(no description)':<34} {s['plane']:<9} {s['slices']:>4} slices  "
             f"{s['thickness']:.1f} mm  side {s['side'] or '?'}")
    if not ss:
        _log("No DICOM image series found.")


def cmd_regions(a):
    from . import atlas, imaging
    from .predict import _study_info
    from .report import write_regions_report

    root = _unzip(Path(a.input))
    if root.is_file() and root.name.endswith((".nii", ".nii.gz")):
        nifti, info = root, {"source": str(root)}
        side = a.side
    else:
        ss = ss_all = imaging.scan_dicom(root, log=_log)
        if a.series:
            ss = [s for s in ss if a.series.lower() in s["description"].lower()]
        s = imaging.best_series(ss)
        if s is None:
            sys.exit(f"No DICOM series found in {a.input}")
        _log(f"Series: {s['description'] or 'no description'} ({s['plane']}, {s['slices']} slices, {s['thickness']:.1f} mm)")
        side = a.side or s["side"]
        if side is None:  # another series of the same study may say
            same = [x["side"] for x in ss_all if x["side"] and
                    getattr(x["header"], "StudyInstanceUID", None) == getattr(s["header"], "StudyInstanceUID", 1)]
            side = same[0] if same else None
            if side:
                _log(f"Knee side from another series of the study: {'right' if side == 'R' else 'left'}")
        info = _study_info(s["header"], s["path"])
        import tempfile

        nifti = imaging.series_to_nifti(s, Path(tempfile.mkdtemp(prefix="kneemoaks_")) / "volume.nii.gz")
    if side is None:
        _log("The DICOM header doesn't say which knee this is; telling from the anatomy…")
        side, margin = atlas.guess_side(nifti)
        _log(f"  looks like a {'right' if side == 'R' else 'left'} knee"
             + ("" if margin > 0.15 else " (not certain: if the regions look mirrored, rerun with --side R or --side L)"))
    side = imaging.side_code(side)
    vol, _, _ = imaging.standardize(nifti, side, atlas.SPACING, atlas.TARGET_SHAPE)
    _log("Fitting the atlas knee onto this knee (about 1–2 minutes)…")
    reg, _ = atlas.fit(vol, log=_log)
    info["knee_side"] = "Right" if side == "R" else "Left"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    f = write_regions_report(
        vol, reg, out / "regions.html", info, atlas.SPACING,
        note="MOAKS subregions fitted onto this knee from a labelled real knee (SPL Knee Atlas) by image registration. "
             "An approximation for display, not a measurement; no grades (those need the trained model).",
    )
    _log(f"Report: {f}")
    if a.open:
        webbrowser.open(f.resolve().as_uri())


def cmd_demo(a):
    from .evaluate import evaluate
    from .predict import predict, write_outputs
    from .prepare import Sources, prepare
    from .synthetic import make_dataset
    from .train import train

    out = Path(a.out)
    cfg = Config.load(Path(__file__).parent / "configs" / "demo.yaml")
    if a.epochs:
        cfg.epochs = a.epochs
    _log(f"1/5 Making {a.n} synthetic knees (OAI DICOM + 3DReasonKnee masks and labels)…")
    data = make_dataset(out / "synthetic", n=a.n, seed=a.seed, log=_log)
    _log("2/5 Preparing…")
    prepare(Sources(data, out / "synthetic" / "OAI", None, None), cfg, out / "work", workers=1, log=_log)
    _log("3/5 Training…")
    ckpt = train(out / "work", cfg, out / "run", device=a.device, log=_log)
    _log("4/5 Evaluating on held-out synthetic knees…")
    ev = evaluate(out / "work", ckpt, out / "run" / "eval_test", device=a.device, n_boot=100, log=_log)
    _log("5/5 Scoring one held-out knee from its DICOM folder…")
    import pandas as pd

    test = pd.read_csv(data / "split_files" / "test_split.csv", dtype=str).iloc[a.knee]
    study = out / "synthetic" / "OAI" / "00mDESS" / "0.C.2" / test.patient_id / test.study_folder
    pred = predict(ckpt, study, device=a.device, log=_log)
    files = write_outputs(pred, out / "report", eval_summary=ev,
                          title_note="Synthetic demo: a geometric phantom, not a real knee. It shows the pipeline working end to end; real results need training on OAI.")
    _log(f"Done. Report: {files['report']}")
    if a.open:
        webbrowser.open(Path(files["report"]).resolve().as_uri())


def cmd_oai_list(a):
    from .series import download_list, reasonknee_knees

    roles = [r.strip() for r in a.series.split(",")]
    visits = [v.strip() for v in a.visits.split(",")] if a.visits else None
    knees = subset = None
    if a.subset and not a.reasonknee:
        raise SystemExit("--subset needs --reasonknee")
    if a.reasonknee:
        from .prepare import split_files

        files = split_files(Path(a.reasonknee))
        knees = reasonknee_knees(list(files.values()))
        if a.subset:
            share = {"train": 0.7, "val": 0.15, "test": 0.15}
            subset = {k: (reasonknee_knees([f]), max(1, round(a.subset * share[k]))) for k, f in files.items() if k in share}
        _log(f"3DReasonKnee has {len(knees)} knees (participant, visit, side) with MOAKS grades")
    elif visits is None:
        visits = ["00M"]
    n = download_list(Path(a.image03), Path(a.out), roles, visits, knees=knees, subset=subset,
                      package_files=Path(a.package_files) if a.package_files else None)
    _log(f"{n} series selected: {Path(a.out).with_suffix('.txt')} (addresses for NDA's download tool) "
         f"and {Path(a.out).with_suffix('.csv')}")


def cmd_oai_unpack(a):
    from .series import unpack_archives

    n = unpack_archives(Path(a.archives), Path(a.out), log=_log)
    _log(f"Unpacked {n} archives into {a.out}")


def main(argv=None):
    p = argparse.ArgumentParser(prog="kneemoaks-ai", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("inspect", help="check 3DReasonKnee label files and list the MOAKS targets")
    s.add_argument("--reasonknee", required=True, help="3DReasonKnee 'data' folder")
    s.add_argument("--max-records", type=int, default=None)
    s.add_argument("--min-abnormal", type=int, default=10)
    s.set_defaults(fn=cmd_inspect)

    s = sub.add_parser("prepare", help="convert OAI scans and cache them with masks and grades")
    s.add_argument("--reasonknee", required=True, help="3DReasonKnee 'data' folder")
    s.add_argument("--oai", help="folder holding the OAI image packages (DICOM)")
    s.add_argument("--nifti", help="folder of already-converted NIfTI images (3DReasonKnee layout)")
    s.add_argument("--masks", help="folder of unzipped 3DReasonKnee masks (default: <reasonknee>/masks)")
    s.add_argument("--out", required=True, help="work folder for the cache")
    s.add_argument("--config", help="YAML settings (see configs/)")
    s.add_argument("--workers", type=int, default=4)
    s.add_argument("--limit", type=int, help="at most this many scans per split (for a quick trial)")
    s.add_argument("--splits", default="train,val,test")
    s.add_argument("--from-work", help="prepare again the same knees as this work folder, from the images it converted")
    s.set_defaults(fn=cmd_prepare)

    s = sub.add_parser("train", help="train the model")
    s.add_argument("--work", required=True)
    s.add_argument("--out", required=True, help="run folder for checkpoints and logs")
    s.add_argument("--config")
    s.add_argument("--epochs", type=int)
    s.add_argument("--workers", type=int)
    s.add_argument("--device", help="cuda, mps or cpu (default: best available)")
    s.add_argument("--soft-tissue", action="store_true",
                   help="count each meniscus grade 4 times and each other soft tissue grade twice")
    s.set_defaults(fn=cmd_train)

    s = sub.add_parser("evaluate", help="agreement with the OAI readers on held-out scans")
    s.add_argument("--work", required=True)
    s.add_argument("--checkpoint", required=True)
    s.add_argument("--split", default="test")
    s.add_argument("--out")
    s.add_argument("--bootstrap", type=int, default=500)
    s.add_argument("--device")
    s.set_defaults(fn=cmd_evaluate)

    s = sub.add_parser("predict", help="score one knee and write the report")
    s.add_argument("--checkpoint", required=True)
    s.add_argument("--input", required=True, help="DICOM study or series folder, or a NIfTI file")
    s.add_argument("--side", help="R or L, if the DICOM header doesn't say")
    s.add_argument("--out", required=True)
    s.add_argument("--note", help="banner text for the report")
    s.add_argument("--device")
    s.add_argument("--open", action="store_true", help="open the report in the browser")
    s.set_defaults(fn=cmd_predict)

    s = sub.add_parser("show", help="a prepared scan with its reference MOAKS read and regions, no model")
    s.add_argument("--work", required=True)
    s.add_argument("--study", default="0", help="study id (patient/visit/date_series_side) or row number")
    s.add_argument("--out", required=True)
    s.add_argument("--open", action="store_true")
    s.set_defaults(fn=cmd_show)

    s = sub.add_parser("examples", help="web pages of a few test knees: the model's read next to the OAI readers'")
    s.add_argument("--checkpoint", required=True)
    s.add_argument("--work", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--n", type=int, default=5)
    s.add_argument("--all", action="store_true", help="every test knee")
    s.add_argument("--showcase", action="store_true",
                   help="--n knees each: complex and read well, complex and read poorly, typical (needs evaluate first)")
    s.add_argument("--device")
    s.set_defaults(fn=cmd_examples)

    s = sub.add_parser("regions", help="MOAKS subregions fitted onto any knee from the atlas (no model)")
    s.add_argument("--input", required=True, help="DICOM folder, a .zip of one, or a NIfTI file")
    s.add_argument("--out", required=True)
    s.add_argument("--side", help="R or L, if the DICOM header doesn't say")
    s.add_argument("--series", help="pick the series whose description contains this text")
    s.add_argument("--open", action="store_true")
    s.set_defaults(fn=cmd_regions)

    s = sub.add_parser("series", help="list the series in a DICOM folder or zip")
    s.add_argument("--input", required=True)
    s.set_defaults(fn=cmd_series)

    s = sub.add_parser("oai-list", help="which OAI series to download, from NDA's image03 manifest")
    s.add_argument("--image03", required=True, help="image03.txt from the NDA package of the OAI collection")
    s.add_argument("--out", required=True, help="output name; writes NAME.txt and NAME.csv")
    s.add_argument("--series", default="sag_fs,cor,sag_3d")
    s.add_argument("--visits", help="comma-separated, e.g. 00M,12M (default: every visit 3DReasonKnee has, else 00M)")
    s.add_argument("--reasonknee", help="only the knees in 3DReasonKnee's split files (participant, visit, side)")
    s.add_argument("--package-files", help="NDA's package_file_metadata_<package>.txt, to look up the s3 addresses")
    s.add_argument("--subset", type=int, help="only about this many knees (70%% train, 15%% val, 15%% test), for a first run")
    s.set_defaults(fn=cmd_oai_list)

    s = sub.add_parser("oai-unpack", help="unpack the downloaded OAI archives")
    s.add_argument("--archives", required=True)
    s.add_argument("--out", required=True)
    s.set_defaults(fn=cmd_oai_unpack)

    s = sub.add_parser("demo", help="run everything on synthetic knees")
    s.add_argument("--out", default="kneemoaks-demo")
    s.add_argument("--n", type=int, default=120)
    s.add_argument("--epochs", type=int)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--knee", type=int, default=0, help="which held-out knee to score for the report")
    s.add_argument("--device")
    s.add_argument("--open", action="store_true")
    s.set_defaults(fn=cmd_demo)

    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
