"""kneemoaks-ai: automated MOAKS scoring of knee MRI.

  kneemoaks-ai inspect   --reasonknee DATA                  check the label files, list the MOAKS targets
  kneemoaks-ai prepare   --reasonknee DATA --oai OAI --out WORK   convert and cache the scans
  kneemoaks-ai train     --work WORK --out RUN              train the model
  kneemoaks-ai evaluate  --work WORK --checkpoint RUN/best.pt     held-out agreement with the readers
  kneemoaks-ai predict   --checkpoint RUN/best.pt --input SCAN --out DIR   score one knee, write the report
  kneemoaks-ai show      --work WORK --study ID --out DIR    a scan with its reference MOAKS read (no model)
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
    if not (src.oai_images or src.nifti):
        sys.exit("give --oai (DICOM image packages) or --nifti (converted images)")
    splits = tuple(s.strip() for s in a.splits.split(","))
    prepare(src, cfg, Path(a.out), workers=a.workers, limit=a.limit, splits=splits, log=_log)
    Path(a.out, "config.yaml").write_text(Path(a.config).read_text() if a.config else "")


def cmd_train(a):
    from .train import train

    cfg = Config.load(a.config or (Path(a.work) / "config.yaml"))
    if a.epochs:
        cfg.epochs = a.epochs
    if a.workers is not None:
        cfg.workers = a.workers
    train(Path(a.work), cfg, Path(a.out), device=a.device, log=_log)


def cmd_evaluate(a):
    from .evaluate import evaluate

    out = Path(a.out or Path(a.checkpoint).parent / f"eval_{a.split}")
    evaluate(Path(a.work), Path(a.checkpoint), out, split=a.split, device=a.device, n_boot=a.bootstrap, log=_log)
    _log(f"Wrote {out}/summary.md, metrics_per_target.csv and roc_by_category.png")


def cmd_predict(a):
    from .predict import predict, write_outputs

    t0 = time.time()
    pred = predict(Path(a.checkpoint), Path(a.input), side=a.side, device=a.device)
    ev = _find_eval(Path(a.checkpoint))
    files = write_outputs(pred, Path(a.out), eval_summary=ev, title_note=a.note or "")
    _log(f"Scored in {time.time() - t0:.1f}s. Report: {files['report']}")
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

    test = pd.read_csv(data / "split_files" / "test_split.csv", dtype=str).iloc[0]
    series = out / "synthetic" / "OAI" / "00mDESS" / "0.C.2" / test.patient_id / test.study_folder / test.series_folder
    pred = predict(ckpt, series, device=a.device)
    files = write_outputs(pred, out / "report", eval_summary=ev,
                          title_note="Synthetic demo: a geometric phantom, not a real knee. It shows the pipeline working end to end; real results need training on OAI.")
    _log(f"Done. Report: {files['report']}")
    if a.open:
        webbrowser.open(Path(files["report"]).resolve().as_uri())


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
    s.set_defaults(fn=cmd_prepare)

    s = sub.add_parser("train", help="train the model")
    s.add_argument("--work", required=True)
    s.add_argument("--out", required=True, help="run folder for checkpoints and logs")
    s.add_argument("--config")
    s.add_argument("--epochs", type=int)
    s.add_argument("--workers", type=int)
    s.add_argument("--device", help="cuda, mps or cpu (default: best available)")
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

    s = sub.add_parser("demo", help="run everything on synthetic knees")
    s.add_argument("--out", default="kneemoaks-demo")
    s.add_argument("--n", type=int, default=120)
    s.add_argument("--epochs", type=int)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--device")
    s.add_argument("--open", action="store_true")
    s.set_defaults(fn=cmd_demo)

    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
