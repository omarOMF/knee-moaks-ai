"""Held-out evaluation: per-target and per-category agreement with the OAI readers, with figures."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from torch.utils.data import DataLoader

from . import metrics, regions
from .data import Collate, KneeDataset, load_prepared
from .model import load_checkpoint
from .train import Overlap, pick_device, predict_loader

# Published results on OAI knees, for context. Different target sets and splits: indicative only.
PUBLISHED = [
    {
        "study": "Knee3DVLM (arXiv 2610.08482, 2026): DESS + TSE vision-language model",
        "metric": "macro AUC, 57 normal/abnormal targets",
        "value": 0.7874,
    },
    {
        "study": "Knee3DVLM (arXiv 2610.08482, 2026)",
        "metric": "mean balanced accuracy",
        "value": 0.7117,
    },
    {
        "study": "3DReasonKnee (arXiv 2510.20967, 2025): best fine-tuned VLM",
        "metric": "exact-grade accuracy, all categories",
        "value": 0.613,
    },
]


def evaluate(work: Path, checkpoint: Path, out: Path, split: str = "test", device: str | None = None,
             n_boot: int = 500, log=print) -> dict:
    work, out = Path(work), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    dev = pick_device(device)
    model, cfg, targets, extra = load_checkpoint(checkpoint, dev)
    modeled = model.targets
    manifest, _, y = load_prepared(work)
    y = y.reindex(columns=[t.name for t in modeled]).fillna(-1).astype(int)
    rows = manifest[manifest.split == split].reset_index(drop=True)
    if len(rows) == 0:
        raise RuntimeError(f"no prepared scans in split {split!r}")
    log(f"Evaluating {len(rows)} {split} scans from {rows.participant.nunique()} participants")
    dl = DataLoader(KneeDataset(rows, y, cfg, False), collate_fn=Collate(cfg), batch_size=cfg.batch_size,
                    num_workers=min(cfg.workers, 4))
    ov = Overlap(len(regions.SEG_CLASSES), dev)
    probs, ys, idx = predict_loader(model, dl, dev, cfg.amp, ov)
    order = np.argsort(idx)
    probs, ys = probs[order], ys[order]
    thr = extra.get("thresholds", {})
    per = metrics.per_target(modeled, probs, ys, thr)
    summ = metrics.summary(per)
    log("Bootstrapping confidence intervals by participant…")
    ci = metrics.bootstrap(modeled, probs, ys, rows.participant.to_numpy(), thr, n_boot=n_boot)

    readers = metrics.reader_comparison(modeled, per)
    per.to_csv(out / "metrics_per_target.csv", index=False)
    readers.to_csv(out / "agreement_vs_readers.csv", index=False)
    np.savez_compressed(out / "predictions.npz", probs=probs, y=ys, study_id=rows.study_id.to_numpy())
    result = {"split": split, "scans": int(len(rows)), "participants": int(rows.participant.nunique()),
              "checkpoint": str(checkpoint), "summary": summ, "ci95": ci, "published": PUBLISHED,
              "readers": readers.to_dict("records"), "readers_source": metrics.READER_SOURCE,
              "outlines": ov.dice()}
    (out / "metrics_summary.json").write_text(json.dumps(result, indent=1, default=float))
    (out / "summary.md").write_text(_markdown(result, per))
    _figures(modeled, probs, ys, per, out)
    log(_markdown(result, per).split("\n## Per target")[0])
    return result


def _fmt(v, ci=None) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "–"
    s = f"{v:.3f}"
    if ci:
        s += f" ({ci[0]:.3f}–{ci[1]:.3f})"
    return s


def _markdown(res: dict, per: pd.DataFrame) -> str:
    s, ci = res["summary"], res["ci95"]
    lines = [
        f"# Knee MOAKS AI: {res['split']} results",
        "",
        f"{res['scans']} scans from {res['participants']} participants, none of whom were seen in training.",
        "",
        "| Category | Targets | AUC (95% CI) | Balanced accuracy | Exact grade | Kappa (linear) |",
        "|---|---:|---|---|---|---|",
    ]
    for cat, m in sorted(s.items(), key=lambda kv: (kv[0] != "overall", kv[0])):
        lines.append(
            f"| {'**All**' if cat == 'overall' else cat} | {m['targets']} | {_fmt(m['auc'], ci.get(f'{cat}|auc'))} | "
            f"{_fmt(m['balanced_accuracy'], ci.get(f'{cat}|balanced_accuracy'))} | "
            f"{_fmt(m['exact_accuracy'], ci.get(f'{cat}|exact_accuracy'))} | {_fmt(m['kappa_lw'])} |"
        )
    lines += ["", "Kappa is averaged over the items with at least one abnormal knee in this set."]
    if res.get("outlines"):
        o = res["outlines"]
        lines += ["", "## Outlines", "", "Overlap (Dice) of the model's outline of each region with the reference one: 1 is the same outline, "
                  "0 means the model never outlined it. A finding is read from its region, so a region near 0 can't be read well.", "",
                  "| Region | Overlap |", "|---|---:|"]
        lines += [f"| {regions.SEG_DISPLAY.get(k, (k,))[0]} | {v:.2f} |" for k, v in sorted(o.items(), key=lambda kv: kv[1])]
    if res.get("readers"):
        lines += ["", "## Agreement with the OAI readers, next to the agreement between two expert readers", "",
                  "Linear-weighted kappa. A model trained on readers' grades should not be expected to agree with a "
                  "reader better than a second reader does; features where readers disagree will stay weak.", "",
                  "| MOAKS feature | Where | Targets | Model vs reader | Reader vs reader | Ratio |", "|---|---|---:|---|---|---|"]
        for r in res["readers"]:
            lines.append(f"| {r['feature']} | {r['where'] or '–'} | {r['targets']} | {_fmt(r['model_kappa'])} | "
                         f"{_fmt(r['reader_kappa'])} | {_fmt(r['ratio'])} |")
        lines += ["", f"Reader vs reader: {res['readers_source']}."]
    lines += ["", "Published results on OAI knees (different target sets and splits, so indicative only):", ""]
    for p in res["published"]:
        lines.append(f"* {p['study']}: {p['metric']} {p['value']:.3f}")
    lines += ["", "## Per target", "", "| Target | n | Abnormal | AUC | Bal. acc | Exact | Kappa (linear) |", "|---|---:|---:|---|---|---|---|"]
    for r in per.sort_values(["category", "target"]).to_dict("records"):
        lines.append(
            f"| {r['label']} | {r['n']} | {r['n_abnormal']} | {_fmt(r['auc'])} | {_fmt(r['balanced_accuracy'])} | "
            f"{_fmt(r['exact_accuracy'])} | {_fmt(r['kappa_lw'])} |"
        )
    return "\n".join(lines) + "\n"


def _figures(targets, probs, ys, per: pd.DataFrame, out: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve

    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    cats = sorted(per.category.unique())
    fig, axes = plt.subplots(1, len(cats), figsize=(2.6 * len(cats), 2.8), squeeze=False)
    for ax, cat in zip(axes[0], cats):
        idx = [j for j, t in enumerate(targets) if t.category == cat]
        ys_all, ps_all = [], []
        for j in idx:
            m = ys[:, j] >= 0
            ys_all.append((ys[m, j] > 0).astype(int))
            ps_all.append(1 - probs[m, j, 0])
        yy, pp = np.concatenate(ys_all), np.concatenate(ps_all)
        if 0 < yy.sum() < len(yy):
            fpr, tpr, _ = roc_curve(yy, pp)
            ax.plot(fpr, tpr, color="#0A84FF", lw=1.6)
        ax.plot([0, 1], [0, 1], color="#BBBBBB", lw=0.8, ls="--")
        auc = per[per.category == cat].auc.mean()
        ax.set_title(f"{cat}\nmean AUC {auc:.2f}" if not np.isnan(auc) else cat, fontsize=9)
        ax.set_xlabel("1 − specificity")
        ax.set_aspect("equal")
    axes[0][0].set_ylabel("Sensitivity")
    fig.tight_layout()
    fig.savefig(out / "roc_by_category.png", dpi=200)
    plt.close(fig)
