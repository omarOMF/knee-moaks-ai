"""Agreement metrics, per target and per MOAKS category, with participant-level bootstrap CIs."""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, roc_auc_score

from .labels import Target


def decide(p: np.ndarray, thr: float) -> np.ndarray:
    """Grades from class probabilities (N, K): abnormal if P(abnormal) >= thr, then the likeliest abnormal grade."""
    p_abn = 1.0 - p[:, 0]
    worst = 1 + p[:, 1:].argmax(1)
    return np.where(p_abn >= thr, worst, 0)


def per_target(targets: list[Target], probs: np.ndarray, y: np.ndarray, thresholds: dict[str, float] | None = None) -> pd.DataFrame:
    """probs: (N, T, K) class probabilities; y: (N, T) grades, -1 missing."""
    rows = []
    for j, t in enumerate(targets):
        m = y[:, j] >= 0
        if m.sum() == 0:
            continue
        yt = np.clip(y[m, j], 0, t.n_classes - 1)
        p = probs[m, j, : t.n_classes]
        p_abn = 1.0 - p[:, 0]
        ab = (yt > 0).astype(int)
        thr = (thresholds or {}).get(t.name, 0.5)
        pred = decide(p, thr)
        pred_ab = (pred > 0).astype(int)
        row = {
            "target": t.name,
            "label": t.label,
            "category": t.category,
            "n": int(m.sum()),
            "n_abnormal": int(ab.sum()),
            "prevalence": float(ab.mean()),
            "auc": float(roc_auc_score(ab, p_abn)) if 0 < ab.sum() < len(ab) else np.nan,
            "balanced_accuracy": _balanced_acc(ab, pred_ab),
            "sensitivity": float((pred_ab[ab == 1] == 1).mean()) if ab.sum() else np.nan,
            "specificity": float((pred_ab[ab == 0] == 0).mean()) if (ab == 0).sum() else np.nan,
            "exact_accuracy": float((pred == yt).mean()),
            "within_one": float((np.abs(pred - yt) <= 1).mean()),
            "kappa_qw": _qwk(yt, pred, t.n_classes) if t.n_classes > 2 else np.nan,
            "kappa_lw": _lwk(yt, pred, t.n_classes),
            "kappa": _kappa(yt, pred),
            "threshold": thr,
        }
        rows.append(row)
    return pd.DataFrame(rows)


def _balanced_acc(y, pred) -> float:
    vals = [float((pred[y == c] == c).mean()) for c in (0, 1) if (y == c).any()]
    return float(np.mean(vals)) if vals else np.nan


def _qwk(y, pred, k) -> float:
    if len(np.unique(np.concatenate([y, pred]))) < 2:
        return np.nan
    return float(cohen_kappa_score(y, pred, labels=list(range(k)), weights="quadratic"))


def _lwk(y, pred, k) -> float:
    """Linear-weighted kappa, the statistic MOAKS's reliability study reported (equals plain kappa for 2 classes)."""
    if len(np.unique(np.concatenate([y, pred]))) < 2:
        return np.nan
    return float(cohen_kappa_score(y, pred, labels=list(range(k)), weights="linear"))


def _kappa(y, pred) -> float:
    if len(np.unique(np.concatenate([y, pred]))) < 2:
        return np.nan
    return float(cohen_kappa_score(y, pred))


def prevalence_thresholds(targets: list[Target], probs: np.ndarray) -> dict[str, float]:
    """Per target, the P(abnormal) cut at which the model calls a finding as often as the readers did in training.

    It needs no validation labels, so it does not chase the few abnormal knees a small validation set has, and
    the model neither over- nor under-calls on average."""
    out = {}
    for j, t in enumerate(targets):
        p = np.sort(1.0 - probs[:, j, 0])[::-1].astype(float)
        m = int(round(len(p) * sum(t.counts[1:]) / max(1, sum(t.counts))))
        if m >= len(p):
            out[t.name] = float(p[-1])
        elif m == 0:  # rarer than one knee in this set: only a knee that stands out from all of them
            out[t.name] = min(0.5, float(np.nextafter(p[0], 1.0)))
        else:
            out[t.name] = float((p[m - 1] + p[m]) / 2)
    return out


def summary(df: pd.DataFrame) -> dict:
    """Macro averages overall and by category (targets with an AUC only)."""
    out = {"overall": _means(df)}
    for cat, g in df.groupby("category"):
        out[cat] = _means(g)
    return out


def _means(g: pd.DataFrame) -> dict:
    k = g[g.n_abnormal > 0] if "n_abnormal" in g else g  # kappa says nothing where no knee is abnormal
    return {
        "targets": int(len(g)),
        "auc": float(np.nanmean(g.auc)) if g.auc.notna().any() else None,
        "balanced_accuracy": float(np.nanmean(g.balanced_accuracy)) if g.balanced_accuracy.notna().any() else None,
        "exact_accuracy": float(np.nanmean(g.exact_accuracy)),
        "kappa_qw": float(np.nanmean(k.kappa_qw)) if k.kappa_qw.notna().any() else None,
        "kappa_lw": float(np.nanmean(k.kappa_lw)) if "kappa_lw" in k and k.kappa_lw.notna().any() else None,
    }


def bootstrap(targets: list[Target], probs: np.ndarray, y: np.ndarray, participants: np.ndarray,
              thresholds: dict[str, float] | None, n_boot: int = 500, seed: int = 0) -> dict:
    """95% CIs of the macro metrics, resampling participants (a participant's knees and visits stay together)."""
    rng = np.random.default_rng(seed)
    groups = defaultdict(list)
    for i, p in enumerate(participants):
        groups[p].append(i)
    keys = list(groups)
    draws = defaultdict(list)
    for _ in range(n_boot):
        pick = rng.choice(len(keys), size=len(keys), replace=True)
        idx = np.concatenate([groups[keys[k]] for k in pick])
        df = per_target(targets, probs[idx], y[idx], thresholds)
        s = summary(df)
        for cat, m in s.items():
            for k, v in m.items():
                if k != "targets" and v is not None:
                    draws[(cat, k)].append(v)
    return {
        f"{cat}|{k}": [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
        for (cat, k), v in draws.items()
        if len(v) >= max(20, n_boot // 5)
    }


# ---------------------------------------------------------------- how well two expert readers agree

# Inter-reader linear-weighted kappa from the MOAKS reliability study: two expert readers, 20 OAI knees
# (KL 2-3). Hunter DJ et al., Osteoarthritis Cartilage 2011;19:990-1002, Table 6, doi:10.1016/j.joca.2011.05.004.
# A model trained on readers' grades should not be expected to agree with a reader better than a second reader does.
READER_KAPPA = {
    ("Cartilage area", "femoral"): 0.62, ("Cartilage area", "tibial"): 0.36, ("Cartilage area", "patellar"): 0.71,
    ("Cartilage full-thickness", "femoral"): 0.79, ("Cartilage full-thickness", "tibial"): 0.73,
    ("Cartilage full-thickness", "patellar"): 0.85,
    ("BML size", "femoral"): 0.82, ("BML size", "tibial"): 0.96, ("BML size", "patellar"): 0.87,
    ("BML size", "subspinous"): 0.76,
    ("BML number", "femoral"): 0.78, ("BML number", "tibial"): 0.82, ("BML number", "patellar"): 0.93,
    ("BML number", "subspinous"): 0.72,
    ("BML % not cyst", "femoral"): 0.74, ("BML % not cyst", "tibial"): 0.74, ("BML % not cyst", "patellar"): 1.00,
    ("BML % not cyst", "subspinous"): 0.65,
    ("Meniscal morphology", "medial"): 0.97, ("Meniscal morphology", "lateral"): 0.95,
    ("Meniscal extrusion", "medial"): 0.66, ("Meniscal extrusion", "lateral"): 0.79,
    ("Osteophytes", "femoral"): 0.80, ("Osteophytes", "tibial"): 0.49, ("Osteophytes", "patellar"): 0.64,
    ("Hoffa-synovitis", ""): 0.70, ("Effusion-synovitis", ""): 0.72,
}
READER_SOURCE = "Hunter et al. 2011, two expert readers, 20 OAI knees (doi:10.1016/j.joca.2011.05.004)"
_BONE = {"femur": "femoral", "tibia": "tibial", "patella": "patellar"}


def reader_feature(region_key: str, field: str) -> tuple[str, str] | None:
    """The MOAKS reliability feature a target belongs to, as a key of READER_KAPPA, or None."""
    k, f = region_key.lower(), field.lower()
    bone = "subspinous" if "subspinous" in k else _BONE.get(k.split("_")[0], "")
    if k.endswith("_bml"):
        if f.startswith("size"):
            return ("BML size", bone)
        if f.startswith("number"):
            return ("BML number", bone)
        if f.startswith("%"):
            return ("BML % not cyst", bone)
    if k.endswith("cartilage_lesion") and bone != "subspinous":
        return ("Cartilage area", bone) if f == "size" else ("Cartilage full-thickness", bone)
    if k.endswith("_osteophyte"):
        return ("Osteophytes", bone)
    if "meniscus" in k and "morpholog" in k:
        return ("Meniscal morphology", "medial" if "medial" in k else "lateral")
    if "meniscus" in k and "extrusion" in k:
        return ("Meniscal extrusion", "medial" if "medial" in k else "lateral")
    if "hoffa" in k:
        return ("Hoffa-synovitis", "")
    if "effusion" in k:
        return ("Effusion-synovitis", "")
    return None


def reader_comparison(targets: list[Target], per: pd.DataFrame) -> pd.DataFrame:
    """Per MOAKS feature: the model's mean linear-weighted kappa with the readers, next to two readers' kappa."""
    by_name = {t.name: t for t in targets}
    rows = []
    for r in per.to_dict("records"):
        t = by_name.get(r["target"])
        feat = reader_feature(t.region_key, t.field) if t else None
        if feat is None or feat not in READER_KAPPA:
            continue
        rows.append({"feature": feat[0], "where": feat[1], "kappa_lw": r.get("kappa_lw", np.nan), "n_abnormal": r["n_abnormal"]})
    if not rows:
        return pd.DataFrame(columns=["feature", "where", "targets", "model_kappa", "reader_kappa", "ratio"])
    df = pd.DataFrame(rows)
    out = (df.groupby(["feature", "where"]).agg(targets=("kappa_lw", "size"), model_kappa=("kappa_lw", "mean"))
           .reset_index())
    out["reader_kappa"] = [READER_KAPPA[(a, b)] for a, b in zip(out.feature, out["where"])]
    out["ratio"] = out.model_kappa / out.reader_kappa
    return out
