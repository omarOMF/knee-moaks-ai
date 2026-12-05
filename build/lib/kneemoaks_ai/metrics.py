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


def _kappa(y, pred) -> float:
    if len(np.unique(np.concatenate([y, pred]))) < 2:
        return np.nan
    return float(cohen_kappa_score(y, pred))


def youden_thresholds(targets: list[Target], probs: np.ndarray, y: np.ndarray) -> dict[str, float]:
    """Per target, the P(abnormal) cut that maximizes sensitivity + specificity (on validation)."""
    out = {}
    for j, t in enumerate(targets):
        m = y[:, j] >= 0
        ab = (y[m, j] > 0).astype(int)
        if m.sum() == 0 or ab.sum() == 0 or ab.sum() == len(ab):
            out[t.name] = 0.5
            continue
        p = 1.0 - probs[m, j, 0]
        cands = np.unique(np.quantile(p, np.linspace(0.01, 0.99, 99)))
        best, best_t = -1.0, 0.5
        for c in cands:
            pred = (p >= c).astype(int)
            j_ = _balanced_acc(ab, pred)
            if j_ > best:
                best, best_t = j_, float(c)
        out[t.name] = best_t
    return out


def summary(df: pd.DataFrame) -> dict:
    """Macro averages overall and by category (targets with an AUC only)."""
    out = {"overall": _means(df)}
    for cat, g in df.groupby("category"):
        out[cat] = _means(g)
    return out


def _means(g: pd.DataFrame) -> dict:
    return {
        "targets": int(len(g)),
        "auc": float(np.nanmean(g.auc)) if g.auc.notna().any() else None,
        "balanced_accuracy": float(np.nanmean(g.balanced_accuracy)) if g.balanced_accuracy.notna().any() else None,
        "exact_accuracy": float(np.nanmean(g.exact_accuracy)),
        "kappa_qw": float(np.nanmean(g.kappa_qw)) if g.kappa_qw.notna().any() else None,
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
