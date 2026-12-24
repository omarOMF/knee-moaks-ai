"""Training loop."""

from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from . import metrics, regions
from .config import Config
from .data import Collate, KneeDataset, load_prepared, onehot_regions, to_device
from .model import KneeMoaksNet, save_checkpoint


def region_loss(logits, seg, dice_weight: float = 1.0, balance: float = 0.5):
    """Weighted cross-entropy over the cells plus one minus the mean Dice overlap of the regions in the batch.

    With every cell counting the same, the femur outweighs the ACL several hundred times and the small regions are
    left as background at almost no cost. So a cell of region r weighs 1 / size(r) ** balance (0: all the same, 1: all
    regions the same in total). The Dice term counts each region once and keeps the outlines from growing too
    large; on its own it cannot start a region the model gives almost no probability."""
    logits = logits.float()
    n = logits.shape[1]
    ok = seg != regions.IGNORE
    size = torch.bincount(seg[ok], minlength=n).to(logits.dtype)
    w = torch.where(size > 0, size.clamp_min(1.0) ** -balance, torch.zeros_like(size))
    ce = F.cross_entropy(logits, seg, weight=w, ignore_index=regions.IGNORE)
    if dice_weight <= 0:
        return ce
    p = logits.softmax(1) * ok.unsqueeze(1)
    both = torch.zeros(n, dtype=logits.dtype, device=logits.device).index_add_(
        0, seg[ok], p.gather(1, seg.masked_fill(~ok, 0).unsqueeze(1))[:, 0][ok])
    dice = ((2 * both + 1) / (p.sum((0, 2, 3, 4)) + size + 1))[1:]
    here = size[1:] > 0
    return ce + dice_weight * (1 - dice[here].mean()) if here.any() else ce


class Overlap:
    """Dice overlap of the model's outlines with the reference ones, per region, over a set of knees."""

    GROUPS = {"menisci": "meniscus", "ACL": "acl", "PCL": "pcl", "cartilage": "cartilage"}

    def __init__(self, n: int, dev):
        self.both, self.sum, self.n = torch.zeros(n, device=dev), torch.zeros(n, device=dev), n

    def add(self, logits, seg):
        ok = seg != regions.IGNORE
        p, t = logits.argmax(1)[ok], seg[ok]
        self.both += torch.bincount(t[p == t], minlength=self.n)
        self.sum += torch.bincount(p, minlength=self.n) + torch.bincount(t, minlength=self.n)

    def dice(self) -> dict[str, float]:
        d = (2 * self.both / self.sum.clamp_min(1)).tolist()
        return {name: d[i] for i, name in enumerate(regions.SEG_CLASSES) if i and self.sum[i] > 0}

    def groups(self) -> dict[str, float]:
        d = self.dice()
        out = {"all": float(np.mean(list(d.values())))} if d else {}
        for g, key in self.GROUPS.items():
            v = [x for k, x in d.items() if key in k]
            if v:
                out[g] = float(np.mean(v))
        return out


def pick_device(name: str | None = None) -> torch.device:
    if name:
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def class_weights(targets, device, power: float = 0.0, by_category: dict | None = None) -> torch.Tensor:
    """1 / count ** power per class, normalized to mean 1 over present classes. Power 0: every knee counts the same,
    so the probabilities follow how common each grade really is. by_category multiplies every grade of a kind of
    finding alike, so it says how much the finding matters without shifting its probabilities."""
    unknown = set(by_category or {}) - {t.category for t in targets}
    if unknown:
        print(f"no finding of this kind is modeled, so its weight is not used: {sorted(unknown)}", flush=True)
    K = max(t.n_classes for t in targets)
    w = torch.zeros(len(targets), K)
    for i, t in enumerate(targets):
        c = torch.tensor(t.counts, dtype=torch.float)
        wi = torch.where(c > 0, c.clamp_min(1.0) ** -power, torch.zeros_like(c))
        if wi.sum() > 0:
            wi = wi / wi[c > 0].mean()
        w[i, : t.n_classes] = wi * float((by_category or {}).get(t.category, 1.0))
    return w.to(device)


def ordered(targets, device) -> torch.Tensor:
    """Targets whose grades are steps of one scale (all but the meniscus types)."""
    return torch.tensor([t.n_classes > 2 and "morphology" not in t.name for t in targets], device=device)


def grading_loss(logits, y, weights, smoothing: float, is_ordered=None, ordinal_weight: float = 0.0):
    """Mean over labelled (scan, target) pairs of weighted cross-entropy, plus for ordered grades the squared
    difference between the cumulative distributions, which grows with the number of grades a miss is off by."""
    B, T, K = logits.shape
    mask = y >= 0
    if mask.sum() == 0:
        return logits.sum() * 0.0
    yl = y.clamp_min(0)
    logp = F.log_softmax(logits.float(), -1)
    nll = -logp.gather(-1, yl.unsqueeze(-1)).squeeze(-1)
    if smoothing > 0:
        valid = logits > -1e3
        smooth = -(logp * valid).sum(-1) / valid.sum(-1).clamp_min(1)
        nll = (1 - smoothing) * nll + smoothing * smooth
    if ordinal_weight > 0 and is_ordered is not None:
        steps = torch.arange(K, device=logits.device)
        cdf = logp.exp().cumsum(-1)
        true = (steps >= yl.unsqueeze(-1)).float()
        nll = nll + ordinal_weight * ((cdf - true) ** 2).sum(-1) * is_ordered
    w = weights.unsqueeze(0).expand(B, T, K).gather(-1, yl.unsqueeze(-1)).squeeze(-1)
    return (nll * w * mask).sum() / (w * mask).sum().clamp_min(1e-6)


@torch.no_grad()
def predict_loader(model, loader, device, amp: bool, overlap: "Overlap | None" = None):
    model.eval()
    probs, ys, idxs = [], [], []
    for batch in loader:
        x = to_device(batch["scans"], device)
        with torch.autocast(device.type, enabled=amp and device.type == "cuda", dtype=torch.bfloat16):
            out = model(x)
        if overlap is not None:
            overlap.add(out["seg_logits"], batch["seg"].to(device))
        probs.append(out["logits"].float().softmax(-1).cpu().numpy())
        # copies: a view would keep each batch's shared memory from the loading processes open, and over about
        # a thousand scans that runs into the limit on open files
        ys.append(batch["y"].numpy().copy())
        idxs.append(batch["idx"].numpy().copy())
    return np.concatenate(probs), np.concatenate(ys), np.concatenate(idxs)


def train(work: Path, cfg: Config, out: Path, device: str | None = None, log=print, max_epochs: int | None = None) -> Path:
    work, out = Path(work), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    random.seed(cfg.seed)
    dev = pick_device(device)
    amp = cfg.amp and dev.type == "cuda"

    manifest, targets, y = load_prepared(work)
    modeled = [t for t in targets if t.modeled]
    tr, va, _ = split_by_participant(manifest, log)
    if len(tr) == 0 or len(va) == 0:
        raise RuntimeError(f"need train and val scans; have {len(tr)} train, {len(va)} val")
    log(f"Training on {len(tr)} scans, validating on {len(va)}; {len(modeled)} targets; device {dev}")

    model = KneeMoaksNet(cfg, targets).to(dev)
    enc_params = list(model.encoder.parameters())
    enc_ids = {id(p) for p in enc_params}
    other = [p for p in model.parameters() if id(p) not in enc_ids]
    opt = torch.optim.AdamW(
        [{"params": enc_params, "lr": cfg.backbone_lr}, {"params": other, "lr": cfg.lr}],
        weight_decay=cfg.weight_decay,
    )
    epochs = max_epochs or cfg.epochs
    dl_tr = DataLoader(
        KneeDataset(tr, y, cfg, True), collate_fn=Collate(cfg),
        batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.workers,
        pin_memory=dev.type == "cuda", drop_last=len(tr) > cfg.batch_size, persistent_workers=cfg.workers > 0,
    )
    dl_va = DataLoader(
        KneeDataset(va, y, cfg, False), collate_fn=Collate(cfg),
        batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.workers, persistent_workers=cfg.workers > 0,
    )
    steps = epochs * len(dl_tr)
    warm = max(1, int(cfg.warmup_epochs * len(dl_tr)))
    base = [g["lr"] for g in opt.param_groups]

    def set_lr(step):
        f = step / warm if step < warm else 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, steps - warm)))
        for g, b in zip(opt.param_groups, base):
            g["lr"] = b * f

    cw, steps_of = class_weights(modeled, dev, cfg.class_weight_power, cfg.category_weights), ordered(modeled, dev)
    n_seg = len(regions.SEG_CLASSES)
    best, best_epoch, step = -1.0, -1, 0
    history = []
    ckpt = out / "best.pt"
    for epoch in range(1, epochs + 1):
        model.train()
        t0 = time.time()
        tot, n = {"grade": 0.0, "seg": 0.0}, 0
        teacher_p = cfg.teacher_regions * (1 - (epoch - 1) / max(1, epochs))
        for batch in dl_tr:
            set_lr(step)
            step += 1
            x = to_device(batch["scans"], dev)
            seg = batch["seg"].to(dev)
            yb = batch["y"].to(dev)
            use_teacher = batch["has_seg"].all().item() and random.random() < teacher_p
            reg = onehot_regions(seg, n_seg) if use_teacher else None
            with torch.autocast(dev.type, enabled=amp, dtype=torch.bfloat16):
                o = model(x, regions_onehot=reg)
            lg = grading_loss(o["logits"], yb, cw, cfg.label_smoothing, steps_of, cfg.ordinal_weight)
            if (seg != regions.IGNORE).any():
                ls = region_loss(o["seg_logits"], seg, cfg.dice_weight, cfg.region_balance)
            else:
                ls = lg * 0.0
            loss = lg + cfg.seg_weight * ls
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()
            tot["grade"] += float(lg.detach())
            tot["seg"] += float(ls.detach())
            n += 1

        ov = Overlap(n_seg, dev)
        probs, ys, _ = predict_loader(model, dl_va, dev, amp, ov)
        g = ov.groups()
        df = metrics.per_target(modeled, probs, ys)
        s = metrics.summary(df)["overall"]
        score = s["auc"] if s["auc"] is not None else s["exact_accuracy"]
        rec = {
            "epoch": epoch,
            "loss_grade": tot["grade"] / max(1, n),
            "loss_seg": tot["seg"] / max(1, n),
            "val_auc": s["auc"],
            "val_balanced_accuracy": s["balanced_accuracy"],
            "val_exact_accuracy": s["exact_accuracy"],
            "val_outline_dice": g,
            "seconds": round(time.time() - t0, 1),
        }
        history.append(rec)
        log(
            f"epoch {epoch:>3}/{epochs}  grade loss {rec['loss_grade']:.3f}  seg loss {rec['loss_seg']:.3f}  "
            f"val AUC {_f(s['auc'])}  bal.acc {_f(s['balanced_accuracy'])}  exact {_f(s['exact_accuracy'])}  "
            f"outlines {_f(g.get('all'))} (menisci {_f(g.get('menisci'))}, ACL {_f(g.get('ACL'))})  ({rec['seconds']}s)"
        )
        if score > best:
            best, best_epoch = score, epoch
            thr = metrics.prevalence_thresholds(modeled, probs)
            save_checkpoint(ckpt, model, cfg, targets, {"epoch": epoch, "val": s, "thresholds": thr})
        elif epoch - best_epoch >= cfg.patience:
            log(f"No improvement for {cfg.patience} epochs; stopping.")
            break
        (out / "history.json").write_text(json.dumps(history, indent=1))
    (out / "history.json").write_text(json.dumps(history, indent=1))
    log(f"Best validation score {best:.3f} at epoch {best_epoch}; saved {ckpt}")
    return ckpt


def split_by_participant(manifest, log=print):
    """train, val and test rows, with no participant in more than one of them.

    The test split is kept as published (so results compare with other work on it); a participant's
    knees and visits are removed from training and validation if any of them is in test, and from
    training if any is in validation.
    """
    te = manifest[manifest.split == "test"]
    va = manifest[(manifest.split == "val") & ~manifest.participant.isin(set(te.participant))]
    tr = manifest[(manifest.split == "train") & ~manifest.participant.isin(set(te.participant) | set(va.participant))]
    dropped = (manifest.split == "train").sum() - len(tr) + (manifest.split == "val").sum() - len(va)
    if dropped:
        log(f"Removed {dropped} training/validation scans whose participant also has scans in a later split")
    return tr, va, te


def _f(v) -> str:
    return "n/a" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.3f}"
