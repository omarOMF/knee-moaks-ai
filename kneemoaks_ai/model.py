"""KneeMoaksNet: segment the knee's MOAKS regions, then grade each item inside its region.

Architecture
------------
* 2.5D encoder: every scan is read in its own slices, as acquired (the coronal from the front), each slice with its
  two neighbours as a 3-channel image, by an ImageNet CNN (timm). No scan is resampled onto another one's grid.
* The knee's shared grid: the features of each scan (stride 4, and 8 + 16 fused FPN-style) are looked up at the
  same points of the knee, through the scan's position and alignment. A learned embedding tells the model which scan a
  feature came from, and at every point a gate weighs the scans (softmax over the scans that cover it), so a missing
  scan, or one that doesn't reach that far, is left out. The gate weights show which scan a finding was read from.
* Cells of 1.4 mm carry the grading; a small 3-D block at 2.8 mm mixes neighbouring cells first.
* Segmentation head (one label per cell): the region classes in :data:`regions.SEG_CLASSES`, trained on
  3DReasonKnee's masks; at prediction it tells each MOAKS item where to look.
* Region-restricted attention pooling: every MOAKS target has a learned query; it attends over
  the cells of its region (and a rim of 5.6 mm around it) and the attended embedding is
  classified into the target's grades, together with the strongest response in the region (so a small lesion
  counts before attention has learned to find it) and a whole-knee term.
* Heat map: for each finding, how much each location added to the predicted abnormal grade over normal. It
  is an exact split of the two location-dependent terms of the grade's score (attention-pooled and
  region maximum), not a saliency map computed afterwards.
"""

from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import regions
from .config import Config
from .labels import Target


def _encoder(name: str, pretrained: bool):
    import timm

    probe = timm.create_model(name, pretrained=False, features_only=True)
    red = probe.feature_info.reduction()
    try:
        idx = (red.index(4), red.index(8), red.index(16))
    except ValueError as e:
        raise ValueError(f"backbone {name} has no stride-4, 8 and 16 features: {red}") from e
    enc = timm.create_model(name, pretrained=pretrained, features_only=True, out_indices=idx)
    return enc, enc.feature_info.channels()


class KneeMoaksNet(nn.Module):
    def __init__(self, cfg: Config, targets: list[Target]):
        super().__init__()
        self.cfg = cfg
        self.targets = [t for t in targets if t.modeled]
        if not self.targets:
            raise ValueError("no targets to model")
        self.stride = cfg.slice_stride
        self.rim = max(1, round(cfg.rim_mm / (cfg.cell * cfg.spacing_mm)))
        C, E = cfg.width, cfg.embed
        self.n_series = len(cfg.series)
        self.encoder, (c4, c8, c16) = _encoder(cfg.backbone, cfg.pretrained)
        self.lat4 = nn.Conv2d(c4, C // 2, 1)
        self.lat8 = nn.Conv2d(c8, C, 1)
        self.lat16 = nn.Conv2d(c16, C, 1)
        # which scan is which, and how much each counts at each location
        self.series_emb8 = nn.Parameter(torch.zeros(self.n_series, C))
        self.series_emb4 = nn.Parameter(torch.zeros(self.n_series, C // 2))
        self.gate8 = nn.Conv2d(C, 1, 1)
        self.gate4 = nn.Conv2d(C // 2, 1, 1)
        for g in (self.gate8, self.gate4):
            nn.init.zeros_(g.weight)
            nn.init.zeros_(g.bias)
        self.mix = nn.Sequential(
            nn.Conv3d(C, C, (3, 1, 1), padding=(1, 0, 0)),
            nn.GroupNorm(8, C),
            nn.GELU(),
            nn.Conv3d(C, C, 3, padding=1),
            nn.GroupNorm(8, C),
            nn.GELU(),
        )
        n_seg = len(regions.SEG_CLASSES)
        # segmentation at stride 4, for sharp region boundaries
        self.seg_up = nn.Sequential(nn.Conv2d(C + C // 2, C // 2, 3, padding=1), nn.GroupNorm(8, C // 2), nn.GELU())
        self.seg_head = nn.Conv2d(C // 2, n_seg, 1)
        self.proj = nn.Sequential(nn.Conv3d(C // 2, E, 1), nn.GELU(), nn.Conv3d(E, E, 1))

        # regions each target pools over
        groups: list[tuple[str, ...]] = []
        for t in self.targets:
            if t.roi not in groups:
                groups.append(t.roi)
        gc = torch.zeros(len(groups), n_seg)
        for g, roi in enumerate(groups):
            if roi == (regions.GLOBAL,):
                gc[g] = 1.0
            elif roi == (regions.KNEE,):
                gc[g, 1:] = 1.0
            else:
                for name in roi:
                    gc[g, regions.SEG_INDEX[name]] = 1.0
        self.groups = groups
        self.register_buffer("group_classes", gc, persistent=False)
        self.register_buffer(
            "target_group", torch.tensor([groups.index(t.roi) for t in self.targets]), persistent=False
        )

        T = len(self.targets)
        K = max(t.n_classes for t in self.targets)
        valid = torch.zeros(T, K, dtype=torch.bool)
        for i, t in enumerate(self.targets):
            valid[i, : t.n_classes] = True
        self.register_buffer("valid", valid, persistent=False)
        self.query = nn.Parameter(torch.randn(T, E) * 0.02)
        self.W = nn.Parameter(torch.randn(T, K, E) * (1.0 / math.sqrt(E)))
        # strongest response in the region: lets a small lesion count before attention has learned to find it
        self.M = nn.Parameter(torch.randn(T, K, E) * (0.5 / math.sqrt(E)))
        self.G = nn.Parameter(torch.zeros(T, K, E))
        # start each target at its training prevalence
        b = torch.zeros(T, K)
        for i, t in enumerate(self.targets):
            counts = torch.tensor(t.counts, dtype=torch.float) + 1.0
            b[i, : t.n_classes] = torch.log(counts / counts.sum())
        self.b = nn.Parameter(b)

    # ------------------------------------------------------------------

    @staticmethod
    def _region_max(E: torch.Tensor, gm: torch.Tensor) -> torch.Tensor:
        """Per region group, the channel-wise maximum of the embedding over the region's cells: (B, G, Emb)."""
        out = []
        for g in range(gm.shape[1]):
            pen = torch.log(gm[:, g : g + 1].clamp_min(1e-4)) * 10.0  # B, 1, N
            with torch.no_grad():  # find the maximum without keeping a copy of E per region
                idx = (E + pen).argmax(-1, keepdim=True)
            out.append((E.gather(-1, idx) + pen.expand(-1, E.shape[1], -1).gather(-1, idx)).squeeze(-1))
        return torch.stack(out, 1)

    def _points(self, cell: int, step: int, dev) -> torch.Tensor:
        """Grid voxels (d, h, w, 1) at the centres of the cells: (D', h, w, 4)."""
        D, H, W = self.cfg.shape
        d = torch.arange(0, D, step, device=dev, dtype=torch.float32)
        h = torch.arange(H // cell, device=dev, dtype=torch.float32) * cell + self.cfg.cell // 2 + (cell - self.cfg.cell) / 2
        w = torch.arange(W // cell, device=dev, dtype=torch.float32) * cell + self.cfg.cell // 2 + (cell - self.cfg.cell) / 2
        g = torch.stack(torch.meshgrid(d, h, w, indexing="ij"), -1)
        return torch.cat([g, torch.ones_like(g[..., :1])], -1)

    @staticmethod
    def _look_up(f: torch.Tensor, pts: torch.Tensor, m: torch.Tensor, size: torch.Tensor, step: int, red: int):
        """Features f (n, C, h, w) of one scan at grid points: (D', C, h', w') and which points the scan covers."""
        # positions need full precision: in bfloat16 a column number would be rounded by a pixel or two
        with torch.autocast(f.device.type, enabled=False):
            q = pts @ m.T.float()  # slice, row, column in the scan
            inside = ((q[..., :3] >= -0.5) & (q[..., :3] <= size - 0.5)).all(-1)
            n, _, h, w = f.shape
            # normalized to [-1, 1] over the feature volume, in grid_sample's order (column, row, slice)
            g = torch.stack([2 * (q[..., 2] / red + 0.5) / w - 1, 2 * (q[..., 1] / red + 0.5) / h - 1,
                             2 * (q[..., 0] / step + 0.5) / n - 1], -1)
            v = F.grid_sample(f.permute(1, 0, 2, 3)[None].float(), g[None], mode="bilinear", padding_mode="border", align_corners=False)
        return v[0].permute(1, 0, 2, 3), inside

    @staticmethod
    def _fuse(f: torch.Tensor, gate: nn.Module, emb: torch.Tensor, cover: torch.Tensor):
        """f: (B, S, D', C, h, w) per-scan features, cover (B, S, D', h, w) -> (B, D', C, h, w) and the weights."""
        B, S, Dp, C, h, w = f.shape
        f = f + emb.view(1, S, 1, C, 1, 1)
        g = gate(f.flatten(0, 2)).view(B, S, Dp, h, w).float()
        wts = g.masked_fill(~cover, -1e4).softmax(1) * cover
        return (wts.unsqueeze(3).to(f.dtype) * f).sum(1), wts

    def _features(self, x: dict[str, torch.Tensor]):
        """Cell features (B, C/2, D', h, w), segmentation logits (B, n_seg, D', h, w) and the per-scan weights
        at twice the cell size (B, S, D', h/2, w/2)."""
        c = self.cfg
        pix = (x["pix"][x["win"]].float() / 255.0 - 0.45) / 0.25  # N, 3, H, W
        f4, f8, f16 = self.encoder(pix)
        f = self.lat8(f8) + F.interpolate(self.lat16(f16), size=f8.shape[-2:], mode="bilinear", align_corners=False)
        l4 = self.lat4(f4)
        B, S = x["span"].shape[:2]
        fused = []
        weights = None
        for feat, red, cell, gate, emb in ((f, 8, 2 * c.cell, self.gate8, self.series_emb8),
                                           (l4, 4, c.cell, self.gate4, self.series_emb4)):
            pts = self._points(cell, c.slice_stride, pix.device)
            vol = feat.new_zeros((B, S, pts.shape[0], feat.shape[1], *pts.shape[1:3]))
            cover = torch.zeros((B, S, *pts.shape[:3]), dtype=torch.bool, device=pix.device)
            rows = []
            for b in range(B):
                for s in range(S):
                    a, n, step = (int(v) for v in x["span"][b, s])
                    if n == 0:
                        rows.append(vol[b, s])
                        continue
                    v, cover[b, s] = self._look_up(feat[a : a + n], pts, x["map"][b, s], x["size"][b, s], step, red)
                    rows.append(v.to(feat.dtype))
            o, w = self._fuse(torch.stack(rows).view(B, S, *rows[0].shape), gate, emb, cover)
            fused.append(o)
            weights = w if weights is None else weights
        f, l4 = fused  # B, D', C, h, w
        Dp = f.shape[1]
        f = f.permute(0, 2, 1, 3, 4).contiguous()
        f = f + self.mix(f)
        fm = f.permute(0, 2, 1, 3, 4).flatten(0, 1)
        l4 = l4.flatten(0, 1)
        s4 = torch.cat([F.interpolate(fm, size=l4.shape[-2:], mode="bilinear", align_corners=False), l4], 1)
        u = self.seg_up(s4)
        seg = self.seg_head(u)
        seg = seg.view(B, Dp, -1, *seg.shape[-2:]).permute(0, 2, 1, 3, 4)
        u = u.view(B, Dp, -1, *u.shape[-2:]).permute(0, 2, 1, 3, 4)
        return u, seg, weights

    def region_cells(self, rp: torch.Tensor) -> torch.Tensor:
        """Per region group, how much each cell belongs to it, with the rim: (B, G, N)."""
        gm = torch.einsum("gc,bcdhw->bgdhw", self.group_classes, rp)
        gm = F.max_pool3d(gm, kernel_size=(3, 2 * self.rim + 1, 2 * self.rim + 1), stride=1, padding=(1, self.rim, self.rim))
        gm = gm.flatten(2)
        fg = (1.0 - rp[:, 0]).flatten(1).unsqueeze(1)  # B, 1, N
        return torch.where(gm.sum(-1, keepdim=True) < 1.0, fg.expand_as(gm), gm)  # empty region: whole knee

    def forward(self, x: dict[str, torch.Tensor], regions_onehot: torch.Tensor | None = None, return_maps: bool = False):
        """x: a batch from :func:`kneemoaks_ai.data.pack`. regions_onehot: (B, n_seg, D', h, w) true regions to pool over."""
        f, seg_logits, series_w = self._features(x)
        probs = seg_logits.float().softmax(1)
        rp = regions_onehot if regions_onehot is not None else probs.detach()
        gm = self.region_cells(rp)
        B = f.shape[0]
        fg = (1.0 - rp[:, 0]).flatten(1).unsqueeze(1)  # B, 1, N
        fg = torch.where(fg.sum(-1, keepdim=True) < 1.0, torch.ones_like(fg), fg)

        e = self.proj(f).float()
        Dp, h, w = e.shape[-3:]
        E = e.flatten(2)  # B, Emb, N
        roi = gm[:, self.target_group]  # B, T, N
        att_logits = torch.einsum("te,ben->btn", self.query, E) / math.sqrt(E.shape[1])
        att = (att_logits + torch.log(roi.clamp_min(1e-4))).softmax(-1)
        pooled = torch.einsum("btn,ben->bte", att, E)
        peak = self._region_max(E, gm)[:, self.target_group]  # B, T, Emb
        glob = (E * fg).sum(-1) / fg.sum(-1).clamp_min(1.0)
        logits = (
            torch.einsum("tke,bte->btk", self.W, pooled)
            + torch.einsum("tke,bte->btk", self.M, peak)
            + torch.einsum("tke,be->btk", self.G, glob)
            + self.b
        )
        logits = logits.masked_fill(~self.valid, -1e4)
        out = {"logits": logits, "seg_logits": seg_logits}
        if return_maps:
            out["attention"] = att.view(B, -1, Dp, h, w)
            out["seg_probs"] = probs
            out["series_weights"] = series_w.float()
            out["evidence"] = self._evidence(logits, att, E, gm).view(B, -1, Dp, h, w)
        return out

    def _evidence(self, logits, att, E, gm) -> torch.Tensor:
        """Per target and location, how much that location added to the likeliest abnormal grade's logit over
        the normal grade's (B, T, N). An exact split of the two location-dependent terms of the logit: the
        attention-pooled term (each cell's weight times its score) and the region-maximum term (each channel's
        score goes to the cell that held the maximum)."""
        B, T, K = logits.shape
        k = 1 + logits[..., 1:].float().masked_fill(~self.valid[:, 1:], -1e9).argmax(-1)  # B, T
        dW = self.W[torch.arange(T)[None], k] - self.W[:, 0][None]  # B, T, Emb
        dM = self.M[torch.arange(T)[None], k] - self.M[:, 0][None]
        pooled = att * torch.einsum("bte,ben->btn", dW, E)
        ev = pooled.clone()
        for g in range(gm.shape[1]):
            ts = torch.nonzero(self.target_group == g).flatten()
            if len(ts) == 0:
                continue
            pen = E + torch.log(gm[:, g : g + 1].clamp_min(1e-4)) * 10.0  # exactly what _region_max takes the max of
            vals, idx = pen.max(-1)  # B, Emb: each channel's maximum and the cell that holds it
            contrib = dM[:, ts] * vals.unsqueeze(1)  # B, t, Emb
            part = ev[:, ts]  # advanced indexing copies: add into the copy, then write it back
            part.scatter_add_(2, idx.unsqueeze(1).expand(-1, len(ts), -1), contrib)
            ev[:, ts] = part
        return ev


# ---------------------------------------------------------------- checkpoints


def save_checkpoint(path: Path, model: KneeMoaksNet, cfg: Config, targets: list[Target], extra: dict | None = None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "config": cfg.to_dict(),
            "targets": [t.to_dict() for t in targets],
            "extra": extra or {},
            "format": 1,
        },
        path,
    )


def load_checkpoint(path: Path, device="cpu") -> tuple[KneeMoaksNet, Config, list[Target], dict]:
    ck = torch.load(str(path), map_location=device, weights_only=False)
    cfg = Config(**ck["config"])
    cfg.pretrained = False  # the weights come from the checkpoint
    targets = [Target.from_dict(d) for d in ck["targets"]]
    model = KneeMoaksNet(cfg, targets)
    missing, unexpected = model.load_state_dict(ck["state_dict"], strict=False)
    new_parts = ("series_emb", "gate")  # added with multi-scan input; older one-scan checkpoints lack them
    if unexpected or any(not k.startswith(new_parts) for k in missing):
        raise RuntimeError(f"checkpoint does not match the model: missing {missing}, unexpected {unexpected}")
    model.to(device).eval()
    return model, cfg, targets, ck.get("extra", {})
