"""KneeMoaksNet: segment the knee's MOAKS regions, then grade each item inside its region.

Architecture
------------
* 2.5D encoder: every ``slice_stride``-th sagittal slice is read with its two neighbours as a
  3-channel image by an ImageNet CNN (timm). Features at stride 8 and 16 are fused (FPN-style)
  and the slice maps stacked into a feature volume; a small 3-D block mixes neighbouring slices.
* Several scans per knee (fat-suppressed sagittal, coronal, DESS; see series.py), already on one grid:
  the same encoder reads each, a learned embedding tells it which scan it is, and at every location a
  gate weighs the scans (softmax over the scans present), so a missing scan is simply left out. The
  gate weights are reported: they show which scan a finding was read from.
* The volume is brought back to stride 4 with the encoder's stride-4 features, so a cell is 4
  voxels (2.8 mm at 0.7 mm): fine enough to tell a subchondral lesion from the cartilage above it.
* Segmentation head (stride 4): the region classes in :data:`regions.SEG_CLASSES`, trained on
  3DReasonKnee's masks; at prediction it tells each MOAKS item where to look.
* Region-restricted attention pooling: every MOAKS target has a learned query; it attends over
  the cells of its region (dilated by two cells in-plane) and the attended embedding is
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
            w = gm[:, g : g + 1]  # B, 1, N
            out.append((E + torch.log(w.clamp_min(1e-4)) * 10.0).amax(-1))
        return torch.stack(out, 1)

    def feature_shape(self, D: int, H: int, W: int) -> tuple[int, int, int]:
        return (math.ceil(D / self.stride), H // 8, W // 8)

    @staticmethod
    def _fuse(f: torch.Tensor, gate: nn.Module, emb: torch.Tensor, pres: torch.Tensor):
        """f: (B, S, D', C, h, w) per-scan features -> (B, D', C, h, w) and the weights (B, S, D', h, w)."""
        B, S, Dp, C, h, w = f.shape
        f = f + emb.view(1, S, 1, C, 1, 1)
        g = gate(f.flatten(0, 2)).view(B, S, Dp, 1, h, w).float()
        g = g.masked_fill(~pres.view(B, S, 1, 1, 1, 1), -1e4)
        wts = g.softmax(1).to(f.dtype)
        return (wts * f).sum(1), wts.squeeze(3)

    def _features(self, x: torch.Tensor, present: torch.Tensor):
        """Fine features (B, C/2, D', H/4, W/4), segmentation logits (B, n_seg, D', H/4, W/4) and the
        per-scan weights at stride 8 (B, S, D', H/8, W/8)."""
        B, S, D, H, W = x.shape
        keep = torch.nonzero(present.any(0)).flatten()  # scans present in at least one knee of the batch
        xk, pk = x[:, keep], present[:, keep]
        Sk = len(keep)
        xk = (xk.float() / 255.0 - 0.45) / 0.25
        centres = torch.arange(0, D, self.stride, device=x.device)
        idx = torch.stack([centres - 1, centres, centres + 1], 1).clamp(0, D - 1)
        xs = xk[:, :, idx]  # B, S', D', 3, H, W
        Dp = xs.shape[2]
        f4, f8, f16 = self.encoder(xs.flatten(0, 2))
        f = self.lat8(f8) + F.interpolate(self.lat16(f16), size=f8.shape[-2:], mode="bilinear", align_corners=False)
        h, w = f.shape[-2:]
        f, w8 = self._fuse(f.view(B, Sk, Dp, -1, h, w), self.gate8, self.series_emb8[keep], pk)
        f = f.permute(0, 2, 1, 3, 4).contiguous()  # B, C, D', h, w
        f = f + self.mix(f)
        fm = f.permute(0, 2, 1, 3, 4).flatten(0, 1)
        l4 = self.lat4(f4)
        l4, _ = self._fuse(l4.view(B, Sk, Dp, *l4.shape[1:]), self.gate4, self.series_emb4[keep], pk)
        l4 = l4.flatten(0, 1)
        s4 = torch.cat([F.interpolate(fm, size=l4.shape[-2:], mode="bilinear", align_corners=False), l4], 1)
        u = self.seg_up(s4)
        seg = self.seg_head(u)
        seg = seg.view(B, Dp, -1, *seg.shape[-2:]).permute(0, 2, 1, 3, 4)
        u = u.view(B, Dp, -1, *u.shape[-2:]).permute(0, 2, 1, 3, 4)
        weights = torch.zeros(B, S, Dp, h, w, device=x.device, dtype=w8.dtype)
        weights[:, keep] = w8
        return u, seg, weights

    def forward(self, x: torch.Tensor, present: torch.Tensor | None = None, regions_onehot: torch.Tensor | None = None,
                return_maps: bool = False):
        """x: (B, S, D, H, W) uint8 scans on one grid (or (B, D, H, W) for one scan); present: (B, S) bool.
        regions_onehot: (B, n_seg, D', H/4, W/4) true regions to pool over."""
        if x.dim() == 4:
            x = x.unsqueeze(1)
        if present is None:
            present = torch.ones(x.shape[:2], dtype=torch.bool, device=x.device)
        present = present.to(x.device).bool()
        f, seg_logits, series_w = self._features(x, present)
        probs = seg_logits.float().softmax(1)
        rp = regions_onehot if regions_onehot is not None else probs.detach()

        gm = torch.einsum("gc,bcdhw->bgdhw", self.group_classes, rp)
        gm = F.max_pool3d(gm, kernel_size=(3, 5, 5), stride=1, padding=(1, 2, 2))  # take in the region's rim
        B = f.shape[0]
        gm = gm.flatten(2)  # B, G, N
        fg = (1.0 - rp[:, 0]).flatten(1).unsqueeze(1)  # B, 1, N
        fg = torch.where(fg.sum(-1, keepdim=True) < 1.0, torch.ones_like(fg), fg)
        gm = torch.where(gm.sum(-1, keepdim=True) < 1.0, fg.expand_as(gm), gm)  # empty region: whole knee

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
