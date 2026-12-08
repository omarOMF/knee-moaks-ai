"""The model's maps: the evidence map is an exact split of the location-dependent part of a grade's score."""

import torch

from kneemoaks_ai.config import Config
from kneemoaks_ai.labels import Target
from kneemoaks_ai.model import KneeMoaksNet


def _targets():
    return [
        Target(name="femur_medial_central_BML/Size", region_key="femur_medial_central_BML", field="Size_of_BML_(including_cyst)",
               n_classes=4, counts=[30, 10, 6, 4], modeled=True, roi=("medial_central_femur",), category="BML",
               structure="femur", label="BML size"),
        Target(name="effusion-synovitis/grade", region_key="effusion-synovitis", field="grade", n_classes=4,
               counts=[20, 12, 8, 4], modeled=True, roi=("effusion",), category="Synovitis", structure="WHOLE",
               label="Effusion"),
    ]


def test_evidence_sums_to_the_location_terms_and_missing_scans_are_skipped():
    torch.manual_seed(0)
    cfg = Config(spacing_mm=1.4, shape=[16, 32, 32], backbone="resnet18", pretrained=False, width=32, embed=48,
                 series=["sag_fs", "cor", "sag_3d"])
    m = KneeMoaksNet(cfg, _targets()).eval()
    with torch.no_grad():
        for p in (m.W, m.M, m.G, m.query):
            p.normal_(0, 0.5)
        x = torch.randint(0, 255, (2, 3, 16, 32, 32), dtype=torch.uint8)
        pres = torch.tensor([[1, 0, 1], [1, 0, 0]], dtype=torch.bool)
        out = m(x, pres, return_maps=True)
        f, seg, _ = m._features(x, pres)
        rp = seg.float().softmax(1)
        # recompute the logit pieces as forward does
        import torch.nn.functional as F
        gm = torch.einsum("gc,bcdhw->bgdhw", m.group_classes, rp)
        gm = F.max_pool3d(gm, kernel_size=(3, 5, 5), stride=1, padding=(1, 2, 2)).flatten(2)
        fg = (1.0 - rp[:, 0]).flatten(1).unsqueeze(1)
        gm = torch.where(gm.sum(-1, keepdim=True) < 1.0, fg.expand_as(gm), gm)
        E = m.proj(f).float().flatten(2)
        glob = (E * fg).sum(-1) / fg.sum(-1).clamp_min(1.0)
    lg = out["logits"]
    k = 1 + lg[..., 1:].argmax(-1)
    for b in range(2):
        for t in range(2):
            kk = int(k[b, t])
            diff = lg[b, t, kk] - lg[b, t, 0]
            rest = (m.G[t, kk] - m.G[t, 0]) @ glob[b] + (m.b[t, kk] - m.b[t, 0])
            assert torch.allclose(out["evidence"][b, t].sum(), diff - rest, atol=1e-3)
    sw = out["series_weights"]
    assert torch.allclose(sw[:, 1], torch.zeros_like(sw[:, 1]))  # coronal absent in both knees
    assert torch.allclose(sw[1, 0], torch.ones_like(sw[1, 0]))  # second knee: only the fat-suppressed scan
    assert torch.allclose(sw.sum(1), torch.ones_like(sw.sum(1)))
