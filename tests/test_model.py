"""The model: exact evidence maps, looking features up at the right place, missing scans, and memory-light pooling."""

import numpy as np
import torch
import torch.nn.functional as F

from kneemoaks_ai.config import Config
from kneemoaks_ai.data import pack
from kneemoaks_ai.imaging import Scan
from kneemoaks_ai.labels import Target
from kneemoaks_ai.metrics import prevalence_thresholds
from kneemoaks_ai.model import KneeMoaksNet
from kneemoaks_ai.regions import SEG_INDEX, roi_of, split_meniscus
from kneemoaks_ai.train import grading_loss


def _targets():
    return [
        Target(name="femur_medial_central_BML/Size", region_key="femur_medial_central_BML", field="Size_of_BML_(including_cyst)",
               n_classes=4, counts=[30, 10, 6, 4], modeled=True, roi=("medial_central_femur",), category="BML",
               structure="femur", label="BML size"),
        Target(name="effusion-synovitis/grade", region_key="effusion-synovitis", field="grade", n_classes=4,
               counts=[20, 12, 8, 4], modeled=True, roi=("effusion",), category="Synovitis", structure="WHOLE",
               label="Effusion"),
    ]


def _cfg():
    return Config(spacing_mm=1.0, shape=[16, 64, 64], pixel_mm=1.0, image_size=64, backbone="resnet18", pretrained=False,
                  width=32, embed=48, series=["sag_fs", "cor", "sag_3d"])


def _sag(n=16, step=1.0):
    m = np.eye(4)
    m[0, 0] = 1 / step
    return Scan(np.random.randint(0, 255, (int(n / step), 64, 64), np.uint8), m, step)


def test_evidence_sums_to_the_location_terms_and_missing_scans_are_skipped():
    torch.manual_seed(0)
    m = KneeMoaksNet(_cfg(), _targets()).eval()
    with torch.no_grad():
        for p in (m.W, m.M, m.G, m.query):
            p.normal_(0, 0.5)
        x = pack([[_sag(), None, _sag()], [_sag(), None, None]], m.cfg)
        out = m(x, return_maps=True)
        f, seg, _ = m._features(x)
        rp = seg.float().softmax(1)
        gm = m.region_cells(rp)
        fg = (1.0 - rp[:, 0]).flatten(1).unsqueeze(1)
        E = m.proj(f).float().flatten(2)
        glob = (E * fg).sum(-1) / fg.sum(-1).clamp_min(1.0)
        # the memory-light region maximum equals the plain one
        plain = torch.stack([(E + torch.log(gm[:, g : g + 1].clamp_min(1e-4)) * 10.0).amax(-1) for g in range(gm.shape[1])], 1)
        assert torch.allclose(m._region_max(E, gm), plain)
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
    assert torch.allclose(sw[1, 0], torch.ones_like(sw[1, 0]))  # second knee: only the fat-sat scan
    assert torch.allclose(sw.sum(1), torch.ones_like(sw.sum(1)))


def test_features_are_looked_up_at_the_same_point_of_the_knee():
    """A feature map that holds its own grid position must come back as the position of the cell that asked for it,
    for a sagittal scan with thick slices and for a coronal one."""
    m = KneeMoaksNet(_cfg(), _targets())
    red = 4
    sag = np.diag([1 / 3.0, 1.0, 1.0, 1.0])  # 3 mm slices
    cor = np.array([[0, 0, 1 / 3.0, 0], [0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 1.0]])  # slices along the grid's last axis
    pts = m._points(m.cfg.cell, m.cfg.slice_stride, "cpu")
    for a, size in ((sag, (6, 64, 64)), (cor, (22, 64, 16))):
        inv = torch.tensor(np.linalg.inv(a), dtype=torch.float32)
        n, h, w = size[0], size[1] // red, size[2] // red
        ijk = torch.stack(torch.meshgrid(torch.arange(n), torch.arange(h) * red, torch.arange(w) * red, indexing="ij"), -1).float()
        pos = torch.cat([ijk, torch.ones_like(ijk[..., :1])], -1) @ inv.T
        f = pos[..., :3].permute(0, 3, 1, 2)
        with torch.autocast("cpu", dtype=torch.bfloat16):  # as in training: positions must not be rounded
            v, inside = m._look_up(f, pts, torch.tensor(a), torch.tensor(size).float(), 1, red)
        got, want = v.permute(0, 2, 3, 1), pts[..., :3]
        q = pts @ torch.tensor(a).float().T
        core = ((q[..., :3] >= 0) & (q[..., :3] <= torch.tensor([n - 1, (h - 1) * red, (w - 1) * red]))).all(-1)
        assert core.float().mean() > 0.5 and inside[core].all()
        assert torch.allclose(got[core], want[core], atol=1e-3)


def test_a_far_miss_costs_more_than_a_near_one():
    y = torch.tensor([[3]])
    w = torch.ones(1, 4)
    near, far = torch.tensor([[[0.0, 0, 5, 0]]]), torch.tensor([[[5.0, 0, 0, 0]]])
    on = torch.tensor([True])
    assert torch.isclose(grading_loss(near, y, w, 0.0), grading_loss(far, y, w, 0.0))
    assert grading_loss(far, y, w, 0.0, on, 1.0) > grading_loss(near, y, w, 0.0, on, 1.0) + 1
    assert torch.isclose(grading_loss(far, y, w, 0.0, ~on, 1.0), grading_loss(far, y, w, 0.0))


def test_cutoffs_call_a_finding_as_often_as_the_readers():
    p = np.random.default_rng(0).uniform(0, 1, 100)
    probs = np.zeros((100, 2, 4))
    probs[:, :, 0] = 1 - p[:, None]
    thr = prevalence_thresholds(_targets(), probs)
    assert (p >= thr["femur_medial_central_BML/Size"]).sum() == 40  # 20 of 50 abnormal in training


def test_meniscal_horns():
    assert roi_of("medial_meniscus_anterior_morphology") == ("medial_meniscus_anterior",)
    assert roi_of("medial_meniscus_body_morphology") == ("medial_meniscus",)
    assert roi_of("lateral_meniscus_posterior_morphology") == ("lateral_meniscus_posterior",)
    assert len(roi_of("medial_meniscus_medial_extrusion")) == 3
    body, ant, post = (SEG_INDEX[f"medial_meniscus{x}"] for x in ("", "_anterior", "_posterior"))
    seg = np.zeros((4, 4, 40), np.uint8)
    seg[1:3, 1:3, 5:35] = body
    assert split_meniscus(seg) == {"medial": "thirds"}
    assert [int(np.unique(seg[1, 1, a:b])[0]) for a, b in ((5, 14), (16, 24), (27, 35))] == [ant, body, post]
    before = seg.copy()
    assert split_meniscus(seg) == {"medial": "mask"} and (seg == before).all()


def test_leaving_out_a_small_region_costs_as_much_as_a_large_one():
    """Cross-entropy alone hardly notices a missing ACL; the overlap term does."""
    from kneemoaks_ai.regions import SEG_CLASSES
    from kneemoaks_ai.train import Overlap, region_loss

    n, acl = len(SEG_CLASSES), SEG_INDEX["acl"]
    seg = torch.zeros(1, 20, 60, 60, dtype=torch.long)
    seg[:, 2:18, 5:25] = SEG_INDEX["medial_central_femur"]
    seg[:, 9:11, 30:34, 30:33] = acl  # 24 of 72,000 cells
    good = torch.nn.functional.one_hot(seg, n).movedim(-1, 1).float() * 8
    missed = seg.clone()
    missed[seg == acl] = 0
    miss = torch.nn.functional.one_hot(missed, n).movedim(-1, 1).float() * 8
    assert region_loss(miss, seg, 0.0, 0.0) - region_loss(good, seg, 0.0, 0.0) < 0.01
    assert region_loss(miss, seg, 1.0) - region_loss(good, seg, 1.0) > 0.3
    ov = Overlap(n, "cpu")
    ov.add(miss, seg)
    assert ov.dice()["acl"] == 0 and ov.dice()["medial_central_femur"] == 1 and ov.groups()["ACL"] == 0


def test_soft_tissue_counts_more_and_heat_is_faint_when_not_abnormal():
    from types import SimpleNamespace

    from kneemoaks_ai.predict import heat_for_display
    from kneemoaks_ai.train import class_weights, grading_loss

    ts = [SimpleNamespace(name=n, category=n, n_classes=2, counts=[5, 5]) for n in ("BML", "Meniscus")]
    w = class_weights(ts, "cpu", 0.0, {"Meniscus": 4})
    assert torch.allclose(w, torch.tensor([[1.0, 1.0], [4.0, 4.0]]))
    logits, y = torch.tensor([[[2.0, 0.0], [0.0, 2.0]]]), torch.zeros(1, 2, dtype=torch.long)
    each = -logits.log_softmax(-1)[0, :, 0]
    assert torch.allclose(grading_loss(logits, y, w, 0.0), (each[0] + 4 * each[1]) / 5)

    ev = torch.zeros(2, 8, 8, 8)
    ev[:, 4, 4, 4] = 1.0
    heat = heat_for_display(ev, ts, np.array([[0.95, 0.05], [0.2, 0.8]]), {"BML": 0.5, "Meniscus": 0.5})
    assert heat[1].max() == 1.0 and abs(float(heat[0].max()) - 0.1) < 1e-5
    assert int(heat[1].argmax()) == int(ev[1].argmax()) and (heat[1] > 0.3).sum() > 1


def test_only_soft_tissue_findings_color_their_whole_part():
    from types import SimpleNamespace

    from kneemoaks_ai.report import fill_of, part_center

    horn = SEG_INDEX["medial_meniscus_posterior"]
    seg = np.zeros((10, 10, 10), np.uint8)
    seg[2:5, 3:6, 4:7] = horn
    tear = SimpleNamespace(region_key="medial_meniscus_posterior_morphology", category="Meniscus", roi=("medial_meniscus_posterior",))
    bone = SimpleNamespace(region_key="femur_medial_central_BML", category="BML", roi=("medial_central_femur",))
    assert fill_of(tear, seg) == [horn] and part_center(seg, [horn]) == [3, 4, 5]
    assert fill_of(bone, seg) == [] and fill_of(tear, np.zeros_like(seg)) == []


def test_scoring_many_knees_does_not_keep_files_open():
    import os

    from torch.utils.data import DataLoader

    import kneemoaks_ai.train as T

    if not os.path.isdir("/proc/self/fd"):
        return

    class Many(torch.utils.data.Dataset):
        def __len__(self):
            return 120

        def __getitem__(self, i):
            return {"y": torch.zeros(4, dtype=torch.long), "idx": i, "scans": torch.zeros(1)}

    class Net(torch.nn.Module):
        seen = []

        def forward(self, x):
            self.seen.append(len(os.listdir("/proc/self/fd")))
            return {"logits": torch.zeros(len(x), 4, 2), "seg_logits": None}

    old, T.to_device = T.to_device, lambda x, d: x
    try:
        _, _, idx = T.predict_loader(Net(), DataLoader(Many(), batch_size=2, num_workers=2), torch.device("cpu"), False)
    finally:
        T.to_device = old
    assert list(idx) == list(range(120)) and Net.seen[-1] - Net.seen[9] < 20
