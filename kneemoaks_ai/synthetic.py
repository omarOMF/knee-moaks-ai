"""Synthetic knees in the exact on-disk formats of OAI and 3DReasonKnee.

Used to test the whole pipeline (DICOM conversion, masks, labels, training, evaluation,
prediction, report) without real data. The "knees" are simple geometric phantoms: a femur with
condyles, a tibia, a patella, cartilage, menisci, cruciates, a patellar tendon, Hoffa's fat pad
and a suprapatellar recess. Findings are drawn into them with a size that follows their grade:
bone marrow lesions, cartilage loss, osteophytes, effusion, Hoffa signal, ACL tears, meniscal
signal, popliteal cysts. One target, pes anserine bursitis, is labelled at random with nothing
drawn, as a check that the model doesn't learn what isn't there (its AUC should stay near 0.5).

Each knee is written as three OAI-style series of the same session: a sagittal 3D DESS, a sagittal
fat-suppressed intermediate-weighted TSE (thicker slices) and a coronal intermediate-weighted TSE. The
contrasts follow the real ones in the ways that matter here: bone marrow lesions are bright on the
fat-suppressed scan and faint on DESS, marrow fat is dark on the fat-suppressed scan and bright on the
coronal one. The knee moves a little between series, as patients do, so the scans must be registered;
the region mask is drawn on the DESS grid, as 3DReasonKnee's masks are.

Nothing here resembles real anatomy closely enough for a model trained on it to be used on
real scans.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
from scipy import ndimage

from . import regions

L = regions.LABEL_ID

BML_FIELDS = ("Size_of_BML_(including_cyst)", "Number_of_BML_within_subregion", "%_of_lesion_that_is_BML_(excluding_cyst)")
FEMUR_PARTS = ("trochlea", "central", "posterior")
TIBIA_PARTS = ("anterior", "central", "posterior")


class Phantom:
    def __init__(self, rng: np.random.Generator, D=48, H=96, W=96):
        self.rng = rng
        self.D, self.H, self.W = D, H, W
        u, v, s = np.meshgrid(
            np.linspace(0, 1, D), np.linspace(0, 1, H), np.linspace(0, 1, W), indexing="ij"
        )
        self.u, self.v, self.s = u, v, s  # u: medial->lateral, v: superior->inferior, s: anterior->posterior
        self.lab = np.zeros((D, H, W), np.uint8)
        self.img = np.zeros((D, H, W), np.float32)  # DESS
        self.fs = np.zeros((D, H, W), np.float32)  # sagittal IW TSE, fat-suppressed
        self.iw = np.zeros((D, H, W), np.float32)  # coronal IW TSE, not fat-suppressed
        self.grades: dict[str, dict[str, int]] = {}
        # small per-knee jitter in position and size
        self.dv = rng.uniform(-0.03, 0.03)
        self.ds = rng.uniform(-0.03, 0.03)
        self.k = rng.uniform(0.93, 1.07)

    def paint(self, m, dess, fs, iw):
        """Set voxels ``m`` in the three contrasts (each a value or an array to take values from)."""
        for arr, v in ((self.img, dess), (self.fs, fs), (self.iw, iw)):
            arr[m] = v[m] if isinstance(v, np.ndarray) else v

    # ---- geometry helpers
    def ell(self, cu, cv, cs, ru, rv, rs):
        u, v, s = self.u, self.v - self.dv, self.s - self.ds
        return ((u - cu) / ru) ** 2 + ((v - cv) / (rv * self.k)) ** 2 + ((s - cs) / (rs * self.k)) ** 2 < 1

    def box(self, u0, u1, v0, v1, s0, s1):
        u, v, s = self.u, self.v - self.dv, self.s - self.ds
        return (u >= u0) & (u < u1) & (v >= v0) & (v < v1) & (s >= s0) & (s < s1)

    def segment(self, p0, p1, radius):
        """Voxels within radius (normalized units, in-plane) of the segment p0->p1 in (u,v,s)."""
        p0, p1 = np.array(p0), np.array(p1)
        P = np.stack([self.u, self.v - self.dv, self.s - self.ds], -1)
        d = p1 - p0
        t = np.clip(((P - p0) @ d) / (d @ d), 0, 1)
        closest = p0 + t[..., None] * d
        dist = np.linalg.norm((P - closest) * np.array([0.5, 1, 1]), axis=-1)
        return dist < radius

    def build(self):
        rng = self.rng
        lab, img = self.lab, self.img
        tex = ndimage.gaussian_filter(rng.normal(size=img.shape), 3).astype(np.float32) * 6
        self.img[:] = 0.33 + 0.05 * tex
        self.fs[:] = 0.24 + 0.04 * tex
        self.iw[:] = 0.40 + 0.05 * tex
        u, v, s = self.u, self.v - self.dv, self.s - self.ds
        side_m = u < 0.5

        femur = (self.ell(0.5, 0.36, 0.55, 0.47, 0.16, 0.27) | self.box(0.12, 0.88, 0.0, 0.36, 0.33, 0.77))
        notch = (u > 0.42) & (u < 0.58) & (v > 0.40) & (s > 0.45)
        femur &= ~notch & (u > 0.04) & (u < 0.96)
        tibia = self.box(0.05, 0.95, 0.565, 1.01, 0.30, 0.82)
        patella = self.ell(0.5, 0.30, 0.15, 0.25, 0.12, 0.06)

        # cartilage shells
        fcart = ndimage.binary_dilation(femur, iterations=2) & ~femur & (v > 0.24) & ~patella
        tcart = tibia & (v < 0.595)
        tibia_bone = tibia & ~tcart
        pcart = ndimage.binary_dilation(patella, iterations=2) & ~patella & (s > 0.15) & (s < 0.26)
        mtex = ndimage.gaussian_filter(rng.normal(size=img.shape), 2).astype(np.float32) * 5
        for m in (femur, tibia_bone, patella):
            self.paint(m, 0.46 + 0.04 * mtex, 0.12 + 0.03 * mtex, 0.80 + 0.04 * mtex)
        for m in (fcart, tcart, pcart):
            self.paint(m, 0.86, 0.50, 0.55)

        # subregion labels
        part_f = np.where(s < 0.40, 0, np.where(s < 0.62, 1, 2))
        fem_lab = {("medial", 0): "medial_trochlea_femur", ("lateral", 0): "lateral_trochlea_femur",
                   ("medial", 1): "medial_central_femur", ("lateral", 1): "lateral_central_femur",
                   ("medial", 2): "medial_posterior_femur", ("lateral", 2): "lateral_posterior_femur"}
        fem_region = (femur | fcart) & (v > 0.18)
        for (sd, p), name in fem_lab.items():
            sel = fem_region & (part_f == p) & (side_m if sd == "medial" else ~side_m)
            lab[sel] = L[name]
        pr = patella | pcart
        lab[pr & side_m] = L["patella_medial"]
        lab[pr & ~side_m] = L["patella_lateral"]
        part_t = np.where(s < 0.47, "anterior", np.where(s < 0.65, "central", "posterior"))
        tib_region = tibia_bone & (v < 0.80)
        for p in TIBIA_PARTS:
            lab[tib_region & (part_t == p) & (u < 0.45)] = L[f"tibia_medial_{p}"]
            lab[tib_region & (part_t == p) & (u > 0.55)] = L[f"tibia_lateral_{p}"]
        lab[tib_region & (u >= 0.45) & (u <= 0.55)] = L["tibia_subspinous"]
        lab[tcart] = L["tibia_cartilage"]

        # menisci, cruciates, tendon, fat pad
        joint = (v > 0.53) & (v < 0.565)
        horn_a = joint & (s > 0.30) & (s < 0.40)
        horn_p = joint & (s > 0.70) & (s < 0.81)
        body_m = joint & (u < 0.13) & (s >= 0.40) & (s <= 0.70)
        body_l = joint & (u > 0.87) & (s >= 0.40) & (s <= 0.70)
        mm = ((horn_a | horn_p) & (u < 0.45) & (u > 0.05)) | body_m
        lm = ((horn_a | horn_p) & (u > 0.55) & (u < 0.95)) | body_l
        self.horns = {
            ("medial", "anterior"): horn_a & (u < 0.45), ("medial", "posterior"): horn_p & (u < 0.45),
            ("medial", "body"): body_m, ("lateral", "anterior"): horn_a & (u > 0.55),
            ("lateral", "posterior"): horn_p & (u > 0.55), ("lateral", "body"): body_l,
        }
        self.paint(mm | lm, 0.07, 0.05, 0.06)
        lab[mm] = L["medial_meniscus"]
        lab[lm] = L["lateral_meniscus"]
        acl = self.segment((0.5, 0.58, 0.46), (0.53, 0.42, 0.66), 0.018) & (u > 0.44) & (u < 0.56)
        pcl = self.segment((0.5, 0.64, 0.74), (0.47, 0.41, 0.50), 0.02) & (u > 0.43) & (u < 0.57)
        tendon = self.segment((0.5, 0.43, 0.15), (0.5, 0.67, 0.27), 0.02) & (u > 0.33) & (u < 0.67)
        hoffa = self.box(0.22, 0.78, 0.44, 0.58, 0.19, 0.33) & ~tendon & ~femur & ~tibia & ~fcart
        self.paint(hoffa, 0.56, 0.12, 0.85)
        self.paint(acl | pcl | tendon, 0.08, 0.06, 0.08)
        lab[hoffa] = L["hoffa-synovitis"]
        lab[acl] = L["acl"]
        lab[pcl] = L["pcl"]
        lab[tendon] = L["patellar_tendon"]
        self.parts = dict(femur=femur, tibia=tibia_bone, patella=patella, fcart=fcart, tcart=tcart, pcart=pcart,
                          mm=mm, lm=lm, acl=acl, hoffa=hoffa, tendon=tendon)
        self._findings()
        for name in ("img", "fs", "iw"):
            a = getattr(self, name)
            noise = rng.normal(0, 0.035, a.shape).astype(np.float32)
            setattr(self, name, np.clip(np.abs(a + noise), 0, 1.2))
        return self

    # ---- findings
    def _grade(self, p):
        return int(self.rng.choice(len(p), p=p))

    def _blob(self, mask_region, centre_bias, radius_vox):
        """A sphere inside mask_region, centred at the region voxel closest to a biased point."""
        idx = np.argwhere(mask_region)
        if len(idx) == 0:
            return np.zeros_like(mask_region)
        scores = (idx * np.array(centre_bias[0])).sum(1)  # high score = near the joint surface
        c = idx[np.argsort(-scores)[int(len(idx) * self.rng.uniform(0.02, 0.15))]]
        zz, yy, xx = np.ogrid[: self.D, : self.H, : self.W]
        sphere = ((zz - c[0]) * 2.0) ** 2 + (yy - c[1]) ** 2 + (xx - c[2]) ** 2 < radius_vox**2
        return sphere & mask_region

    def _findings(self):
        rng, img, lab, P = self.rng, self.img, self.lab, self.parts
        g = self.grades
        u = self.u
        side_m = u < 0.5
        # BMLs: bright marrow near the joint surface
        bml_sites = {f"femur_{sd}_{p}": (L[f"{sd}_{p}_femur"], (0, 1, 0)) for sd in ("medial", "lateral") for p in FEMUR_PARTS}
        bml_sites |= {f"tibia_{sd}_{p}": (L[f"tibia_{sd}_{p}"], (0, -1, 0)) for sd in ("medial", "lateral") for p in TIBIA_PARTS}
        bml_sites |= {"tibia_subspinous": (L["tibia_subspinous"], (0, -1, 0)),
                      "patella_medial": (L["patella_medial"], (0, 0, 1)), "patella_lateral": (L["patella_lateral"], (0, 0, 1))}
        bone = P["femur"] | P["tibia"] | P["patella"]
        for key, (region_label, bias) in bml_sites.items():
            size = self._grade([0.64, 0.2, 0.11, 0.05])
            fields = {BML_FIELDS[0]: size, BML_FIELDS[1]: 0, BML_FIELDS[2]: 0}
            if size:
                region = (lab == region_label) & bone
                blob = self._blob(region, (bias,), {1: 3.4, 2: 5.2, 3: 7.4}[size])
                r = 0.05 * rng.random()
                self.paint(blob, 0.53 + r, 0.86 + r, 0.48)  # faint on DESS, bright when fat is suppressed
                lesion = L.get(f"{key}_bml")
                if lesion is not None:
                    lab[blob] = lesion
                fields[BML_FIELDS[1]] = 1
                fields[BML_FIELDS[2]] = size  # drawn lesions are all BML, no cyst
            g[f"{key}_BML"] = fields
        # cartilage loss: dark gaps in the cartilage of the subregion
        cart = P["fcart"] | P["tcart"] | P["pcart"]
        cart_sites = {f"femur_{sd}_{p}": L[f"{sd}_{p}_femur"] for sd in ("medial", "lateral") for p in FEMUR_PARTS}
        cart_sites |= {f"tibia_{sd}_{p}": L[f"tibia_{sd}_{p}"] for sd in ("medial", "lateral") for p in TIBIA_PARTS}
        cart_sites |= {"patella_medial": L["patella_medial"], "patella_lateral": L["patella_lateral"]}
        for key, region_label in cart_sites.items():
            size = self._grade([0.58, 0.22, 0.13, 0.07])
            depth = int(rng.integers(0, size + 1)) if size else 0
            if size:
                if key.startswith("tibia"):
                    side = u < 0.45 if "medial" in key else u > 0.55
                    part = key.split("_")[-1]
                    s = self.s - self.ds
                    ps = {"anterior": s < 0.47, "central": (s >= 0.47) & (s < 0.65), "posterior": s >= 0.65}[part]
                    region = P["tcart"] & side & ps
                else:
                    region = cart & (lab == region_label)
                frac = {1: 0.18, 2: 0.45, 3: 0.85}[size]
                idx = np.argwhere(region)
                if len(idx):
                    c = idx[rng.integers(len(idx))]
                    dist = np.abs(idx - c) * np.array([2.0, 1, 1])
                    order = np.argsort(dist.sum(1))[: max(1, int(len(idx) * frac))]
                    sel = np.zeros_like(region)
                    sel[tuple(idx[order].T)] = True
                    self.paint(sel, 0.22 if depth else 0.55, 0.88 if depth else 0.68, 0.75 if depth else 0.62)
                    lesion = L.get(f"{key}_cartilage_lesion")
                    if lesion is not None:
                        lab[sel] = lesion
            g[f"{key}_cartilage_lesion"] = {"size": size, "depth": depth}
        # osteophytes: bony bumps at the joint margins
        ost_sites = {
            "patella_superior": (0.5, 0.17, 0.15), "patella_inferior": (0.5, 0.43, 0.15),
            "patella_medial": (0.24, 0.30, 0.15), "patella_lateral": (0.76, 0.30, 0.15),
            "femur_medial_anterior": (0.14, 0.30, 0.30), "femur_lateral_anterior": (0.86, 0.30, 0.30),
            "femur_medial_central": (0.04, 0.42, 0.52), "femur_lateral_central": (0.96, 0.42, 0.52),
            "femur_medial_posterior": (0.12, 0.40, 0.83), "femur_lateral_posterior": (0.88, 0.40, 0.83),
            "tibia_medial": (0.05, 0.60, 0.55), "tibia_lateral": (0.95, 0.60, 0.55),
        }
        for key, (cu, cv, cs) in ost_sites.items():
            grade = self._grade([0.52, 0.27, 0.14, 0.07])
            if grade:
                r = {1: 0.035, 2: 0.06, 3: 0.09}[grade]
                bump = self.ell(cu, cv, cs, r * 1.6, r, r)
                self.paint(bump, 0.46, 0.12, 0.80)
                self.paint(ndimage.binary_dilation(bump) & ~bump, 0.12, 0.05, 0.10)
                lesion = L.get(f"{key}_osteophyte")
                if lesion is not None:
                    lab[bump] = lesion
            g[f"{key}_osteophyte"] = {"grade": grade}
        # effusion: suprapatellar fluid, thicker with grade
        eff = self._grade([0.4, 0.3, 0.2, 0.1])
        if eff:
            thick = {1: 0.025, 2: 0.05, 3: 0.085}[eff]
            pouch = self.box(0.25, 0.75, 0.06, 0.28, 0.20, 0.20 + thick) & ~P["femur"] & ~P["patella"]
            self.paint(pouch, 1.0, 1.0, 0.72)
            lab[pouch] = L["effusion-synovitis"]
        g["effusion-synovitis"] = {"grade": eff}
        hof = self._grade([0.5, 0.3, 0.15, 0.05])
        if hof:
            patch = P["hoffa"] & (ndimage.gaussian_filter(rng.random(img.shape), 2) > 0.5 - 0.02 * hof)
            self.paint(patch, 0.56 + 0.12 * hof, 0.22 + 0.18 * hof, 0.85 - 0.08 * hof)
        g["Hoffa-Synovitis"] = {"grade": hof}
        # ACL
        tear = int(rng.random() < 0.18)
        if tear:
            vv = self.v - self.dv
            gap = P["acl"] & (vv > 0.47) & (vv < 0.53)
            self.paint(gap, 0.75, 0.80, 0.60)
        g["ACL"] = {"Complete_Tear?": tear, "Associated_with_BML/cyst_at_site_of_insertion_or_origin?": 0, "ACL_Repair": 0}
        g["PCL"] = {"Complete_Tear?": 0, "Associated_with_BML/cyst_at_site_of_insertion_or_origin?": 0}
        pt = int(rng.random() < 0.2)
        if pt:
            self.paint(P["tendon"] & (rng.random(img.shape) < 0.6), 0.5, 0.5, 0.45)
        g["Patellar_Tendon"] = {"Signal_abnormality": pt}
        # menisci: intrasubstance signal / tear lines
        for (sd, horn), m in self.horns.items():
            code = int(rng.choice([0, 1, 3, 5], p=[0.68, 0.16, 0.11, 0.05]))
            if code:
                line = m & (np.abs((self.v - self.dv) - 0.548) < 0.006 + 0.002 * code)
                self.paint(line, 0.55 + 0.05 * code, 0.60 + 0.06 * code, 0.50 + 0.05 * code)
            g[f"{sd}_meniscus_{horn}_morphology"] = {"morphology": code}
        # periarticular: a popliteal cyst is drawn; pes anserine bursitis is random, nothing drawn
        cyst = int(rng.random() < 0.2)
        if cyst:
            c = self.ell(0.45, 0.50, 0.92, 0.12, 0.06, 0.04)
            self.paint(c, 1.0, 1.0, 0.72)
        g["popliteal_cyst_presence"] = {"grade": cyst}
        # the control: its own random stream, so nothing drawn above can predict it
        control = np.random.default_rng([int(rng.integers(2**31)), 7919])
        g["pes_anserine_bursitis_presence"] = {"grade": int(control.random() < 0.25)}
        g["ganglion_cyst_presence"] = {"grade": 0}


# ---------------------------------------------------------------- writing


def _write_dicom_series(folder: Path, vol_canon: np.ndarray, side: str, spacing: float, meta: dict, is_label=False,
                        description: str = "SAG_3D_DESS", plane: str = "sag", slice_spacing: float | None = None,
                        offset: float = 0.0):
    """Write a canonical (medial->lateral, sup->inf, ant->post) volume as a DICOM series.

    ``plane`` "sag": slices along the canonical first axis; "cor": along the last (anterior->posterior).
    ``slice_spacing`` and ``offset`` (mm, added to every slice position) describe thick slices made by
    averaging; the in-plane pixel spacing stays ``spacing``.
    """
    import pydicom
    from pydicom.dataset import FileDataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, MRImageStorage, generate_uid

    folder.mkdir(parents=True, exist_ok=True)
    D, H, W = vol_canon.shape
    step = slice_spacing or spacing
    # x runs towards the patient's left (LPS). Medial is towards the left for a right knee.
    lr = vol_canon[::-1] if side == "R" else vol_canon  # index along +x
    pix_all = lr.astype(np.uint16) if is_label else np.clip(lr * 1500, 0, 4000).astype(np.uint16)
    # the field of view in mm along each axis (thick-slice axes: n slices x step)
    ext_x = D * (step if plane == "sag" else spacing)
    ext_y = W * (step if plane == "cor" else spacing)
    x0 = -ext_x / 2 if side == "L" else 40.0
    y0, z0 = -ext_y / 2, H * spacing / 2
    if plane == "sag":
        n = D
        frames = [pix_all[k] for k in range(n)]  # rows: sup->inf, cols: ant->post
        iop = [0, 1, 0, 0, 0, -1]
        ipp = lambda k: [x0 + k * step + offset, y0, z0]  # noqa: E731
        rows, cols = H, W
    else:
        n = W
        frames = [pix_all[:, :, k].T for k in range(n)]  # rows: sup->inf, cols: +x
        iop = [1, 0, 0, 0, 0, -1]
        ipp = lambda k: [x0, y0 + k * step + offset, z0]  # noqa: E731
        rows, cols = H, D
    side_word = "RIGHT" if side == "R" else "LEFT"
    for k in range(n):
        fm = FileMetaDataset()
        fm.MediaStorageSOPClassUID = MRImageStorage
        sop = generate_uid()
        fm.MediaStorageSOPInstanceUID = sop
        fm.TransferSyntaxUID = ExplicitVRLittleEndian
        ds = FileDataset(str(folder / f"{k + 1:03d}"), {}, file_meta=fm, preamble=b"\0" * 128)
        ds.SOPClassUID = MRImageStorage
        ds.SOPInstanceUID = sop
        ds.Modality = "MR"
        ds.PatientID = meta["patient_id"]
        ds.PatientName = "SYNTHETIC^KNEE"
        ds.StudyDate = meta["date"]
        ds.StudyInstanceUID = meta["study_uid"]
        ds.SeriesInstanceUID = meta["series_uid"]
        ds.FrameOfReferenceUID = meta["for_uid"]
        ds.SeriesNumber = int(meta["series"]) % 100000
        ds.SeriesDescription = f"{description}_{side_word}"
        ds.Laterality = side
        ds.InstanceNumber = k + 1
        ds.ImageOrientationPatient = iop
        ds.ImagePositionPatient = ipp(k)
        ds.PixelSpacing = [spacing, spacing]
        ds.SliceThickness = step
        ds.SpacingBetweenSlices = step
        ds.Rows, ds.Columns = rows, cols
        ds.SamplesPerPixel = 1
        ds.PhotometricInterpretation = "MONOCHROME2"
        ds.BitsAllocated = 16
        ds.BitsStored = 16
        ds.HighBit = 15
        ds.PixelRepresentation = 0
        ds.PixelData = np.ascontiguousarray(frames[k]).tobytes()
        ds.save_as(str(folder / f"{k + 1:03d}"), enforce_file_format=True)


def _moved(vol: np.ndarray, rng: np.random.Generator, max_vox: float = 1.5, max_deg: float = 3.0) -> np.ndarray:
    """The knee shifted and turned a little, as between two sequences of one session."""
    out = ndimage.rotate(vol, rng.uniform(-max_deg, max_deg), axes=(1, 2), reshape=False, order=1, mode="nearest")
    return ndimage.shift(out, rng.uniform(-max_vox, max_vox, 3), order=1, mode="nearest")


def _thick(vol: np.ndarray, axis: int) -> np.ndarray:
    """Average neighbouring pairs of slices along ``axis`` (2x thicker slices)."""
    n = vol.shape[axis] // 2 * 2
    v = np.take(vol, range(n), axis=axis)
    shape = list(v.shape)
    shape[axis : axis + 1] = [n // 2, 2]
    return v.reshape(shape).mean(axis + 1)


def make_dataset(out: Path, n: int = 48, seed: int = 0, D=48, H=96, W=96, spacing=1.4, log=print) -> Path:
    """Write ``n`` synthetic knees. Returns the 3DReasonKnee-style ``data`` folder."""
    from pydicom.uid import generate_uid

    from .imaging import dicom_to_nifti

    out = Path(out)
    if out.exists():
        shutil.rmtree(out)
    data = out / "data"
    (data / "split_files").mkdir(parents=True)
    (data / "generate_data").mkdir(parents=True)
    (data / "masks").mkdir(parents=True)
    rng = np.random.default_rng(seed)
    n_test = max(2, n // 6)
    n_val = max(2, n // 6)
    split_rows = {"train": [], "val": [], "test": []}
    records = {"train": [], "val": [], "test": []}
    for i in range(n):
        split = "test" if i < n_test else "val" if i < n_test + n_val else "train"
        pid = str(9900000 + i)
        date = f"2005{1 + i % 12:02d}{1 + i % 27:02d}"
        series = str(10000000 + 17 * i)
        side = "R" if rng.random() < 0.55 else "L"
        side_code = "1" if side == "R" else "2"
        ph = Phantom(np.random.default_rng(seed * 1000 + i), D, H, W).build()
        meta = {"patient_id": pid, "date": date, "series": series, "study_uid": generate_uid(),
                "series_uid": generate_uid(), "for_uid": generate_uid()}
        study = out / "OAI" / "00mDESS" / "0.C.2" / pid / date
        _write_dicom_series(study / series, ph.img, side, spacing, meta, description="SAG_3D_DESS")
        # the other two series of the session: the knee has moved a little, and the slices are thicker
        mrng = np.random.default_rng([seed, i, 31])
        _write_dicom_series(study / str(int(series) + 1), _thick(_moved(ph.fs, mrng), 0), side, spacing,
                            meta | {"series": str(int(series) + 1), "series_uid": generate_uid()},
                            description="SAG_IW_TSE", plane="sag", slice_spacing=2 * spacing, offset=0.5 * spacing)
        _write_dicom_series(study / str(int(series) + 2), _thick(_moved(ph.iw, mrng), 2), side, spacing,
                            meta | {"series": str(int(series) + 2), "series_uid": generate_uid()},
                            description="COR_IW_TSE", plane="cor", slice_spacing=2 * spacing, offset=0.5 * spacing)
        # the mask, on the DESS grid, written through the same DICOM -> NIfTI path so it lines up with DESS
        tmp = out / "_mask_dicom" / pid
        _write_dicom_series(tmp, ph.lab, side, spacing, meta | {"series_uid": generate_uid()}, is_label=True)
        mask_name = f"knee_{i:03d}.nii.gz"
        nii_tmp = dicom_to_nifti(tmp, out / "_mask_nifti" / mask_name)
        import nibabel as nib

        m = nib.load(str(nii_tmp))
        nib.save(nib.Nifti1Image(np.asanyarray(m.dataobj).astype(np.uint8), m.affine), str(data / "masks" / mask_name))
        image_path = f"/data/images/{pid}/00M/{date}_{series}_{side_code}.nii.gz"
        split_rows[split].append({
            "patient_id": pid, "time": "00M", "study_folder": date, "series_folder": series, "knee_side": side_code,
            "path": f"../data/OAI/00mDESS/0.C.2/{pid}/{date}/{series}",
            "image_filepath": f"../data/images/{pid}/00M/{date}_{series}_{side_code}.nii.gz",
            "label_filepath": f"../data/masks/{mask_name}",
        })
        for region_key, fields in ph.grades.items():
            diag = {"bounding_box": [0, D, 0, W, 0, H], "final_diagnosis": {region_key: fields}}
            records[split].append({
                "image": image_path,
                "prompt": f"Question: can you assess {region_key.replace('_', ' ')}?",
                "answer": "Synthetic record. " + json.dumps(diag),
                "cot": "",
                "final_diagnosis": json.dumps(diag),
            })
        if (i + 1) % 10 == 0 or i + 1 == n:
            log(f"  synthetic knees: {i + 1}/{n}")
    shutil.rmtree(out / "_mask_dicom", ignore_errors=True)
    shutil.rmtree(out / "_mask_nifti", ignore_errors=True)
    import pandas as pd

    for split, rows in split_rows.items():
        pd.DataFrame(rows).to_csv(data / "split_files" / f"{split}_split.csv", index=False)
        with open(data / "generate_data" / f"{split}.json", "w") as fh:
            json.dump(records[split], fh)
    return data
