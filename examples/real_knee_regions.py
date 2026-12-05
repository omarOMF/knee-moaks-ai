"""The MOAKS regions on a real knee MRI, from the SPL Knee Atlas (no OAI data or model needed).

    git clone --depth 1 https://github.com/mhalle/spl-knee-atlas
    pip install pynrrd
    python examples/real_knee_regions.py spl-knee-atlas out/

Writes out/knee-moaks-regions-real-knee.html. The atlas is a real knee MRI with expert labels of
bones, cartilage, menisci, ligaments and Hoffa's fat pad (Richolt, Jakab, Kikinis; Surgical
Planning Laboratory, Brigham and Women's Hospital; 3D Slicer license). The MOAKS subregions are
derived from those labels geometrically:

* femur: medial/lateral at the notch (cruciate midline); trochlea / central / posterior by angle
  around each condyle, through the anterior and posterior meniscal margins (MOAKS's definition of
  the weight-bearing region), so a flexed knee is split correctly;
* tibia: plateaus from the tibial cartilage, subspinous between them, anterior/central/posterior
  thirds of each plateau;
* patella: medial and lateral halves.

Bone regions are the subchondral bone within 12 mm (femur) or 15 mm (tibia) of the cartilage,
plus the cartilage.
"""

import sys
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage

from kneemoaks_ai import imaging
from kneemoaks_ai import regions as R
from kneemoaks_ai.report import write_regions_report

FEMUR, TIBIA, PATELLA, FIBULA = 95, 96, 98, 97
FEM_CART, LAT_TIB_CART, MED_TIB_CART, PAT_CART = 83, 84, 85, 86
LAT_MEN, MED_MEN, ACL, PCL, PAT_TENDON, HOFFA = 81, 82, 31, 32, 35, 9
SPACING = 0.7


def to_nifti(src: Path, dst: Path, dtype):
    import nrrd

    d, h = nrrd.read(str(src))
    a = np.eye(4)
    a[:3, :3] = np.array(h["space directions"], float).T
    a[:3, 3] = h["space origin"]
    a = np.diag([-1, -1, 1, 1]) @ a  # LPS -> RAS
    nib.save(nib.Nifti1Image(d.astype(dtype), a), str(dst))
    return d, a


def knee_side(labels: np.ndarray, affine: np.ndarray) -> str:
    """The fibula is lateral: further to the patient's left (lower RAS x) means a left knee."""
    def x(lab):
        idx = np.argwhere(labels == lab)
        return (affine @ np.c_[idx, np.ones(len(idx))].T)[0].mean()
    return "L" if x(FIBULA) < x(TIBIA) else "R"


def moaks_regions(lab: np.ndarray) -> np.ndarray:
    S = R.SEG_INDEX
    out = np.zeros(lab.shape, np.uint8)
    D, H, W = lab.shape
    dd, hh, ww = np.meshgrid(np.arange(D), np.arange(H), np.arange(W), indexing="ij")

    def near(mask, mm):
        return ndimage.distance_transform_edt(~mask) * SPACING <= mm

    mid_d = np.argwhere(np.isin(lab, [ACL, PCL]))[:, 0].mean()
    fem_bone, fem_cart = lab == FEMUR, lab == FEM_CART
    fem_shell = (fem_bone & near(fem_cart, 12.0)) | fem_cart
    for medial, men in ((True, MED_MEN), (False, LAT_MEN)):
        sd = "medial" if medial else "lateral"
        side = dd < mid_d if medial else dd >= mid_d
        cond = fem_bone & side & near(fem_cart, 25.0)
        ch, cw = np.argwhere(cond)[:, 1:].mean(0)
        mi = np.argwhere(lab == men)
        ant, post = mi[mi[:, 2].argmin()], mi[mi[:, 2].argmax()]
        ang = lambda h, w: np.degrees(np.arctan2(h - ch, w - cw))  # noqa: E731 - 90 = towards the tibia, 180 = anterior
        a_ant, a_post = ang(ant[1], ant[2]), ang(post[1], post[2])
        th = ang(hh, ww)
        central = (th >= a_post) & (th <= a_ant)
        troch = (th > a_ant) | (th < -90)
        sel = fem_shell & side
        out[sel & troch] = S[f"{sd}_trochlea_femur"]
        out[sel & central] = S[f"{sd}_central_femur"]
        out[sel & ~troch & ~central] = S[f"{sd}_posterior_femur"]
    pat = (lab == PATELLA) | (lab == PAT_CART)
    pd_ = np.argwhere(pat)[:, 0].mean()
    out[pat & (dd < pd_)] = S["patella_medial"]
    out[pat & (dd >= pd_)] = S["patella_lateral"]
    mtc, ltc = lab == MED_TIB_CART, lab == LAT_TIB_CART
    m_dmax, l_dmin = np.argwhere(mtc)[:, 0].max(), np.argwhere(ltc)[:, 0].min()
    tib_shell = (lab == TIBIA) & near(mtc | ltc, 15.0)
    for sd, cart, dsel in (("medial", mtc, dd <= m_dmax), ("lateral", ltc, dd >= l_dmin)):
        wi = np.argwhere(cart)[:, 2]
        a, b = wi.min(), wi.max()
        t1, t2 = a + (b - a) / 3, a + 2 * (b - a) / 3
        sel = tib_shell & dsel
        out[sel & (ww < t1)] = S[f"tibia_{sd}_anterior"]
        out[sel & (ww >= t1) & (ww < t2)] = S[f"tibia_{sd}_central"]
        out[sel & (ww >= t2)] = S[f"tibia_{sd}_posterior"]
    out[tib_shell & (dd > m_dmax) & (dd < l_dmin)] = S["tibia_subspinous"]
    out[mtc | ltc] = S["tibia_cartilage"]
    for lab_id, name in ((MED_MEN, "medial_meniscus"), (LAT_MEN, "lateral_meniscus"), (ACL, "acl"), (PCL, "pcl"),
                         (PAT_TENDON, "patellar_tendon"), (HOFFA, "hoffa")):
        out[lab == lab_id] = S[name]
    return out


def main(atlas: str, out: str):
    atlas, out = Path(atlas), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    to_nifti(atlas / "Data" / "I.nrrd", out / "image.nii.gz", np.float32)
    seg, a = to_nifti(atlas / "Data" / "seg.nrrd", out / "labels.nii.gz", np.int16)
    side = knee_side(seg, a)
    vol, lab, _ = imaging.standardize(out / "image.nii.gz", side, SPACING, (192, 192, 192), mask_file=out / "labels.nii.gz")
    reg = moaks_regions(lab.astype(np.int16))
    f = write_regions_report(
        vol, reg, out / "knee-moaks-regions-real-knee.html",
        {"patient_id": "SPL Knee Atlas", "series_description": "Real knee MRI (Harvard SPL, 3D Slicer license)",
         "knee_side": "Left" if side == "L" else "Right"},
        SPACING,
        note="A real knee MRI (SPL Knee Atlas, Harvard Surgical Planning Lab) with the MOAKS subregions drawn from its "
             "expert anatomy labels. This is what the model learns to find on every scan before it grades. "
             "No grades are shown: this knee has no MOAKS read.",
    )
    print(f)


if __name__ == "__main__":
    main(*sys.argv[1:3])
