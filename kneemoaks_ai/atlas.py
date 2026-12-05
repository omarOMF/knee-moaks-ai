"""MOAKS regions on any knee without a trained model: fit a labelled real knee onto it.

The atlas is the SPL Knee Atlas (Richolt, Jakab, Kikinis; Surgical Planning Laboratory, Brigham and
Women's Hospital; 3D Slicer license): a real knee MRI with expert labels of bones, cartilage,
menisci, ligaments and Hoffa's fat pad. :func:`moaks_regions` derives the MOAKS subregions from
those labels; :func:`fit` registers the atlas to a new knee and carries the regions across.

Registration (SimpleITK, Mattes mutual information, so the two scans may have different contrast):

1. both knees are standardized the same way (RAS, left knees mirrored, isotropic grid), so they
   start out roughly aligned;
2. a global affine, from the centres of mass;
3. one affine per bone (femur, tibia, patella), each driven by the image around that bone only,
   because the knee's flexion and the patella's position differ between people;
4. regions are carried by their bone's transform; soft tissue by the tibia's (menisci, cruciates,
   tibial cartilage) or the global one (patellar tendon, Hoffa's fat pad).

The result is an approximation for display, not a segmentation to measure from.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage

from . import imaging
from . import regions as R

ATLAS_REPO = "https://github.com/mhalle/spl-knee-atlas"
ATLAS_SHAPE = (192, 192, 192)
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




def cache_dir() -> Path:
    d = Path.home() / ".cache" / "kneemoaks"
    d.mkdir(parents=True, exist_ok=True)
    return d


def build(atlas_dir: Path | None = None) -> Path:
    """Standardize the atlas once and save image, regions and bone labels (``atlas.npz``)."""
    out = cache_dir() / "atlas.npz"
    if out.exists():
        return out
    if atlas_dir is None:
        atlas_dir = cache_dir() / "spl-knee-atlas"
        if not (atlas_dir / "Data" / "I.nrrd").exists():
            subprocess.run(["git", "clone", "--depth", "1", ATLAS_REPO, str(atlas_dir)], check=True)
    atlas_dir = Path(atlas_dir)
    tmp = cache_dir() / "atlas_tmp"
    tmp.mkdir(exist_ok=True)
    to_nifti(atlas_dir / "Data" / "I.nrrd", tmp / "image.nii.gz", np.float32)
    seg, a = to_nifti(atlas_dir / "Data" / "seg.nrrd", tmp / "labels.nii.gz", np.int16)
    side = knee_side(seg, a)
    vol, lab, geo = imaging.standardize(tmp / "image.nii.gz", side, SPACING, ATLAS_SHAPE, mask_file=tmp / "labels.nii.gz")
    lab = lab.astype(np.int16)
    np.savez_compressed(out, image=vol, regions=moaks_regions(lab), labels=lab.astype(np.uint8),
                        geometry=json.dumps(geo.to_dict()))
    return out


def load(atlas_dir: Path | None = None) -> dict:
    z = np.load(build(atlas_dir))
    return {k: z[k] for k in ("image", "regions", "labels")}


# ---------------------------------------------------------------- registration

BONES = {
    "femur": ([FEMUR, FEM_CART], [n for n in R.SEG_CLASSES if n.endswith("_femur")]),
    "tibia": ([TIBIA, MED_TIB_CART, LAT_TIB_CART, FIBULA],
              [n for n in R.SEG_CLASSES if n.startswith("tibia_")] + ["medial_meniscus", "lateral_meniscus", "acl", "pcl"]),
    "patella": ([PATELLA, PAT_CART], ["patella_medial", "patella_lateral"]),
}
GLOBAL_ONLY = ["patellar_tendon", "hoffa", "effusion"]


def _img(a: np.ndarray, spacing: float):
    import SimpleITK as sitk

    im = sitk.GetImageFromArray(np.ascontiguousarray(a.astype(np.float32)))
    im.SetSpacing((spacing,) * 3)
    return im


def _register(fixed, moving, initial, moving_mask=None, kind="affine", iters=200, shrink=(4, 2, 1)):
    import SimpleITK as sitk

    reg = sitk.ImageRegistrationMethod()
    reg.SetMetricAsMattesMutualInformation(numberOfHistogramBins=48)
    reg.SetMetricSamplingStrategy(reg.RANDOM)
    reg.SetMetricSamplingPercentage(0.15, seed=7)
    if moving_mask is not None:
        reg.SetMetricMovingMask(moving_mask)
    reg.SetInterpolator(sitk.sitkLinear)
    reg.SetOptimizerAsRegularStepGradientDescent(learningRate=1.0, minStep=1e-4, numberOfIterations=iters,
                                                 relaxationFactor=0.6, gradientMagnitudeTolerance=1e-6)
    reg.SetOptimizerScalesFromPhysicalShift()
    reg.SetShrinkFactorsPerLevel(list(shrink))
    reg.SetSmoothingSigmasPerLevel([s - 1 for s in shrink] if shrink[-1] == 1 else [1] * len(shrink))
    reg.SmoothingSigmasAreSpecifiedInPhysicalUnitsOff()
    if kind == "affine":
        tx = sitk.AffineTransform(3)
        tx.SetMatrix(initial.GetMatrix() if hasattr(initial, "GetMatrix") else np.eye(3).ravel().tolist())
        tx.SetTranslation(initial.GetTranslation() if hasattr(initial, "GetTranslation") else (0, 0, 0))
        tx.SetCenter(initial.GetCenter() if hasattr(initial, "GetCenter") else (0, 0, 0))
    else:
        tx = initial
    reg.SetInitialTransform(tx, inPlace=False)
    out = reg.Execute(fixed, moving)
    return out, reg.GetMetricValue()


def _warp_labels(lab: np.ndarray, tx, reference, spacing: float) -> np.ndarray:
    import SimpleITK as sitk

    m = sitk.GetImageFromArray(np.ascontiguousarray(lab.astype(np.uint8)))
    m.SetSpacing((spacing,) * 3)
    w = sitk.Resample(m, reference, tx, sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)
    return sitk.GetArrayFromImage(w)


def fit(target: np.ndarray, spacing: float = SPACING, atlas: dict | None = None, log=print) -> tuple[np.ndarray, dict]:
    """MOAKS region map for a standardized knee volume (same spacing as the atlas)."""
    import SimpleITK as sitk

    atlas = atlas or load()
    a_img, a_reg, a_lab = atlas["image"], atlas["regions"], atlas["labels"]
    fixed = _img(target, spacing)
    moving = _img(a_img, spacing)
    init = sitk.CenteredTransformInitializer(fixed, moving, sitk.AffineTransform(3),
                                             sitk.CenteredTransformInitializerFilter.MOMENTS)
    glob, m0 = _register(fixed, moving, init, iters=300)
    log(f"  global fit: mutual information {m0:.3f}")
    out = np.zeros(target.shape, np.uint8)
    info = {"global_metric": m0}
    # soft tissue that follows nothing in particular
    gl = _warp_labels(np.isin(a_reg, [R.SEG_INDEX[n] for n in GLOBAL_ONLY]) * a_reg, glob, fixed, spacing)
    out[gl > 0] = gl[gl > 0]
    for bone, (labels, classes) in BONES.items():
        bone_mask = np.isin(a_lab, labels)
        roi = ndimage.binary_dilation(bone_mask, iterations=int(round(10 / spacing)))
        mm = sitk.GetImageFromArray(roi.astype(np.uint8))
        mm.SetSpacing((spacing,) * 3)
        try:
            tx, m = _register(fixed, moving, _as_affine(glob), moving_mask=mm, iters=200, shrink=(2, 1))
        except RuntimeError as e:  # too few samples in the mask: keep the global fit
            log(f"  {bone}: kept the global fit ({e.__class__.__name__})")
            tx, m = glob, m0
        info[f"{bone}_metric"] = m
        log(f"  {bone}: mutual information {m:.3f}")
        sel = np.isin(a_reg, [R.SEG_INDEX[n] for n in classes]) * a_reg
        w = _warp_labels(sel, tx, fixed, spacing)
        out[w > 0] = w[w > 0]
    return out, info


def _as_affine(tx):
    """The affine inside a registration result (which may come back as a composite transform)."""
    import SimpleITK as sitk

    if isinstance(tx, sitk.CompositeTransform):
        tx = tx.GetBackTransform()
    return sitk.AffineTransform(tx)


def guess_side(nifti: Path, atlas: dict | None = None) -> tuple[str, float]:
    """Which knee this is, from the anatomy: fit the atlas to the scan read as a left and as a right
    knee; the mirrored reading fits worse (the fibula and condyles end up on the wrong side).
    Returns the side and the margin between the two fits (larger is surer)."""
    import SimpleITK as sitk

    atlas = atlas or load()
    moving = _img(atlas["image"], SPACING)
    scores = {}
    for side in ("L", "R"):
        vol, _, _ = imaging.standardize(nifti, side, SPACING, ATLAS_SHAPE)
        fixed = _img(vol, SPACING)
        init = sitk.CenteredTransformInitializer(fixed, moving, sitk.AffineTransform(3),
                                                 sitk.CenteredTransformInitializerFilter.MOMENTS)
        _, scores[side] = _register(fixed, moving, init, iters=120, shrink=(4, 2))
    best = min(scores, key=scores.get)  # mutual information is reported negated: lower is better
    return best, abs(scores["L"] - scores["R"])
