"""MOAKS regions on any knee without a trained model: fit a labelled real knee onto it.

The atlas is the SPL Knee Atlas (Richolt, Jakab, Kikinis; Surgical Planning Laboratory, Brigham and
Women's Hospital; 3D Slicer license): a real knee MRI with expert labels of bones, cartilage,
menisci, ligaments and Hoffa's fat pad. :func:`moaks_regions` derives the MOAKS subregions from
those labels; :func:`fit` registers the atlas to a new knee and carries the regions across.

Registration (SimpleITK, Mattes mutual information, so the two scans may have different contrast):

1. both knees are standardized the same way (RAS, left knees mirrored, isotropic grid), so they
   start out roughly aligned;
2. a global affine, from the centres of mass;
3. one affine each for femur and tibia, each driven by the image around that bone only, because
   knee flexion differs between scans;
4. the patella: its height on the femur changes a lot with flexion (it rides up as the knee
   straightens), so positions in front of the femur are searched over a wide range before fine-tuning;
5. regions are carried by their bone's transform; menisci, cruciates and tibial cartilage by the
   tibia's; the patellar tendon and Hoffa's fat pad by a blend running from the patella's
   transform at the top to the tibia's at the bottom.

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
TARGET_SHAPE = (192, 224, 224)  # a wider view of the scan, so the patella and tendon are not clipped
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


def _metric(fixed, moving, tx, mask) -> float:
    import SimpleITK as sitk

    reg = sitk.ImageRegistrationMethod()
    reg.SetMetricAsMattesMutualInformation(numberOfHistogramBins=32)
    reg.SetMetricSamplingStrategy(reg.NONE)
    reg.SetMetricMovingMask(mask)
    reg.SetInterpolator(sitk.sitkLinear)
    reg.SetInitialTransform(tx)
    try:
        return reg.MetricEvaluate(fixed, moving)
    except RuntimeError:  # the mask fell outside the scan
        return 0.0


def _shifted(base, shift_mm) -> "sitk.AffineTransform":
    """base, with the structure moved by shift_mm in the scan: p -> base(p - shift)."""
    import SimpleITK as sitk

    tx = sitk.AffineTransform(base)
    A = np.array(tx.GetMatrix()).reshape(3, 3)
    tx.SetTranslation(tuple(np.array(tx.GetTranslation()) - A @ np.asarray(shift_mm, float)))
    return tx


def _search_patella(fixed, moving, femur_tx, mask, patella_centre_mm, log):
    """Start the patella where the femur's fit puts it, try nearby heights and depths (its position on
    the femur changes with flexion), then fine-tune by translation only. Positions that would put the
    patella outside the scan or off the knee are rejected."""
    import SimpleITK as sitk

    arr = sitk.GetArrayViewFromImage(fixed)
    body = float(np.percentile(arr[arr > 0], 20)) if (arr > 0).any() else 1.0
    size = np.array(fixed.GetSize()) * np.array(fixed.GetSpacing())

    def lands_on_knee(tx) -> bool:
        p = np.array(tx.GetInverse().TransformPoint(tuple(patella_centre_mm)))
        if np.any(p < 8) or np.any(p > size - 8):
            return False
        i = np.round(p / np.array(fixed.GetSpacing())).astype(int)  # (x, y, z) -> array [z, y, x]
        return arr[i[2], i[1], i[0]] > body

    fg = sitk.Cast(fixed > body * 0.5, sitk.sitkUInt8)
    small_f, small_m = sitk.Shrink(fixed, [2, 2, 2]), sitk.Shrink(moving, [2, 2, 2])
    small_mask, small_fg = sitk.Shrink(mask, [2, 2, 2]), sitk.Shrink(fg, [2, 2, 2])

    def metric(tx):
        reg = sitk.ImageRegistrationMethod()
        reg.SetMetricAsMattesMutualInformation(numberOfHistogramBins=32)
        reg.SetMetricSamplingStrategy(reg.NONE)
        reg.SetMetricMovingMask(small_mask)
        reg.SetMetricFixedMask(small_fg)
        reg.SetInterpolator(sitk.sitkLinear)
        reg.SetInitialTransform(tx)
        try:
            return reg.MetricEvaluate(small_f, small_m)
        except RuntimeError:
            return 0.0

    best, best_m, best_shift = _as_affine(femur_tx), metric(femur_tx), (0, 0)
    # physical axes of the standardized grid: x = anterior->posterior, y = superior->inferior
    for dy in range(-24, 25, 4):
        for dx in range(-12, 9, 4):
            tx = _shifted(femur_tx, (dx, dy, 0))
            if not lands_on_knee(tx):
                continue
            m = metric(tx)
            if m < best_m:
                best, best_m, best_shift = tx, m, (dx, dy)
    # fine-tune: translation only, on top of the best position
    try:
        reg = sitk.ImageRegistrationMethod()
        reg.SetMetricAsMattesMutualInformation(numberOfHistogramBins=32)
        reg.SetMetricSamplingStrategy(reg.REGULAR)
        reg.SetMetricSamplingPercentage(0.5)
        reg.SetMetricMovingMask(mask)
        reg.SetMetricFixedMask(fg)
        reg.SetInterpolator(sitk.sitkLinear)
        reg.SetOptimizerAsRegularStepGradientDescent(learningRate=2.0, minStep=0.05, numberOfIterations=80)
        reg.SetMovingInitialTransform(best)
        reg.SetInitialTransform(sitk.TranslationTransform(3), inPlace=False)
        reg.SetShrinkFactorsPerLevel([2, 1])
        reg.SetSmoothingSigmasPerLevel([1, 0])
        t = reg.Execute(fixed, moving)
        off = np.array(sitk.TranslationTransform(t).GetOffset()) if not isinstance(t, sitk.CompositeTransform) \
            else np.array(sitk.TranslationTransform(t.GetBackTransform()).GetOffset())
        if np.linalg.norm(off) < 8:
            refined = _shifted(best, -off)
            if lands_on_knee(refined):
                best = refined
    except RuntimeError:
        pass
    log(f"  patella: moved {best_shift[1]:+d} mm in height, {best_shift[0]:+d} mm in depth from where the femur put it")
    return best


def _blend_warp(lab: np.ndarray, tx_top, tx_bottom, top_h: float, bottom_h: float, reference, spacing: float) -> np.ndarray:
    """Warp labels with a transform that goes from tx_top (above top_h) to tx_bottom (below bottom_h),
    blended in between: for the patellar tendon and Hoffa's fat pad, which run from patella to tibia."""
    import SimpleITK as sitk

    f_top = sitk.TransformToDisplacementField(tx_top, sitk.sitkVectorFloat64, reference.GetSize(),
                                              reference.GetOrigin(), reference.GetSpacing(), reference.GetDirection())
    f_bot = sitk.TransformToDisplacementField(tx_bottom, sitk.sitkVectorFloat64, reference.GetSize(),
                                              reference.GetOrigin(), reference.GetSpacing(), reference.GetDirection())
    a_top = sitk.GetArrayFromImage(f_top)  # (d, h, w, 3)
    a_bot = sitk.GetArrayFromImage(f_bot)
    h = np.arange(a_top.shape[1])[None, :, None, None]
    w = np.clip((h - top_h) / max(1.0, bottom_h - top_h), 0, 1)
    field = sitk.GetImageFromArray(a_top * (1 - w) + a_bot * w, isVector=True)
    field.CopyInformation(reference)
    tx = sitk.DisplacementFieldTransform(field)
    return _warp_labels(lab, tx, reference, spacing)


def fit(target: np.ndarray, spacing: float = SPACING, atlas: dict | None = None, log=print) -> tuple[np.ndarray, dict]:
    """MOAKS region map for a standardized knee volume (same spacing as the atlas)."""
    import SimpleITK as sitk

    atlas = atlas or load()
    a_img, a_reg, a_lab = atlas["image"], atlas["regions"], atlas["labels"]
    fixed = _img(target, spacing)
    moving = _img(a_img, spacing)
    init = sitk.CenteredTransformInitializer(fixed, moving, sitk.AffineTransform(3),
                                             sitk.CenteredTransformInitializerFilter.MOMENTS)
    glob, m0 = _register(fixed, moving, init, iters=250, shrink=(4, 2))
    glob = _as_affine(glob)
    log(f"  global fit: mutual information {m0:.3f}")
    info = {"global_metric": m0}

    def bone_mask(labels, mm):
        roi = ndimage.binary_dilation(np.isin(a_lab, labels), iterations=int(round(mm / spacing)))
        m = sitk.GetImageFromArray(roi.astype(np.uint8))
        m.SetSpacing((spacing,) * 3)
        return m

    txs = {}
    for bone in ("femur", "tibia"):
        labels, _ = BONES[bone]
        try:
            tx, m = _register(fixed, moving, glob, moving_mask=bone_mask(labels, 10), iters=150, shrink=(4, 2))
            tx = _as_affine(tx)
        except RuntimeError as e:
            log(f"  {bone}: kept the global fit ({e.__class__.__name__})")
            tx, m = glob, m0
        txs[bone], info[f"{bone}_metric"] = tx, m
        log(f"  {bone}: mutual information {m:.3f}")
    pc = np.argwhere(np.isin(a_lab, BONES["patella"][0])).mean(0)  # (d, h, w) voxel
    pc_mm = np.array([pc[2], pc[1], pc[0]]) * spacing  # physical (x, y, z)
    txs["patella"] = _search_patella(fixed, moving, txs["femur"], bone_mask(BONES["patella"][0], 6), pc_mm, log)

    out = np.zeros(target.shape, np.uint8)
    warped = {}
    for bone, (_, classes) in BONES.items():
        sel = np.isin(a_reg, [R.SEG_INDEX[n] for n in classes]) * a_reg
        warped[bone] = _warp_labels(sel, txs[bone], fixed, spacing)
    # tendon and fat pad: from the patella's transform at its lower pole to the tibia's at the tibial plateau
    pat = np.argwhere(warped["patella"] > 0)
    tib = np.argwhere(np.isin(warped["tibia"], [R.SEG_INDEX[n] for n in R.SEG_CLASSES if n.startswith("tibia_") and n.endswith("anterior")]))
    soft = np.isin(a_reg, [R.SEG_INDEX[n] for n in GLOBAL_ONLY]) * a_reg
    if len(pat) and len(tib):
        top_h, bottom_h = pat[:, 1].mean(), tib[:, 1].min() + 15 / spacing
        gl = _blend_warp(soft, txs["patella"], txs["tibia"], top_h, bottom_h, fixed, spacing)
    else:
        gl = _warp_labels(soft, glob, fixed, spacing)
    out[gl > 0] = gl[gl > 0]
    for bone in ("femur", "tibia", "patella"):
        w = warped[bone]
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
        vol, _, _ = imaging.standardize(nifti, side, SPACING, TARGET_SHAPE)
        fixed = _img(vol, SPACING)
        init = sitk.CenteredTransformInitializer(fixed, moving, sitk.AffineTransform(3),
                                                 sitk.CenteredTransformInitializerFilter.MOMENTS)
        _, scores[side] = _register(fixed, moving, init, iters=120, shrink=(4, 2))
    best = min(scores, key=scores.get)  # mutual information is reported negated: lower is better
    return best, abs(scores["L"] - scores["R"])
