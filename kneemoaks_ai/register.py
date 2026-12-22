"""Line up the scans of one session: a rigid registration that corrects for the knee moving between scans.

All scans of a study are first resampled onto the same standardized grid from their scanner
coordinates, so with no movement they already line up. Patients do shift between sequences, by a few
millimetres or degrees, so each scan is then registered rigidly to the reference scan (mutual
information, so different contrasts can be compared). 3DReasonKnee's masks were drawn on DESS; the
DESS transform carries them onto the reference scan.

A result that moves more than ``max_mm`` or turns more than ``max_deg`` is treated as a failure and
the scanner coordinates are kept.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Rigid:
    params: tuple[float, ...]  # Euler angles (rad) then translation (mm), SimpleITK order
    center: tuple[float, float, float]
    metric: float
    accepted: bool

    @property
    def shift_mm(self) -> float:
        return float(np.linalg.norm(self.params[3:]))

    @property
    def angle_deg(self) -> float:
        return float(np.degrees(np.max(np.abs(self.params[:3]))))

    def to_dict(self) -> dict:
        return {"params": list(self.params), "center": list(self.center), "metric": self.metric,
                "accepted": self.accepted, "shift_mm": round(self.shift_mm, 2), "angle_deg": round(self.angle_deg, 2)}


def _image(vol: np.ndarray, spacing: float):
    import SimpleITK as sitk

    img = sitk.GetImageFromArray(np.ascontiguousarray(vol, dtype=np.float32))
    img.SetSpacing((spacing,) * 3)
    return img


def rigid(fixed: np.ndarray, moving: np.ndarray, spacing: float, max_mm: float = 15.0, max_deg: float = 12.0,
          seed: int = 11) -> Rigid:
    """Rigid transform taking points of ``fixed`` to ``moving`` (both on the same standardized grid)."""
    import SimpleITK as sitk

    f, m = _image(fixed, spacing), _image(moving, spacing)
    tx = sitk.CenteredTransformInitializer(f, m, sitk.Euler3DTransform(), sitk.CenteredTransformInitializerFilter.GEOMETRY)
    reg = sitk.ImageRegistrationMethod()
    reg.SetMetricAsMattesMutualInformation(numberOfHistogramBins=32)
    reg.SetMetricSamplingStrategy(reg.RANDOM)
    reg.SetMetricSamplingPercentage(0.25, seed)
    reg.SetMetricFixedMask(sitk.Cast(f > float(np.percentile(fixed, 60)), sitk.sitkUInt8))
    reg.SetInterpolator(sitk.sitkLinear)
    reg.SetOptimizerAsRegularStepGradientDescent(learningRate=1.0, minStep=1e-3, numberOfIterations=200,
                                                 gradientMagnitudeTolerance=1e-6)
    reg.SetOptimizerScalesFromPhysicalShift()
    reg.SetShrinkFactorsPerLevel([4, 2, 1])
    reg.SetSmoothingSigmasPerLevel([2.0, 1.0, 0.0])
    reg.SmoothingSigmasAreSpecifiedInPhysicalUnitsOff()
    reg.SetInitialTransform(tx, inPlace=False)
    try:
        out = reg.Execute(f, m)
        if out.GetName() == "CompositeTransform":
            out = sitk.CompositeTransform(out).GetNthTransform(0)
        e = sitk.Euler3DTransform(out)
    except Exception:  # noqa: BLE001 - fall back to scanner coordinates
        return Rigid((0.0,) * 6, tuple(tx.GetCenter()), float("nan"), False)
    params = tuple(float(v) for v in e.GetParameters())
    r = Rigid(params, tuple(float(v) for v in e.GetCenter()), float(reg.GetMetricValue()), True)
    if r.shift_mm > max_mm or r.angle_deg > max_deg:
        r.accepted = False
    return r


def apply(t: Rigid | None, vol: np.ndarray, spacing: float, order: int = 1) -> np.ndarray:
    """Resample ``vol`` (on the standardized grid) through the transform, back onto the same grid."""
    if t is None or not t.accepted:
        return vol
    import SimpleITK as sitk

    e = sitk.Euler3DTransform()
    e.SetCenter(t.center)
    e.SetParameters(t.params)
    img = _image(vol, spacing)
    interp = sitk.sitkNearestNeighbor if order == 0 else sitk.sitkLinear
    out = sitk.Resample(img, img, e, interp, 0.0, sitk.sitkFloat32)
    arr = sitk.GetArrayFromImage(out)
    return arr.astype(vol.dtype) if order == 0 else arr


def voxel_matrix(t: Rigid | None, spacing: float) -> np.ndarray:
    """The transform as a 4x4 matrix on grid voxels (d, h, w): where a point of the reference lies in the moving scan."""
    m = np.eye(4)
    if t is None or not t.accepted:
        return m
    import SimpleITK as sitk

    e = sitk.Euler3DTransform()
    e.SetCenter(t.center)
    e.SetParameters(t.params)
    o = np.array(e.TransformPoint((0.0, 0.0, 0.0)))
    cols = [np.array(e.TransformPoint(tuple(float(k == j) for k in range(3)))) - o for j in range(3)]
    a = np.stack(cols, 1)[::-1, ::-1]  # SimpleITK orders x, y, z = w, h, d
    m[:3, :3] = a
    m[:3, 3] = o[::-1] / spacing
    return m
