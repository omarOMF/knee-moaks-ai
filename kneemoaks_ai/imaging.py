"""Find, convert and standardize knee MRI volumes.

Every volume, in training and at prediction, goes through :func:`standardize`:

1. reorient to RAS (nibabel's closest canonical),
2. mirror left knees so every knee looks like a right knee (medial at low slice index),
3. resample to a fixed isotropic spacing,
4. reorder axes to (sagittal slice, superior->inferior, anterior->posterior),
5. crop or pad around the centre of the field of view to a fixed shape,
6. scale intensities to 0-255 by percentiles.

Masks follow the same geometry with nearest-neighbour sampling, so a voxel keeps its label.
"""

from __future__ import annotations

import os
import re
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage

DICOM_SUFFIXES = {"", ".dcm", ".ima", ".dicom"}


# ---------------------------------------------------------------- locating OAI series


def index_series_folders(root: Path, max_depth: int = 8) -> dict[tuple[str, str, str], Path]:
    """Map (patient, date, series) folder names to paths, for OAI-style layouts.

    OAI image packages are laid out as ``.../<patient id>/<date>/<series id>/<files>``; how deep
    that sits depends on how the package was downloaded and unpacked, so the whole root is walked.
    """
    out: dict[tuple[str, str, str], Path] = {}
    root = Path(root)
    base_depth = len(root.parts)
    for dirpath, dirnames, filenames in os.walk(root):
        p = Path(dirpath)
        if len(p.parts) - base_depth > max_depth:
            dirnames[:] = []
            continue
        if filenames and len(p.parts) >= 3:
            series, date, pid = p.parts[-1], p.parts[-2], p.parts[-3]
            if re.fullmatch(r"\d{6,}", series) and re.fullmatch(r"\d{8}", date):
                out[(pid, date, series)] = p
    return out


def dicom_files(folder: Path) -> list[Path]:
    return sorted(
        f for f in Path(folder).iterdir() if f.is_file() and f.suffix.lower() in DICOM_SUFFIXES and not f.name.startswith(".")
    )


def read_header(folder: Path):
    import pydicom

    for f in dicom_files(folder):
        try:
            return pydicom.dcmread(str(f), stop_before_pixels=True, force=True)
        except Exception:  # noqa: BLE001 - not a DICOM file, try the next
            continue
    return None


def side_from_header(ds) -> str | None:
    """'R' or 'L' from Laterality tags or the series description."""
    if ds is None:
        return None
    for tag in ("Laterality", "ImageLaterality"):
        v = str(getattr(ds, tag, "") or "").strip().upper()
        if v in ("R", "L"):
            return v
    desc = str(getattr(ds, "SeriesDescription", "") or "").upper().replace("_", " ")
    r = re.search(r"\b(RIGHT|RT|R)\b", desc) is not None
    l = re.search(r"\b(LEFT|LT|L)\b", desc) is not None
    if r != l:
        return "R" if r else "L"
    return None


def plane_of(ds) -> str:
    """'sagittal', 'coronal' or 'axial' from ImageOrientationPatient."""
    try:
        o = np.array([float(v) for v in ds.ImageOrientationPatient])
    except Exception:  # noqa: BLE001
        return "unknown"
    n = np.abs(np.cross(o[:3], o[3:]))
    return ("sagittal", "coronal", "axial")[int(np.argmax(n))]


def list_series(root: Path) -> list[dict]:
    """Every DICOM series under a folder, with its description, plane, slice count and slice thickness."""
    out = []
    for dirpath, _, filenames in os.walk(root):
        if not filenames:
            continue
        ds = read_header(Path(dirpath))
        if ds is None or not hasattr(ds, "ImageOrientationPatient"):
            continue
        n = len(dicom_files(Path(dirpath)))
        out.append({
            "path": Path(dirpath),
            "description": str(getattr(ds, "SeriesDescription", "") or ""),
            "plane": plane_of(ds),
            "slices": n,
            "thickness": float(getattr(ds, "SliceThickness", 0) or 0),
            "side": side_from_header(ds),
            "header": ds,
        })
    return out


def best_series(series: list[dict]) -> dict | None:
    """For the viewer: a 3D DESS if there is one, else the sagittal series with the thinnest slices."""
    if not series:
        return None

    def score(s):
        d = s["description"].upper()
        return (
            0 if "DESS" in d else 1,
            0 if s["plane"] == "sagittal" else 1,
            s["thickness"] or 99,
            -s["slices"],
        )

    return sorted(series, key=score)[0]


def find_series(study_dir: Path, prefer: tuple[str, ...] = ("DESS",)) -> list[tuple[Path, object]]:
    """Series folders under a study folder whose description matches, sagittal first."""
    found = []
    for dirpath, _, filenames in os.walk(study_dir):
        if not filenames:
            continue
        ds = read_header(Path(dirpath))
        if ds is None or not hasattr(ds, "ImageOrientationPatient"):
            continue
        desc = str(getattr(ds, "SeriesDescription", "") or "").upper()
        if any(p.upper() in desc for p in prefer):
            found.append((Path(dirpath), ds))

    def rank(item):
        desc = str(getattr(item[1], "SeriesDescription", "")).upper()
        return (0 if "SAG" in desc else 1, -len(dicom_files(item[0])))

    return sorted(found, key=rank)


def dicom_to_nifti(series_dir: Path, out_file: Path) -> Path:
    """Convert one DICOM series with dicom2nifti, as 3DReasonKnee did (so its masks line up)."""
    import dicom2nifti
    import dicom2nifti.settings as d2n_settings

    out_file = Path(out_file)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    if out_file.exists():
        return out_file
    d2n_settings.disable_validate_slice_increment()
    with tempfile.TemporaryDirectory() as tmp:
        tmp_out = Path(tmp) / "volume.nii.gz"
        dicom2nifti.dicom_series_to_nifti(str(series_dir), str(tmp_out), reorient_nifti=True)
        shutil.move(str(tmp_out), out_file)
    return out_file


# ---------------------------------------------------------------- standardizing


@dataclass
class Geometry:
    """How the standardized grid maps back to the scanner (RAS millimetres)."""

    affine: np.ndarray  # 4x4, standardized voxel (d, h, w) -> RAS mm
    side: str  # 'R' or 'L' (left knees were mirrored)
    spacing: float
    shape: tuple[int, int, int]

    def to_dict(self) -> dict:
        return {"affine": self.affine.tolist(), "side": self.side, "spacing": self.spacing, "shape": list(self.shape)}

    @staticmethod
    def from_dict(d: dict) -> "Geometry":
        return Geometry(np.array(d["affine"], dtype=float), d["side"], float(d["spacing"]), tuple(d["shape"]))


def _resample_to(img: nib.Nifti1Image, out_affine: np.ndarray, out_shape, order: int, cval: float = 0.0):
    """Sample ``img`` on the grid (out_affine, out_shape)."""
    data = np.asanyarray(img.dataobj)
    if data.ndim == 4:
        data = data[..., 0] if order > 0 else _collapse_channels(data)
    m = np.linalg.inv(img.affine) @ out_affine  # out voxel -> in voxel
    return ndimage.affine_transform(
        data.astype(np.float32 if order > 0 else data.dtype, copy=False),
        m[:3, :3],
        offset=m[:3, 3],
        output_shape=tuple(out_shape),
        order=order,
        mode="constant",
        cval=cval,
        prefilter=order > 1,
    )


def _collapse_channels(data: np.ndarray) -> np.ndarray:
    """A 4-D one-mask-per-channel file -> one label map (later channels win)."""
    out = np.zeros(data.shape[:3], dtype=np.uint8)
    for c in range(data.shape[3]):
        out[data[..., c] > 0] = c
    return out


def standard_grid(img: nib.Nifti1Image, side: str, spacing: float, shape: tuple[int, int, int]) -> Geometry:
    """The standardized grid for an image: centred on its field of view."""
    ras = nib.as_closest_canonical(img)
    centre_vox = (np.array(ras.shape[:3]) - 1) / 2.0
    centre = ras.affine @ np.append(centre_vox, 1.0)
    D, H, W = shape
    # axes: d -> +x (or -x for mirrored left knees), h -> -z (superior first), w -> -y (anterior first)
    sx = -spacing if side == "L" else spacing
    a = np.zeros((4, 4))
    a[0, 0] = sx
    a[2, 1] = -spacing
    a[1, 2] = -spacing
    a[3, 3] = 1.0
    half = (np.array([D, H, W], dtype=float) - 1) / 2.0
    a[:3, 3] = centre[:3] - a[:3, :3] @ half
    return Geometry(a, side, spacing, (D, H, W))


def standardize(
    image_file: Path,
    side: str,
    spacing: float,
    shape: tuple[int, int, int],
    mask_file: Path | None = None,
    lut: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None, Geometry]:
    img = nib.load(str(image_file))
    geo = standard_grid(img, side, spacing, shape)
    vol = _resample_to(img, geo.affine, shape, order=1)
    vol = scale_intensity(vol)
    seg = None
    if mask_file is not None:
        mimg = nib.load(str(mask_file))
        lab = _resample_to(mimg, geo.affine, shape, order=0).astype(np.int64)
        lab = np.clip(lab, 0, 255).astype(np.uint8)
        seg = lut[lab] if lut is not None else lab
    return vol, seg, geo


def scale_intensity(vol: np.ndarray) -> np.ndarray:
    body = vol[vol > 0]
    if body.size < 100:
        return np.zeros(vol.shape, dtype=np.uint8)
    lo, hi = np.percentile(body, [0.5, 99.5])
    if hi <= lo:
        hi = lo + 1.0
    out = (np.clip(vol, lo, hi) - lo) / (hi - lo) * 255.0
    return out.astype(np.uint8)


def side_code(knee_side) -> str:
    """OAI SIDE: 1 = right, 2 = left. Also accepts R/L/Right/Left."""
    s = str(knee_side).strip().upper()
    if s in ("1", "R", "RIGHT"):
        return "R"
    if s in ("2", "L", "LEFT"):
        return "L"
    raise ValueError(f"unknown knee side {knee_side!r}")
