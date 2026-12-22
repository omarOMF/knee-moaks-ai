"""Find, convert and standardize knee MRI volumes.

The model reads every scan as it was acquired (:func:`build_scans`): its own slices and pixels, plus the
mapping from the knee's shared grid. The atlas tools use one volume on that grid (:func:`standardize`):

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


NOT_DICOM = {".txt", ".xml", ".json", ".csv", ".jpg", ".jpeg", ".png", ".gif", ".bmp", ".pdf", ".html", ".htm",
             ".zip", ".gz", ".nii", ".nrrd", ".mha", ".exe", ".dll", ".inf", ".ini", ".db", ".log", ".md", ".py"}


def _orientation(ds) -> list[float] | None:
    """ImageOrientationPatient, also from the functional groups of enhanced (multi-frame) DICOM."""
    if "ImageOrientationPatient" in ds:
        return [float(v) for v in ds.ImageOrientationPatient]
    for seq in ("SharedFunctionalGroupsSequence", "PerFrameFunctionalGroupsSequence"):
        try:
            return [float(v) for v in ds[seq][0].PlaneOrientationSequence[0].ImageOrientationPatient]
        except Exception:  # noqa: BLE001 - not there
            continue
    return None


def _thickness(ds) -> float:
    if "SliceThickness" in ds and ds.SliceThickness:
        return float(ds.SliceThickness)
    for seq in ("SharedFunctionalGroupsSequence", "PerFrameFunctionalGroupsSequence"):
        try:
            return float(ds[seq][0].PixelMeasuresSequence[0].SliceThickness)
        except Exception:  # noqa: BLE001
            continue
    return 0.0


def plane_of(ds) -> str:
    """'sagittal', 'coronal' or 'axial' from the image orientation."""
    o = _orientation(ds)
    if o is None:
        return "unknown"
    n = np.abs(np.cross(np.array(o[:3]), np.array(o[3:])))
    return ("sagittal", "coronal", "axial")[int(np.argmax(n))]


def _read_dicom_header(f: Path):
    """The header of a DICOM image file, or None for anything else."""
    import pydicom
    from pydicom.errors import InvalidDicomError

    try:
        ds = pydicom.dcmread(str(f), stop_before_pixels=True)
    except InvalidDicomError:
        try:  # old files without the 128-byte preamble
            ds = pydicom.dcmread(str(f), stop_before_pixels=True, force=True)
        except Exception:  # noqa: BLE001
            return None
        if "SOPClassUID" not in ds and "Rows" not in ds:
            return None
    except Exception:  # noqa: BLE001 - unreadable
        return None
    if "Rows" not in ds:  # DICOMDIR, reports, presentation states
        return None
    return ds


def scan_dicom(root: Path, min_slices: int = 5, log=None) -> list[dict]:
    """Every image series under a folder, grouped by SeriesInstanceUID whatever the folder layout or file names.

    Each entry: description, plane, slices, thickness, side, header, files, and ``path`` (a folder
    holding only this series, made with links when the series shares a folder with others).
    """
    groups: dict[str, dict] = {}
    seen = skipped = 0
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if not d.startswith(".") and d != "__MACOSX"]
        for name in filenames:
            f = Path(dirpath) / name
            if name.startswith(".") or f.suffix.lower() in NOT_DICOM or name.upper() == "DICOMDIR":
                continue
            seen += 1
            ds = _read_dicom_header(f)
            if ds is None:
                skipped += 1
                continue
            uid = str(getattr(ds, "SeriesInstanceUID", "") or f"{dirpath}#{getattr(ds, 'SeriesNumber', '')}")
            g = groups.setdefault(uid, {"header": ds, "files": [], "frames": 0})
            g["files"].append(f)
            g["frames"] += int(getattr(ds, "NumberOfFrames", 1) or 1)
    out = []
    for uid, g in groups.items():
        ds = g["header"]
        if _orientation(ds) is None or g["frames"] < min_slices:
            continue
        out.append({
            "uid": uid,
            "description": str(getattr(ds, "SeriesDescription", "") or getattr(ds, "ProtocolName", "") or ""),
            "plane": plane_of(ds),
            "slices": g["frames"],
            "thickness": _thickness(ds),
            "side": side_from_header(ds),
            "header": ds,
            "files": sorted(g["files"]),
            "path": _series_folder(g["files"]),
        })
    if log and not out:
        log(f"Looked at {seen} files: {seen - skipped} DICOM images, {skipped} not DICOM images; "
            f"{len(groups)} series, none with orientation and at least {min_slices} slices.")
    return sorted(out, key=lambda s: str(s["path"]))


def _series_folder(files: list[Path]) -> Path:
    """A folder with exactly these files: their own folder if they fill it, else a folder of links."""
    import tempfile

    parent = files[0].parent
    if all(f.parent == parent for f in files):
        others = [f for f in parent.iterdir() if f.is_file() and not f.name.startswith(".") and f not in set(files)
                  and f.suffix.lower() not in NOT_DICOM and f.name.upper() != "DICOMDIR"]
        if not others:
            return parent
    d = Path(tempfile.mkdtemp(prefix="kneemoaks_series_"))
    for i, f in enumerate(files):
        (d / f"{i:05d}_{f.name}").symlink_to(f.resolve())
    return d


def list_series(root: Path) -> list[dict]:
    return scan_dicom(root)


def series_to_nifti(series: dict, out_file: Path) -> Path:
    """Convert one series: dicom2nifti first, SimpleITK (GDCM) if that fails, e.g. for some enhanced DICOM."""
    out_file = Path(out_file)
    try:
        return dicom_to_nifti(series["path"], out_file)
    except Exception as first:  # noqa: BLE001
        import SimpleITK as sitk

        try:
            files = [str(f) for f in series["files"]]
            if len(files) == 1:
                img = sitk.ReadImage(files[0])
            else:
                r = sitk.ImageSeriesReader()
                names = r.GetGDCMSeriesFileNames(str(series["path"]), series.get("uid", ""))
                r.SetFileNames(list(names) or files)
                img = r.Execute()
            out_file.parent.mkdir(parents=True, exist_ok=True)
            sitk.WriteImage(img, str(out_file))
            return out_file
        except Exception as second:  # noqa: BLE001
            raise RuntimeError(f"could not convert the series: {first}; {second}") from second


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


# ---------------------------------------------------------------- several scans of one knee


@dataclass
class Scan:
    """One scan as acquired: its own slices and pixels, never resampled onto another scan's grid.

    ``to_scan`` maps a voxel (d, h, w) of the knee's shared grid to this scan's (slice, row, column), alignment
    included, so features (or a display volume) are looked up in the scan in one step.
    """

    data: np.ndarray  # (slices, rows, columns) uint8
    to_scan: np.ndarray  # 4x4
    slice_mm: float

    def on_grid(self, shape: tuple[int, int, int]) -> np.ndarray:
        """The scan on the shared grid, for display."""
        return ndimage.affine_transform(self.data.astype(np.float32), self.to_scan[:3, :3], offset=self.to_scan[:3, 3],
                                        output_shape=tuple(shape), order=1, mode="constant", cval=0.0).astype(np.uint8)


def native_slices(img: nib.Nifti1Image, role: str, side: str, pixel_mm: float, max_size: int):
    """(volume (slices, rows, columns), its voxel -> RAS affine, slice spacing) with the scan's own slices.

    Rows run superior to inferior. Sagittal slices run medial to lateral with anterior on the left; coronal slices
    run anterior to posterior with medial on the left (left knees are mirrored). Pixels are kept as acquired
    when they are within 10% of ``pixel_mm``; otherwise each slice is resampled, in its own plane only.
    """
    ras = nib.as_closest_canonical(img)
    data = np.asanyarray(ras.dataobj)
    if data.ndim == 4:
        data = data[..., 0]
    zooms = np.array(ras.header.get_zooms()[:3], dtype=float)
    ax = int(np.argmax(zooms)) if zooms.max() > 1.5 * np.median(zooms) else (1 if role == "cor" else 0)
    order = {0: (0, 2, 1), 1: (1, 2, 0), 2: (2, 1, 0)}[ax]  # slices, rows, columns
    flip = {0: side == "L", 1: True, 2: True}  # x only for left knees; anterior first; superior first
    data = np.transpose(data, order)
    m = np.zeros((4, 4))
    m[3, 3] = 1.0
    for new, old in enumerate(order):
        n = data.shape[new]
        m[old, new] = -1.0 if flip[old] else 1.0
        if flip[old]:
            m[old, 3] = n - 1
            data = np.flip(data, new)
    aff = ras.affine @ m
    vol = np.ascontiguousarray(data).astype(np.float32)
    px = np.array([zooms[order[1]], zooms[order[2]]])
    f = pixel_mm / px
    if (np.abs(f - 1) > 0.1).any():
        if (f > 1).any():
            vol = ndimage.gaussian_filter(vol, (0, max(0.0, (f[0] - 1) / 2), max(0.0, (f[1] - 1) / 2)))
        out = (vol.shape[0], max(1, int(round(vol.shape[1] / f[0]))), max(1, int(round(vol.shape[2] / f[1]))))
        off = np.array([0, (f[0] - 1) / 2, (f[1] - 1) / 2])  # keep the field of view's edges in place
        vol = ndimage.affine_transform(vol, np.array([1.0, f[0], f[1]]), offset=off, output_shape=out, order=1, mode="nearest")
        z = np.diag([1.0, f[0], f[1], 1.0])
        z[:3, 3] = off
        aff = aff @ z
    for k in (1, 2):  # only a scan larger than the network's input loses its outermost pixels
        extra = vol.shape[k] - max_size
        if extra > 0:
            a = extra // 2
            vol = np.take(vol, range(a, a + max_size), axis=k)
            t = np.eye(4)
            t[k, 3] = a
            aff = aff @ t
    return vol, aff, float(zooms[ax])


def build_scans(
    files: dict[str, Path],
    roles: list[str],
    side: str,
    spacing: float,
    shape: tuple[int, int, int],
    pixel_mm: float,
    max_size: int,
    mask_file: Path | None = None,
    mask_role: str = "sag_3d",
    lut: np.ndarray | None = None,
    register: bool = True,
    log=None,
) -> tuple[dict[str, Scan], np.ndarray | None, Geometry, dict]:
    """All scans of one knee, each as acquired, with its place on the knee's shared grid.

    ``files`` maps role -> NIfTI file. The shared grid is centred on the first role in ``roles`` that is present
    (the reference). The other scans are lined up with it rigidly. Copies resampled to the grid are used only to
    estimate that alignment; it is stored in each scan's mapping and no scan is resampled for the model. The mask
    (drawn on ``mask_role``) is sampled once on the grid, through that scan's alignment.
    """
    from . import register as reg

    ref = next((r for r in roles if r in files), None)
    if ref is None:
        raise ValueError(f"none of the scans {roles} is available")
    imgs = {r: nib.load(str(files[r])) for r in roles if r in files}
    geo = standard_grid(imgs[ref], side, spacing, shape)
    info: dict = {"reference": ref}
    move = {r: np.eye(4) for r in imgs}
    if register and len(imgs) > 1:
        fixed = _resample_to(imgs[ref], geo.affine, shape, order=1)
        for r in imgs:
            if r == ref:
                continue
            t = reg.rigid(fixed, _resample_to(imgs[r], geo.affine, shape, order=1), spacing)
            info[r] = t.to_dict()
            move[r] = reg.voxel_matrix(t, spacing)
            if log:
                log(f"    {r} -> {ref}: {t.shift_mm:.1f} mm, {t.angle_deg:.1f} deg{'' if t.accepted else ' (rejected, scanner coordinates kept)'}")
    scans = {}
    for r, img in imgs.items():
        vol, aff, mm = native_slices(img, r, side, pixel_mm, max_size)
        scans[r] = Scan(scale_intensity(vol), np.linalg.inv(aff) @ geo.affine @ move[r], mm)
    seg = None
    if mask_file is not None:
        if mask_role not in imgs and log:
            log(f"    the mask was drawn on {mask_role}, which is missing; it stays in scanner coordinates")
        lab = _resample_to(nib.load(str(mask_file)), geo.affine @ move.get(mask_role, np.eye(4)), shape, order=0)
        lab = np.clip(lab.astype(np.int64), 0, 255).astype(np.uint8)
        seg = lut[lab] if lut is not None else lab
    return scans, seg, geo, info
