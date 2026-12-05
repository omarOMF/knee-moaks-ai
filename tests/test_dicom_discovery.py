"""DICOM exports as they come: odd file names, series sharing a folder, zips inside zips."""

import zipfile

import numpy as np
import pydicom
from pydicom.uid import generate_uid

from kneemoaks_ai import imaging
from kneemoaks_ai.cli import _unzip
from kneemoaks_ai.synthetic import _write_dicom_series


def _messy_zip(tmp_path):
    rng = np.random.default_rng(0)
    study = generate_uid()
    for name, n, side in (("a", 24, "L"), ("b", 8, "L")):
        meta = {"patient_id": "X", "date": "20260101", "series": "1", "study_uid": study,
                "series_uid": generate_uid(), "for_uid": generate_uid()}
        _write_dicom_series(tmp_path / name, rng.random((n, 32, 32)).astype(np.float32), side, 1.0, meta)
    flat = tmp_path / "export" / "IMAGES"
    flat.mkdir(parents=True)
    for k, f in enumerate(sorted((tmp_path / "a").iterdir()) + sorted((tmp_path / "b").iterdir())):
        ds = pydicom.dcmread(f)
        ds.SeriesDescription = "SAG PD FS" if f.parent.name == "a" else "LOCALIZER"
        if f.parent.name == "a":
            ds.Laterality = ""
        ds.save_as(flat / f"1.3.12.2.1107.5.2.{1000 + k}.{k}")  # dotted names, no .dcm
    (tmp_path / "export" / "DICOMDIR").write_bytes(b"\0" * 300)
    (tmp_path / "export" / "notes.txt").write_text("x")
    inner = tmp_path / "inner.zip"
    with zipfile.ZipFile(inner, "w") as z:
        for f in (tmp_path / "export").rglob("*"):
            if f.is_file():
                z.write(f, f.relative_to(tmp_path / "export"))
    outer = tmp_path / "study.zip"
    with zipfile.ZipFile(outer, "w") as z:
        z.write(inner, "study/images.zip")
    return outer


def test_finds_series_in_messy_exports(tmp_path):
    root = _unzip(_messy_zip(tmp_path))
    found = imaging.scan_dicom(root)
    by = {s["description"]: s for s in found}
    assert set(by) == {"SAG PD FS", "LOCALIZER"}
    assert by["SAG PD FS"]["slices"] == 24 and by["LOCALIZER"]["slices"] == 8
    assert by["SAG PD FS"]["side"] is None and by["LOCALIZER"]["side"] == "L"
    best = imaging.best_series(found)
    assert best["description"] == "SAG PD FS"
    # the series shares its folder with another: it gets a folder of its own
    assert sorted(p.name for p in best["path"].iterdir()).__len__() == 24
    nii = imaging.series_to_nifti(best, tmp_path / "v.nii.gz")
    import nibabel as nib

    assert sorted(nib.load(str(nii)).shape) == [24, 32, 32]


def test_enhanced_dicom_orientation():
    ds = pydicom.Dataset()
    po = pydicom.Dataset()
    po.ImageOrientationPatient = [0, 1, 0, 0, 0, -1]
    pm = pydicom.Dataset()
    pm.SliceThickness = 0.7
    shared = pydicom.Dataset()
    shared.PlaneOrientationSequence = [po]
    shared.PixelMeasuresSequence = [pm]
    ds.SharedFunctionalGroupsSequence = [shared]
    assert imaging.plane_of(ds) == "sagittal"
    assert imaging._thickness(ds) == 0.7
