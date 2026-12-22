"""Choosing the scans of a study, the OAI download list, and lining scans up."""

import numpy as np
from scipy import ndimage

from kneemoaks_ai import register, series


def test_oai_names():
    assert series.oai_role("SAG_IW_TSE_RIGHT") == ("sag_fs", "R")
    assert series.oai_role("COR_IW_TSE_LEFT") == ("cor", "L")
    assert series.oai_role("SAG_3D_DESS_WE_LEFT") == ("sag_3d", "L")
    assert series.oai_role("COR_MPR_RIGHT") is None and series.oai_role("SAG_T2_MAP_RIGHT") is None


def test_clinical_names():
    assert series.clinical_role("SAG PD FS", "sagittal") == "sag_fs"
    assert series.clinical_role("sag_t2_fatsat", "sagittal") == "sag_fs"
    assert series.clinical_role("Sag STIR", "sagittal") == "sag_fs"
    assert series.clinical_role("SAG T1", "sagittal") is None
    assert series.clinical_role("COR PD", "coronal") == "cor"
    assert series.clinical_role("3-plane localizer", "sagittal") is None


def test_assign_prefers_thin_and_non_fat_suppressed_coronal():
    found = [
        {"description": "COR PD FS", "plane": "coronal", "thickness": 3.0, "slices": 30},
        {"description": "COR PD", "plane": "coronal", "thickness": 3.5, "slices": 28},
        {"description": "SAG PD FS", "plane": "sagittal", "thickness": 3.0, "slices": 30},
        {"description": "SAG PD FS thin", "plane": "sagittal", "thickness": 2.0, "slices": 40},
        {"description": "AX T2 FS", "plane": "axial", "thickness": 3.0, "slices": 30},
    ]
    got = series.assign(found, ["sag_fs", "cor", "sag_3d"])
    assert got["sag_fs"]["description"] == "SAG PD FS thin"
    assert got["cor"]["description"] == "COR PD"
    assert "sag_3d" not in got


def test_download_list(tmp_path):
    rows = [
        ["subjectkey", "src_subject_id", "visit", "image_description", "image_file"],
        ["The NDAR Global Unique Identifier", "Subject ID", "Visit", "Image description", "Image file"],
        ["NDAR1", "9000001", "V00", "SAG_IW_TSE_RIGHT", "s3://nda/1/00m/a.tar.gz"],
        ["NDAR1", "9000001", "V00", "SAG_3D_DESS_WE_RIGHT", "s3://nda/1/00m/b.tar.gz"],
        ["NDAR1", "9000001", "V00", "SAG_T2_MAP_RIGHT", "s3://nda/1/00m/c.tar.gz"],
        ["NDAR1", "9000001", "V01", "SAG_IW_TSE_RIGHT", "s3://nda/1/12m/d.tar.gz"],
        ["NDAR2", "9000002", "V00", "COR_IW_TSE_LEFT", "s3://nda/1/00m/e.tar.gz"],
    ]
    f = tmp_path / "image03.txt"
    f.write_text("\n".join("\t".join(r) for r in rows) + "\n")
    n = series.download_list(f, tmp_path / "get", ["sag_fs", "cor", "sag_3d"], ["00M"])
    assert n == 3
    assert (tmp_path / "get.txt").read_text().split() == ["s3://nda/1/00m/a.tar.gz", "s3://nda/1/00m/b.tar.gz",
                                                          "s3://nda/1/00m/e.tar.gz"]
    assert series.download_list(f, tmp_path / "one", ["sag_fs"], ["00M"], participants={"9000002"}) == 0
    # only the knees 3DReasonKnee grades: right knee of 9000001 at baseline and 12 months
    split = tmp_path / "train_split.csv"
    split.write_text("patient_id,time,knee_side\n9000001,00M,1\n9000001,12M,1\n")
    knees = series.reasonknee_knees([split])
    assert knees == {("9000001", "V00", "R"), ("9000001", "V01", "R")}
    assert series.download_list(f, tmp_path / "rk", ["sag_fs", "cor", "sag_3d"], knees=knees) == 3
    assert (tmp_path / "rk.txt").read_text().split() == ["s3://nda/1/00m/a.tar.gz", "s3://nda/1/00m/b.tar.gz",
                                                         "s3://nda/1/12m/d.tar.gz"]


def test_rigid_registration_recovers_a_shift_across_contrasts():
    rng = np.random.default_rng(0)
    vol = ndimage.gaussian_filter(rng.random((40, 56, 56)).astype(np.float32), 3)
    vol = (vol > vol.mean()).astype(np.float32) + 0.1 * rng.random(vol.shape).astype(np.float32)
    moved = ndimage.shift(vol, (1.5, -2.0, 2.5), order=1)
    t = register.rigid(vol, 1.0 - moved, 1.0)  # inverted contrast: mutual information still works
    assert t.accepted
    assert np.allclose(t.params[3:], (2.5, -2.0, 1.5), atol=0.5)  # SimpleITK order x, y, z
    back = register.apply(t, moved, 1.0)
    inner = (slice(5, -5),) * 3
    assert np.abs(back - vol)[inner].mean() < 0.5 * np.abs(moved - vol)[inner].mean()


def test_download_list_looks_up_addresses_of_relative_paths(tmp_path):
    # the OAI's image03 gives paths inside the package; NDA's tool only takes s3 addresses
    man = tmp_path / "image03.txt"
    man.write_text('"src_subject_id"\t"visit"\t"image_description"\t"image_file"\n'
                   '"9008884"\t"V06"\t"SAG_3D_DESS_RIGHT"\t"image03/48m/6.C.1/9008884/20090213/12744509.tar.gz"\n')
    files = tmp_path / "package_file_metadata_1.txt"
    files.write_text("PACKAGE_FILE_ID,DOWNLOAD_ALIAS,FILE_SIZE,NDA_S3_URL\n"
                     "1,image03/48m/6.C.1/9008884/20090213/12744503.tar.gz,5,s3://b/x/9008884/20090213/12744503.tar.gz\n"
                     "2,image03/48m/6.C.1/9008884/20090213/12744509.tar.gz,5,s3://b/x/9008884/20090213/12744509.tar.gz\n")
    assert series.download_list(man, tmp_path / "o", ["sag_3d"], package_files=files) == 1
    assert (tmp_path / "o.txt").read_text() == "s3://b/x/9008884/20090213/12744509.tar.gz\n"
