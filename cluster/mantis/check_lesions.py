"""Are the lesion labels in the 3DReasonKnee masks real lesions?

For every knee, compare what the mask outlines (BML, osteophyte, cartilage lesion) with the
grade the readers gave the same place. Reads files only, changes nothing.

    python cluster/mantis/check_lesions.py [work folder] [masks folder]
"""
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from kneemoaks_ai.regions import MASK_LABELS  # noqa: E402

ROOT = Path(f"/scratch/{os.environ.get('USER', '')}/kneemoaks")
MIN_VOXELS = 20  # fewer than this is treated as a stray speck
KINDS = {"bml": ("BML", "Size_of_BML_(including_cyst)"),
         "osteophyte": ("osteophyte", "grade"),
         "cartilage_lesion": ("cartilage_lesion", "size")}


def lesion_labels():
    """mask label number -> (kind, name of the grade for the same place)"""
    out = {}
    for k, name in MASK_LABELS.items():
        for kind, (word, field) in KINDS.items():
            if name.endswith("_" + kind):
                out[k] = (kind, f"{name[:-len(kind)]}{word}/{field}")
    return out


def count(job):
    study, path = job
    try:
        m = np.asarray(nib.load(path).dataobj).astype(np.int64).ravel()
        return study, np.bincount(m, minlength=65)[:65]
    except Exception as e:  # one unreadable file should not stop the check
        print("could not read", path, e)
        return study, None


def main():
    work = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "work_full_first"
    masks = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "3DReasonKnee" / "masks"
    files = {p.name: p for p in masks.rglob("*.nii.gz")}
    man = pd.read_csv(work / "manifest.csv", dtype=str)
    man = man[man.label_filepath.notna()]
    jobs = [(r.study_id, files[Path(r.label_filepath).name]) for r in man.itertuples()
            if Path(r.label_filepath).name in files]
    long = pd.read_csv(work / "targets_long.csv", dtype={"study_id": str})
    grade = {(s, t): v for s, t, v in zip(long.study_id, long.target, long.value)}
    labels = lesion_labels()
    print(f"{len(jobs)} knees with a mask, out of {len(man)}", flush=True)

    rows = []
    with Pool(4) as pool:
        for i, (study, c) in enumerate(pool.imap_unordered(count, jobs), 1):
            if i % 50 == 0:
                print(f"  {i} read", flush=True)
            if c is None:
                continue
            for k, (kind, target) in labels.items():
                g = grade.get((study, target))
                if g is not None and not pd.isna(g) and g >= 0:
                    rows.append((kind, MASK_LABELS[k], int(g), int(c[k])))
    df = pd.DataFrame(rows, columns=["kind", "place", "grade", "voxels"])
    if df.empty:
        sys.exit("no knee has both a mask and a grade: check the two folders")
    df["drawn"] = df.voxels >= MIN_VOXELS

    print("\nHow often the mask outlines a lesion, by the readers' grade")
    print(f"{'':18s}{'grade':>6s}{'places':>8s}{'outlined':>10s}{'typical voxels':>16s}")
    for (kind, g), d in df.groupby(["kind", "grade"]):
        size = f"{d[d.drawn].voxels.median():.0f}" if d.drawn.any() else "-"
        print(f"{kind:18s}{g:6d}{len(d):8d}{100 * d.drawn.mean():9.0f}%{size:>16s}")

    print("\nAbnormal by the readers (grade above 0) against outlined in the mask")
    print(f"{'':42s}{'abnormal':>9s}{'found':>7s}{'normal':>8s}{'false':>7s}")
    for name, d in [*df.groupby("kind"), *df.groupby("place")]:
        a, n = d[d.grade > 0], d[d.grade == 0]
        found = f"{100 * a.drawn.mean():.0f}%" if len(a) else "-"
        false = f"{100 * n.drawn.mean():.0f}%" if len(n) else "-"
        print(f"{name:42s}{len(a):9d}{found:>7s}{len(n):8d}{false:>7s}")


if __name__ == "__main__":
    main()
