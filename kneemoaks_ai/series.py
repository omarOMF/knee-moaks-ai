"""Which scans of a knee study the model reads, in OAI and in clinical studies.

The model reads up to three *roles*, each a kind of scan rather than one scanner's protocol name:

* ``sag_fs``: sagittal, fluid-sensitive and fat-suppressed (OAI: SAG_IW_TSE, an intermediate-weighted
  fat-suppressed TSE; clinically a sagittal PD/T2 fat-sat or STIR). MOAKS readers grade bone marrow
  lesions, effusion, Hoffa-synovitis and the menisci mostly on this kind of scan.
* ``cor``: coronal (OAI: COR_IW_TSE, not fat-suppressed; clinically a coronal PD/T1/T2).
* ``sag_3d``: sagittal 3D gradient echo (OAI: SAG_3D_DESS). 3DReasonKnee's region masks were drawn on it;
  clinical studies usually don't have one, and the model is trained to cope without it.

The first role present in the config's ``series`` list defines the grid every other scan is
resampled and registered onto.
"""

from __future__ import annotations

import csv
import hashlib
import os
import re
from pathlib import Path

ROLES = {
    "sag_fs": "Sagittal fat-sat",
    "cor": "Coronal",
    "sag_3d": "Sagittal 3D (DESS)",
}

# OAI series descriptions are "<FAMILY>_<RIGHT|LEFT>"
OAI_FAMILY = {"SAG_IW_TSE": "sag_fs", "COR_IW_TSE": "cor", "SAG_3D_DESS": "sag_3d", "SAG_3D_DESS_WE": "sag_3d"}

# OAI visits: 3DReasonKnee's "time" folder and image03's "visit" column
OAI_VISITS = {"00M": "V00", "12M": "V01", "18M": "V02", "24M": "V03", "30M": "V04", "36M": "V05",
              "48M": "V06", "72M": "V08", "96M": "V10"}

FAT_SUPPRESSED = re.compile(r"\b(FS|FAT ?SAT|FATSAT|FAT ?SUP\w*|SPAIR|SPIR|STIR|TIRM|DIXON W|WATER|WE|FSE FS|IW FS|PD FS|T2 FS)\b")
GRADIENT_3D = re.compile(r"\b(DESS|3D ?GRE|3D ?FLASH|WATS|FLASH 3D|MEDIC|3D ?SPGR|SPGR)\b")
NOT_USEFUL = re.compile(r"\b(LOC|LOCALI[SZ]ER|SCOUT|SURVEY|CAL|CALIBRATION|MAP|T2 ?MAP|MPR|PROJ\w*|DWI|DIFF\w*|ADC|SUB)\b")


def oai_role(description: str) -> tuple[str, str] | None:
    """(role, side) for an OAI series description such as 'SAG_IW_TSE_RIGHT', else None."""
    d = (description or "").strip().upper()
    for family, role in OAI_FAMILY.items():
        m = re.fullmatch(re.escape(family) + r"_(RIGHT|LEFT)", d)
        if m:
            return role, m.group(1)[0]
    return None


def clinical_role(description: str, plane: str) -> str | None:
    """The role a clinical series can play, from its plane and description (best effort)."""
    d = " " + re.sub(r"[_\-/.,()]+", " ", (description or "").upper()) + " "
    if NOT_USEFUL.search(d):
        return None
    if plane == "sagittal":
        if GRADIENT_3D.search(d):
            return "sag_3d"
        if FAT_SUPPRESSED.search(d) and "T1" not in d.split():
            return "sag_fs"
        return None
    if plane == "coronal":
        return "cor"
    return None


def assign(found: list[dict], roles: list[str], side: str | None = None) -> dict[str, dict]:
    """Pick one series per role from ``imaging.scan_dicom`` output.

    OAI descriptions are matched exactly; anything else by plane and description. Within a role a
    non-fat-suppressed coronal is preferred (as in OAI), then thinner slices, then more slices.
    """
    cands: dict[str, list[tuple[tuple, dict]]] = {r: [] for r in roles}
    for s in found:
        hit = oai_role(s["description"])
        if hit:
            role, s_side = hit
            if side and s_side != side:
                continue
            exact = 0
        else:
            role, exact = clinical_role(s["description"], s["plane"]), 1
        if role not in cands:
            continue
        fs_cor = role == "cor" and bool(FAT_SUPPRESSED.search(" " + s["description"].upper().replace("_", " ") + " "))
        cands[role].append(((exact, fs_cor, s.get("thickness") or 99, -s.get("slices", 0)), s))
    return {r: sorted(c, key=lambda x: x[0])[0][1] for r, c in cands.items() if c}


# ---------------------------------------------------------------- OAI on disk


def index_oai_headers(root: Path, log=None) -> dict[tuple[str, str], list[dict]]:
    """Every OAI series folder under ``root``, keyed by (participant, study date), from one DICOM header each.

    Works whatever the folder layout of the downloaded and unpacked archives. Entries: path, role, side,
    description.
    """
    from .imaging import _read_dicom_header, NOT_DICOM

    out: dict[tuple[str, str], list[dict]] = {}
    n = 0
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if not d.startswith(".")]
        files = [f for f in filenames if not f.startswith(".") and Path(f).suffix.lower() not in NOT_DICOM]
        if not files:
            continue
        ds = None
        for f in sorted(files)[:3]:
            ds = _read_dicom_header(Path(dirpath) / f)
            if ds is not None:
                break
        if ds is None:
            continue
        desc = str(getattr(ds, "SeriesDescription", "") or "")
        hit = oai_role(desc)
        if not hit:
            continue
        key = (str(getattr(ds, "PatientID", "") or "").strip(), str(getattr(ds, "StudyDate", "") or "").strip())
        out.setdefault(key, []).append({"path": Path(dirpath), "role": hit[0], "side": hit[1], "description": desc})
        n += 1
    if log:
        log(f"  {n} OAI series of the wanted kinds in {len(out)} studies")
    return out


def oai_roles_for(index: dict, patient: str, date: str, side: str) -> dict[str, Path]:
    return {e["role"]: e["path"] for e in index.get((str(patient), str(date)), []) if e["side"] == side}


# ---------------------------------------------------------------- what to download from NDA


def download_list(image03: Path, out: Path, roles: list[str], visits: list[str] | None = None,
                  participants: set[str] | None = None, knees: set[tuple[str, str, str]] | None = None,
                  subset: dict[str, tuple[set, int]] | None = None, package_files: Path | None = None) -> int:
    """From NDA's image03 manifest of the OAI collection, the archives of the wanted series only.

    NDA stores OAI images as one archive per series, so there is no need to download whole visits. Writes
    ``<out>.txt`` (one s3 address per line, for NDA's download tool) and ``<out>.csv`` (what each one is).
    ``knees``, if given, keeps only these (participant, image03 visit such as V00, side R/L), e.g. the knees
    3DReasonKnee has grades for (see :func:`reasonknee_knees`). ``subset`` maps a split name to (its knees, how
    many to take), for a small first run: only knees with every wanted series are taken, in a fixed shuffled
    order, so a larger subset later contains the smaller one. image03 may give a path inside the
    package instead of an s3 address; ``package_files`` (the file list NDA's tool keeps for the package) is then
    used to look the address up. Returns the number of series selected.
    """
    want_family = {f for f, r in OAI_FAMILY.items() if r in roles}
    want_visit = {OAI_VISITS.get(v.upper(), v.upper()) for v in visits} if visits else None
    rows = []
    with open(image03, newline="", encoding="utf-8-sig") as fh:
        reader = csv.reader(fh, delimiter="\t")
        header = next(reader)
        col = {h.strip().strip('"'): i for i, h in enumerate(header)}
        need = ("image_description", "image_file", "src_subject_id", "visit")
        missing = [c for c in need if c not in col]
        if missing:
            raise ValueError(f"{image03} is missing columns {missing}; is it NDA's image03 manifest?")
        for line in reader:
            if len(line) < len(header) or line[col["image_description"]].strip().lower() == "image description":
                continue  # NDA repeats the column titles as a second row
            desc = line[col["image_description"]].strip().upper()
            family, _, side = desc.rpartition("_")
            if family not in want_family or side not in ("RIGHT", "LEFT"):
                continue
            visit = line[col["visit"]].strip().upper()
            if want_visit and visit not in want_visit:
                continue
            pid = line[col["src_subject_id"]].strip()
            if participants and pid not in participants:
                continue
            if knees is not None and (pid, visit, side[0]) not in knees:
                continue
            rows.append({"participant": pid, "visit": visit, "description": desc, "role": OAI_FAMILY[family],
                         "side": side[0], "s3": line[col["image_file"]].strip()})
    seen, uniq = set(), []
    for r in rows:
        if r["s3"] not in seen:
            seen.add(r["s3"])
            uniq.append(r)
    if subset is not None:
        have: dict[tuple, set] = {}
        for r in uniq:
            have.setdefault((r["participant"], r["visit"], r["side"]), set()).add(r["role"])
        keep = set()
        for members, n in subset.values():
            full = [k for k in members if have.get(k, set()) >= set(roles)]
            full.sort(key=lambda k: hashlib.md5("/".join(k).encode()).hexdigest())
            keep.update(full[:n])
        uniq = [r for r in uniq if (r["participant"], r["visit"], r["side"]) in keep]
    if package_files is not None and any(not r["s3"].startswith("s3://") for r in uniq):
        address = package_addresses(package_files, {_tail(r["s3"]) for r in uniq})
        for r in uniq:
            if not r["s3"].startswith("s3://"):
                r["s3"] = address.get(_tail(r["s3"]), r["s3"])
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".txt").write_text("".join(r["s3"] + "\n" for r in uniq))
    with open(out.with_suffix(".csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["participant", "visit", "description", "role", "side", "s3"])
        w.writeheader()
        w.writerows(uniq)
    return len(uniq)


def _tail(path: str) -> str:
    """<participant>/<date>/<series>.tar.gz, which names an OAI archive wherever it is stored."""
    return "/".join(path.strip().split("/")[-3:])


def package_addresses(package_files: Path, wanted: set[str]) -> dict[str, str]:
    """s3 address of each wanted archive, from NDA's package_file_metadata_<package>.txt."""
    out = {}
    with open(package_files, newline="", encoding="utf-8-sig") as fh:
        reader = csv.reader(fh)
        header = [h.strip().lower() for h in next(reader)]
        if "nda_s3_url" not in header:
            raise ValueError(f"{package_files} has no nda_s3_url column; its columns are {header}")
        i = header.index("nda_s3_url")
        j = header.index("download_alias") if "download_alias" in header else i
        for line in reader:
            if len(line) <= max(i, j):
                continue
            for k in (_tail(line[i]), _tail(line[j])):
                if k in wanted:
                    out.setdefault(k, line[i].strip())
    return out


def reasonknee_knees(split_files: list[Path]) -> set[tuple[str, str, str]]:
    """(participant, image03 visit, side) of every knee in 3DReasonKnee's split files."""
    import pandas as pd

    out = set()
    for f in split_files:
        df = pd.read_csv(f, dtype=str)
        for pid, time, ks in zip(df.patient_id, df.time, df.knee_side):
            visit = OAI_VISITS.get(str(time).strip().upper(), str(time).strip().upper())
            side = "R" if str(ks).strip() in ("1", "R", "RIGHT") else "L"
            out.add((str(pid).strip(), visit, side))
    return out


def unpack_archives(archives: Path, out: Path, log=None) -> int:
    """Unpack every .tar.gz / .zip under ``archives`` into ``out``, one folder per archive. Resumable."""
    import tarfile
    import zipfile

    archives, out = Path(archives), Path(out)
    n = 0
    for p in sorted(archives.rglob("*")):
        if not p.is_file() or not (p.name.endswith((".tar.gz", ".tgz", ".tar")) or p.suffix == ".zip"):
            continue
        dest = out / p.relative_to(archives).with_suffix("").with_suffix("")
        done = dest / ".unpacked"
        if done.exists():
            continue
        dest.mkdir(parents=True, exist_ok=True)
        if p.suffix == ".zip":
            with zipfile.ZipFile(p) as z:
                z.extractall(dest)
        else:
            with tarfile.open(p) as t:
                t.extractall(dest, filter="data")
        done.write_text("")
        n += 1
        if log and n % 200 == 0:
            log(f"  unpacked {n}")
    return n
