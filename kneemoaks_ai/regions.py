"""Anatomy and MOAKS vocabulary.

Three vocabularies meet here:

* the integer labels of the 3DReasonKnee masks (``MASK_LABELS``),
* the regions the network segments and pools over (``SEG_CLASSES``),
* the MOAKS targets, named ``<region key>/<field>`` after 3DReasonKnee's
  ``final_diagnosis`` records (for example ``femur_medial_central_BML/Size_of_BML_(including_cyst)``),
  and the item ids of the Weasis plugin (for example ``bml.MFc`` / ``size``).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# 3DReasonKnee question_files/labels.json
MASK_LABELS: dict[int, str] = {
    0: "background",
    1: "effusion-synovitis",
    2: "femur_lateral_anterior_osteophyte",
    3: "femur_lateral_central_bml",
    4: "femur_lateral_central_cartilage_lesion",
    5: "femur_lateral_central_osteophyte",
    6: "femur_lateral_posterior_bml",
    7: "femur_lateral_posterior_cartilage_lesion",
    8: "femur_lateral_posterior_osteophyte",
    9: "femur_lateral_trochlea_bml",
    10: "femur_lateral_trochlea_cartilage_lesion",
    11: "femur_medial_anterior_osteophyte",
    12: "femur_medial_central_bml",
    13: "femur_medial_central_cartilage_lesion",
    14: "femur_medial_central_osteophyte",
    15: "femur_medial_posterior_bml",
    16: "femur_medial_posterior_cartilage_lesion",
    17: "femur_medial_posterior_osteophyte",
    18: "femur_medial_trochlea_bml",
    19: "femur_medial_trochlea_cartilage_lesion",
    20: "hoffa-synovitis",
    21: "patella_inferior_osteophyte",
    22: "patella_lateral_bml",
    23: "patella_lateral_cartilage_lesion",
    24: "patella_lateral_osteophyte",
    25: "patella_medial_bml",
    26: "patella_medial_cartilage_lesion",
    27: "patella_medial_osteophyte",
    28: "patella_superior_osteophyte",
    29: "tibia_lateral_central_bml",
    30: "tibia_lateral_central_cartilage_lesion",
    31: "tibia_lateral_osteophyte",
    32: "tibia_lateral_posterior_bml",
    33: "tibia_medial_anterior_bml",
    34: "tibia_medial_anterior_cartilage_lesion",
    35: "tibia_medial_central_bml",
    36: "tibia_medial_central_cartilage_lesion",
    37: "tibia_medial_osteophyte",
    38: "tibia_medial_posterior_bml",
    39: "tibia_subspinous_bml",
    40: "acl",
    41: "lateral_meniscus",
    42: "lateral_meniscus_anterior_morphology",
    43: "lateral_meniscus_posterior_morphology",
    44: "medial_meniscus",
    45: "medial_meniscus_anterior_morphology",
    46: "medial_meniscus_posterior_morphology",
    47: "patellar_tendon",
    48: "pcl",
    49: "tibia_cartilage",
    50: "lateral_central_femur",
    51: "lateral_posterior_femur",
    52: "lateral_trochlea_femur",
    53: "medial_central_femur",
    54: "medial_posterior_femur",
    55: "medial_trochlea_femur",
    56: "patella_lateral",
    57: "patella_medial",
    58: "tibia_lateral_anterior",
    59: "tibia_lateral_central",
    60: "tibia_lateral_posterior",
    61: "tibia_medial_anterior",
    62: "tibia_medial_central",
    63: "tibia_medial_posterior",
    64: "tibia_subspinous",
}
LABEL_ID = {v: k for k, v in MASK_LABELS.items()}

# What the network segments. Lesion labels fold into the region they sit in.
SEG_CLASSES: list[str] = [
    "background",
    "medial_trochlea_femur",
    "lateral_trochlea_femur",
    "medial_central_femur",
    "lateral_central_femur",
    "medial_posterior_femur",
    "lateral_posterior_femur",
    "patella_medial",
    "patella_lateral",
    "tibia_medial_anterior",
    "tibia_medial_central",
    "tibia_medial_posterior",
    "tibia_lateral_anterior",
    "tibia_lateral_central",
    "tibia_lateral_posterior",
    "tibia_subspinous",
    "medial_meniscus",
    "lateral_meniscus",
    "acl",
    "pcl",
    "patellar_tendon",
    "tibia_cartilage",
    "effusion",
    "hoffa",
    # "medial_meniscus" and "lateral_meniscus" above are the bodies
    "medial_meniscus_anterior",
    "medial_meniscus_posterior",
    "lateral_meniscus_anterior",
    "lateral_meniscus_posterior",
]
SEG_INDEX = {n: i for i, n in enumerate(SEG_CLASSES)}
IGNORE = 255

# Display names and colours for the report
SEG_DISPLAY = {
    "medial_trochlea_femur": ("Medial trochlea", "#5E9CF5"),
    "lateral_trochlea_femur": ("Lateral trochlea", "#7FB7FF"),
    "medial_central_femur": ("Medial femur, central", "#3478F6"),
    "lateral_central_femur": ("Lateral femur, central", "#64A8FF"),
    "medial_posterior_femur": ("Medial femur, posterior", "#2458C6"),
    "lateral_posterior_femur": ("Lateral femur, posterior", "#4E8FE6"),
    "patella_medial": ("Medial patella", "#BF5AF2"),
    "patella_lateral": ("Lateral patella", "#DA8FFF"),
    "tibia_medial_anterior": ("Medial tibia, anterior", "#30B0A0"),
    "tibia_medial_central": ("Medial tibia, central", "#2A9D8F"),
    "tibia_medial_posterior": ("Medial tibia, posterior", "#1F7A70"),
    "tibia_lateral_anterior": ("Lateral tibia, anterior", "#63D3C0"),
    "tibia_lateral_central": ("Lateral tibia, central", "#4CC3B0"),
    "tibia_lateral_posterior": ("Lateral tibia, posterior", "#38A896"),
    "tibia_subspinous": ("Tibia, subspinous", "#A2E8DD"),
    "medial_meniscus": ("Medial meniscus, body", "#FFD60A"),
    "lateral_meniscus": ("Lateral meniscus, body", "#FFE45C"),
    "medial_meniscus_anterior": ("Medial meniscus, anterior horn", "#FFB300"),
    "medial_meniscus_posterior": ("Medial meniscus, posterior horn", "#C79A00"),
    "lateral_meniscus_anterior": ("Lateral meniscus, anterior horn", "#FFC94D"),
    "lateral_meniscus_posterior": ("Lateral meniscus, posterior horn", "#D8B23A"),
    "acl": ("ACL", "#FF9F0A"),
    "pcl": ("PCL", "#FF7A00"),
    "patellar_tendon": ("Patellar tendon", "#FFB340"),
    "tibia_cartilage": ("Tibial cartilage", "#E5F1FF"),
    "effusion": ("Effusion", "#64D2FF"),
    "hoffa": ("Hoffa fat pad", "#FF6482"),
}

_FEMUR_PART = {"trochlea": "trochlea", "anterior": "trochlea", "central": "central", "posterior": "posterior"}


def mask_label_to_seg(name: str) -> int:
    """Seg class for a 3DReasonKnee mask label (IGNORE when it has no single region)."""
    if name == "background":
        return SEG_INDEX["background"]
    if name == "effusion-synovitis":
        return SEG_INDEX["effusion"]
    if name == "hoffa-synovitis":
        return SEG_INDEX["hoffa"]
    if name in SEG_INDEX:
        return SEG_INDEX[name]
    m = re.match(r"(lateral|medial)_meniscus(_anterior|_posterior)?", name)
    if m:
        return SEG_INDEX[f"{m.group(1)}_meniscus{m.group(2) or ''}"]
    m = re.match(r"femur_(medial|lateral)_(trochlea|anterior|central|posterior)_", name)
    if m:
        return SEG_INDEX[f"{m.group(1)}_{_FEMUR_PART[m.group(2)]}_femur"]
    m = re.match(r"patella_(medial|lateral)_", name)
    if m:
        return SEG_INDEX[f"patella_{m.group(1)}"]
    m = re.match(r"tibia_(medial|lateral)_(anterior|central|posterior)_", name)
    if m:
        return SEG_INDEX[f"tibia_{m.group(1)}_{m.group(2)}"]
    if name.startswith("tibia_subspinous"):
        return SEG_INDEX["tibia_subspinous"]
    # patella poles and tibial margin osteophytes span several regions
    return IGNORE


MASK_TO_SEG: dict[int, int] = {k: mask_label_to_seg(v) for k, v in MASK_LABELS.items()}


def mask_lut():
    """256-entry lookup table, mask label -> seg class."""
    import numpy as np

    lut = np.full(256, IGNORE, dtype=np.uint8)
    for k, v in MASK_TO_SEG.items():
        lut[k] = v
    return lut


def split_meniscus(seg):
    """Give every meniscus an anterior horn, body and posterior horn, on the shared grid (last axis: anterior to
    posterior). Horns the mask already marks are kept. A meniscus marked as one piece is divided into thirds of its
    front-to-back length. Returns {"medial": "mask" | "thirds", ...}."""
    import numpy as np

    how = {}
    for side in ("medial", "lateral"):
        body, ant, post = (SEG_INDEX[f"{side}_meniscus{x}"] for x in ("", "_anterior", "_posterior"))
        whole = np.isin(seg, (body, ant, post))
        n = int(whole.sum())
        if n == 0:
            continue
        if min((seg == ant).sum(), (seg == post).sum()) >= 0.08 * n:
            how[side] = "mask"
            continue
        w = np.nonzero(whole)[-1]
        lo, hi = np.percentile(w, [1, 99])
        a, b = lo + (hi - lo) / 3, lo + 2 * (hi - lo) / 3
        pos = np.arange(seg.shape[-1])
        part = np.where(pos < a, ant, np.where(pos > b, post, body)).astype(seg.dtype)
        seg[whole] = np.broadcast_to(part, seg.shape)[whole]
        how[side] = "thirds"
    return how


# ---------------------------------------------------------------- targets


GLOBAL = "GLOBAL"  # pool over the whole knee
KNEE = "KNEE"  # pool over everything that is not background


def roi_of(region_key: str) -> tuple[str, ...]:
    """The seg classes a MOAKS target is read from. ``(GLOBAL,)`` when no region fits."""
    k = region_key.lower()
    m = re.match(r"femur_(medial|lateral)_(trochlea|anterior|central|posterior)", k)
    if m:
        return (f"{m.group(1)}_{_FEMUR_PART[m.group(2)]}_femur",)
    m = re.match(r"patella_(medial|lateral)", k)
    if m:
        return (f"patella_{m.group(1)}",)
    if k.startswith("patella_superior") or k.startswith("patella_inferior"):
        return ("patella_medial", "patella_lateral")
    if k.startswith("tibia_subspinous"):
        return ("tibia_subspinous",)
    m = re.match(r"tibia_(medial|lateral)_(anterior|central|posterior)", k)
    if m:
        return (f"tibia_{m.group(1)}_{m.group(2)}",)
    m = re.match(r"tibia_(medial|lateral)", k)
    if m:
        s = m.group(1)
        return (f"tibia_{s}_anterior", f"tibia_{s}_central", f"tibia_{s}_posterior")
    m = re.match(r"(medial|lateral)_meniscus(?:_(anterior|body|posterior|medial|lateral)_(morphology|extrusion))?", k)
    if m:
        body, ant, post = (f"{m.group(1)}_meniscus{x}" for x in ("", "_anterior", "_posterior"))
        if m.group(3) == "morphology":
            return ({"anterior": ant, "body": body, "posterior": post}[m.group(2)],)
        if m.group(3) == "extrusion" and m.group(2) == "anterior":
            return (ant, body)
        return (body, ant, post)
    if k == "acl" or k.startswith("acl_"):
        return ("acl",)
    if k == "pcl" or k.startswith("pcl_"):
        return ("pcl",)
    if k.startswith("patellar_tendon"):
        return ("patellar_tendon",)
    if "hoffa" in k:
        return ("hoffa", "patellar_tendon")
    if "effusion" in k:
        # The effusion label exists only where there is fluid, so it can't be the whole region:
        # read the suprapatellar recess around the patella and trochlea as well.
        return ("effusion", "patella_medial", "patella_lateral", "medial_trochlea_femur", "lateral_trochlea_femur")
    return (GLOBAL,)


def category_of(region_key: str) -> str:
    k = region_key.lower()
    if k.endswith("_bml"):
        return "BML"
    if "cartilage" in k:
        return "Cartilage"
    if "osteophyte" in k:
        return "Osteophyte"
    if "extrusion" in k:
        return "Meniscal extrusion"
    if "meniscus" in k:
        return "Meniscus"
    if k in ("acl", "pcl") or "tendon" in k:
        return "Ligaments and tendon"
    if "synovitis" in k or "effusion" in k:
        return "Synovitis"
    return "Periarticular"


# Plugin subregion codes
_SUB = {
    ("patella", "medial"): "PM",
    ("patella", "lateral"): "PL",
    ("femur", "medial", "trochlea"): "MFa",
    ("femur", "medial", "central"): "MFc",
    ("femur", "medial", "posterior"): "MFp",
    ("femur", "lateral", "trochlea"): "LFa",
    ("femur", "lateral", "central"): "LFc",
    ("femur", "lateral", "posterior"): "LFp",
    ("tibia", "medial", "anterior"): "MTa",
    ("tibia", "medial", "central"): "MTc",
    ("tibia", "medial", "posterior"): "MTp",
    ("tibia", "lateral", "anterior"): "LTa",
    ("tibia", "lateral", "central"): "LTc",
    ("tibia", "lateral", "posterior"): "LTp",
    ("tibia", "subspinous"): "TSS",
}
_OST = {
    "patella_superior": "OstPS",
    "patella_inferior": "OstPI",
    "patella_medial": "OstPM",
    "patella_lateral": "OstPL",
    "femur_medial_anterior": "OstTrM",
    "femur_medial_trochlea": "OstTrM",
    "femur_lateral_anterior": "OstTrL",
    "femur_lateral_trochlea": "OstTrL",
    "femur_medial_central": "OstFCM",
    "femur_lateral_central": "OstFCL",
    "femur_medial_posterior": "OstFPM",
    "femur_lateral_posterior": "OstFPL",
    "tibia_medial": "OstTM",
    "tibia_lateral": "OstTL",
}
_PERI = {
    "pes_anserine": "peri.PES",
    "iliotibial_band": "peri.ITB",
    "popliteal_cyst": "peri.POP",
    "infrapatellar_bursitis": "peri.IPB",
    "prepatellar_bursitis": "peri.PPB",
}


def subregion_code(region_key: str) -> str | None:
    k = region_key.lower()
    m = re.match(r"patella_(medial|lateral)", k)
    if m:
        return _SUB[("patella", m.group(1))]
    m = re.match(r"femur_(medial|lateral)_(trochlea|anterior|central|posterior)", k)
    if m:
        return _SUB[("femur", m.group(1), _FEMUR_PART[m.group(2)])]
    if k.startswith("tibia_subspinous"):
        return "TSS"
    m = re.match(r"tibia_(medial|lateral)_(anterior|central|posterior)", k)
    if m:
        return _SUB[("tibia", m.group(1), m.group(2))]
    return None


@dataclass(frozen=True)
class PluginField:
    item_id: str
    field: str


def plugin_field(region_key: str, field: str) -> PluginField | None:
    """Where a 3DReasonKnee target lands in the plugin's MOAKS sheet (None if nowhere faithful).

    Cartilage ``size`` and ``depth`` both land in ``cart.<sub>`` / ``score`` and are combined by
    :func:`plugin_value`.
    """
    k = region_key.lower()
    f = field.lower()
    if k.endswith("_bml"):
        sub = subregion_code(k)
        if sub is None:
            return None
        if f.startswith("size"):
            return PluginField(f"bml.{sub}", "size")
        if f.startswith("number"):
            return PluginField(f"bml.{sub}", "number")
        if f.startswith("%"):
            return PluginField(f"bml.{sub}", "pct")
        return None
    if k.endswith("cartilage_lesion"):
        sub = subregion_code(k)
        return PluginField(f"cart.{sub}", "score") if sub and sub != "TSS" else None
    if k.endswith("_osteophyte"):
        base = k[: -len("_osteophyte")]
        ost = _OST.get(base)
        return PluginField(f"ost.{ost}", "grade") if ost else None
    m = re.match(r"(medial|lateral)_meniscus_(medial|lateral|anterior)_extrusion", k)
    if m:
        side = "MM" if m.group(1) == "medial" else "LM"
        where = {"medial": "med", "lateral": "lat", "anterior": "ant"}[m.group(2)]
        return PluginField(f"ext.{side}-{where}", "grade")
    m = re.match(r"(medial|lateral)_meniscus_(anterior|body|posterior)_morphology", k)
    if m:
        side = "MM" if m.group(1) == "medial" else "LM"
        horn = {"anterior": "AH", "body": "B", "posterior": "PH"}[m.group(2)]
        return PluginField(f"men.{side}-{horn}", "morph")
    if "effusion" in k:
        return PluginField("syn.effusion", "grade")
    if "hoffa" in k:
        return PluginField("syn.hoffa", "grade")
    if k in ("acl", "pcl"):
        item = f"lig.{k.upper()}"
        if f.startswith("complete_tear"):
            return PluginField(item, "tear")
        if f.startswith("associated"):
            return PluginField(item, "assoc")
        if k == "acl" and "repair" in f:
            return PluginField(item, "repair")
        return None
    if k.startswith("patellar_tendon"):
        return PluginField("lig.PT", "signal")
    for key, item in _PERI.items():
        if k.startswith(key):
            return PluginField(item, "present")
    return None


def plugin_value(pf: PluginField, values: dict[str, int]) -> str | None:
    """Plugin code for a field. ``values`` holds the predicted grade of each source field.

    Returns None when the prediction can't be written faithfully (an abnormal meniscus whose
    morphology code has no plugin flag).
    """
    if pf.field == "score":
        size = int(values.get("size", 0))
        depth = min(int(values.get("depth", 0)), size)
        return f"{size}.{depth if size else 0}"
    v = int(next(iter(values.values())))
    if pf.field == "morph":
        return "" if v == 0 else None
    if pf.field in ("assoc", "repair"):
        return "yes" if v else "no"
    if pf.field == "tear":
        return "1" if v else "0"
    if pf.field in ("signal", "present"):
        return "present" if v else "absent"
    return str(max(0, min(3, v)))


# Plugin names, for the report and the CSV
PLUGIN_CATEGORY = {
    "cart": "Cartilage",
    "bml": "Bone marrow lesion",
    "ost": "Osteophyte",
    "men": "Meniscus",
    "ext": "Meniscal extrusion",
    "syn": "Synovitis",
    "lig": "Ligaments and tendon",
    "peri": "Periarticular",
}

SUBREGION_NAME = {
    "PM": "Medial patella",
    "PL": "Lateral patella",
    "MFa": "Medial trochlea",
    "LFa": "Lateral trochlea",
    "MFc": "Medial femur, central",
    "LFc": "Lateral femur, central",
    "MFp": "Medial femur, posterior",
    "LFp": "Lateral femur, posterior",
    "MTa": "Medial tibia, anterior",
    "MTc": "Medial tibia, central",
    "MTp": "Medial tibia, posterior",
    "LTa": "Lateral tibia, anterior",
    "LTc": "Lateral tibia, central",
    "LTp": "Lateral tibia, posterior",
    "TSS": "Tibia, subspinous",
}

# The eight structures of the plugin's marker card, plus the whole knee
STRUCTURES = [
    ("PAT-M", "Medial patella", ["PM"], ["OstPM", "OstPS", "OstPI"]),
    ("PAT-L", "Lateral patella", ["PL"], ["OstPL"]),
    ("TRO-M", "Medial trochlea", ["MFa"], ["OstTrM"]),
    ("TRO-L", "Lateral trochlea", ["LFa"], ["OstTrL"]),
    ("FEM-M", "Medial femur", ["MFc", "MFp"], ["OstFCM", "OstFPM"]),
    ("FEM-L", "Lateral femur", ["LFc", "LFp"], ["OstFCL", "OstFPL"]),
    ("TIB-M", "Medial tibia", ["MTa", "MTc", "MTp", "TSS"], ["OstTM"]),
    ("TIB-L", "Lateral tibia", ["LTa", "LTc", "LTp"], ["OstTL"]),
]


def structure_of(region_key: str) -> str:
    """Which plugin structure a target belongs to ("WHOLE" for soft tissue)."""
    sub = subregion_code(region_key)
    k = region_key.lower()
    if k.endswith("_osteophyte"):
        ost = _OST.get(k[: -len("_osteophyte")])
        for key, _, _, osts in STRUCTURES:
            if ost in osts:
                return key
    if sub:
        for key, _, subs, _ in STRUCTURES:
            if sub in subs:
                return key
    m = re.match(r"(medial|lateral)_meniscus", k)
    if m:
        return "TIB-M" if m.group(1) == "medial" else "TIB-L"
    return "WHOLE"


_SOFT_NAMES = {
    "hoffa-synovitis": "Hoffa-synovitis",
    "effusion-synovitis": "Effusion-synovitis",
    "patellar_tendon": "Patellar tendon signal",
    "pes_anserine_bursitis_presence": "Pes anserine bursitis",
    "iliotibial_band_signal_presence": "Iliotibial band signal",
    "popliteal_cyst_presence": "Popliteal cyst",
    "infrapatellar_bursitis_presence": "Infrapatellar bursitis",
    "prepatellar_bursitis_presence": "Prepatellar bursitis",
    "ganglion_cyst_presence": "Ganglion cyst",
}
_HORN = {"anterior": "anterior horn", "body": "body", "posterior": "posterior horn"}


def pretty_name(region_key: str, field: str) -> str:
    """Readable label for a target, e.g. 'BML size · Medial femur, central'."""
    k = region_key.lower()
    f = field.lower()
    sub = subregion_code(k)
    where = SUBREGION_NAME.get(sub, "") if sub else ""
    if k.endswith("_bml"):
        what = {"size": "BML size", "number": "BML number", "%": "BML % not cyst"}
        for p, w in what.items():
            if f.startswith(p):
                return f"{w} · {where}"
    if k.endswith("cartilage_lesion"):
        return f"Cartilage {'area' if f == 'size' else 'full-thickness'} · {where}"
    if k.endswith("_osteophyte"):
        ost = _OST.get(k[: -len("_osteophyte")])
        names = {"OstPS": "Patella, superior", "OstPI": "Patella, inferior", "OstPM": "Patella, medial",
                 "OstPL": "Patella, lateral", "OstTrM": "Trochlea, medial", "OstTrL": "Trochlea, lateral",
                 "OstFCM": "Femur, central medial", "OstFCL": "Femur, central lateral",
                 "OstFPM": "Femur, posterior medial", "OstFPL": "Femur, posterior lateral",
                 "OstTM": "Tibia, medial", "OstTL": "Tibia, lateral"}
        return f"Osteophyte · {names.get(ost, k[: -len('_osteophyte')].replace('_', ' '))}"
    m = re.match(r"(medial|lateral)_meniscus_(anterior|body|posterior)_morphology", k)
    if m:
        return f"{m.group(1).capitalize()} meniscus · {_HORN[m.group(2)]}"
    m = re.match(r"(medial|lateral)_meniscus_(medial|lateral|anterior)_extrusion", k)
    if m:
        return f"{m.group(1).capitalize()} meniscus · {m.group(2)} extrusion"
    if k in ("acl", "pcl"):
        name = k.upper()
        if f.startswith("complete_tear"):
            return f"{name} complete tear"
        if f.startswith("associated"):
            return f"{name} · BML or cyst at attachment"
        if "repair" in f:
            return f"{name} reconstruction"
    for key, name in _SOFT_NAMES.items():
        if k.startswith(key):
            return name
    words = re.sub(r"[_\-]+", " ", region_key).strip()
    fld = re.sub(r"[_?]+", " ", field).strip()
    return f"{words[:1].upper() + words[1:]} · {fld}"
