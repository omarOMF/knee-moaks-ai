import json

import numpy as np

from kneemoaks_ai import labels, regions

# Item ids of the Weasis plugin (src/main/java/kneemoaks/model/Moaks.java)
SUBS = ["PM", "PL", "MFa", "MFc", "MFp", "LFa", "LFc", "LFp", "MTa", "MTc", "MTp", "LTa", "LTc", "LTp", "TSS"]
OSTS = ["OstTrM", "OstTrL", "OstFCM", "OstFCL", "OstFPM", "OstFPL", "OstPS", "OstPI", "OstPM", "OstPL", "OstTM", "OstTL"]
PLUGIN_ITEMS = (
    {f"cart.{s}" for s in SUBS if s != "TSS"}
    | {f"bml.{s}" for s in SUBS}
    | {f"ost.{o}" for o in OSTS}
    | {f"men.{m}" for m in ["MM-AH", "MM-B", "MM-PH", "LM-AH", "LM-B", "LM-PH"]}
    | {"ext.MM-med", "ext.MM-ant", "ext.LM-lat", "ext.LM-ant"}
    | {"syn.effusion", "syn.hoffa", "lig.ACL", "lig.PCL", "lig.PT"}
    | {f"peri.{p}" for p in ["PES", "ITB", "POP", "IPB", "PPB", "GTF", "GCR", "GOT"]}
)

# Region keys and fields as 3DReasonKnee writes them
EXAMPLE_KEYS = (
    [(f"femur_{s}_{p}_BML", f) for s in ("medial", "lateral") for p in ("trochlea", "central", "posterior")
     for f in ("Size_of_BML_(including_cyst)", "Number_of_BML_within_subregion", "%_of_lesion_that_is_BML_(excluding_cyst)")]
    + [(f"tibia_{s}_{p}_BML", "Size_of_BML_(including_cyst)") for s in ("medial", "lateral") for p in ("anterior", "central", "posterior")]
    + [("tibia_subspinous_BML", "Size_of_BML_(including_cyst)"), ("patella_medial_BML", "Size_of_BML_(including_cyst)")]
    + [(f"{b}_cartilage_lesion", f) for b in ("patella_medial", "patella_lateral", "femur_medial_trochlea", "femur_lateral_central",
                                              "tibia_medial_anterior", "tibia_lateral_posterior") for f in ("size", "depth")]
    + [(f"{o}_osteophyte", "grade") for o in ("patella_superior", "patella_inferior", "patella_medial", "patella_lateral",
                                             "femur_medial_anterior", "femur_lateral_anterior", "femur_medial_central",
                                             "femur_lateral_central", "femur_medial_posterior", "femur_lateral_posterior",
                                             "tibia_medial", "tibia_lateral")]
    + [("Hoffa-Synovitis", "grade"), ("effusion-synovitis", "grade"), ("medial_meniscus_anterior_extrusion", "grade"),
       ("medial_meniscus_posterior_morphology", "morphology"), ("ACL", "Complete_Tear?"),
       ("ACL", "Associated_with_BML/cyst_at_site_of_insertion_or_origin?"), ("ACL", "ACL_Repair"),
       ("PCL", "Complete_Tear?"), ("Patellar_Tendon", "Signal_abnormality"), ("pes_anserine_bursitis_presence", "grade"),
       ("popliteal_cyst_presence", "grade"), ("prepatellar_bursitis_presence", "grade")]
)


def test_every_mask_label_has_a_region():
    for lid, name in regions.MASK_LABELS.items():
        seg = regions.MASK_TO_SEG[lid]
        assert seg == regions.IGNORE or 0 <= seg < len(regions.SEG_CLASSES), name
    # every model region is reachable from some mask label
    reached = {v for v in regions.MASK_TO_SEG.values() if v != regions.IGNORE}
    assert reached == set(range(len(regions.SEG_CLASSES)))


def test_lesion_labels_fold_into_their_subregion():
    S = regions.SEG_INDEX
    assert regions.mask_label_to_seg("femur_medial_central_bml") == S["medial_central_femur"]
    assert regions.mask_label_to_seg("femur_lateral_anterior_osteophyte") == S["lateral_trochlea_femur"]
    assert regions.mask_label_to_seg("tibia_medial_anterior_cartilage_lesion") == S["tibia_medial_anterior"]
    assert regions.mask_label_to_seg("tibia_subspinous_bml") == S["tibia_subspinous"]
    assert regions.mask_label_to_seg("medial_meniscus_posterior_morphology") == S["medial_meniscus_posterior"]
    assert regions.mask_label_to_seg("patella_superior_osteophyte") == regions.IGNORE


def test_targets_have_regions_and_plugin_items():
    for key, field in EXAMPLE_KEYS:
        roi = regions.roi_of(key)
        assert all(r in regions.SEG_INDEX or r in (regions.GLOBAL, regions.KNEE) for r in roi), key
        pf = regions.plugin_field(key, field)
        if key == "ACL" and field.startswith("ACL_Repair"):
            assert pf.field == "repair"
        assert pf is not None, (key, field)
        assert pf.item_id in PLUGIN_ITEMS, pf
        assert regions.structure_of(key) in {s[0] for s in regions.STRUCTURES} | {"WHOLE"}


def test_plugin_values():
    PF = regions.PluginField
    assert regions.plugin_value(PF("cart.MFc", "score"), {"size": 2, "depth": 1}) == "2.1"
    assert regions.plugin_value(PF("cart.MFc", "score"), {"size": 1, "depth": 3}) == "1.1"
    assert regions.plugin_value(PF("cart.MFc", "score"), {"size": 0, "depth": 2}) == "0.0"
    assert regions.plugin_value(PF("bml.MFc", "size"), {"v": 3}) == "3"
    assert regions.plugin_value(PF("lig.ACL", "tear"), {"v": 1}) == "1"
    assert regions.plugin_value(PF("lig.ACL", "assoc"), {"v": 0}) == "no"
    assert regions.plugin_value(PF("peri.POP", "present"), {"v": 1}) == "present"
    assert regions.plugin_value(PF("men.MM-PH", "morph"), {"v": 0}) == ""
    assert regions.plugin_value(PF("men.MM-PH", "morph"), {"v": 3}) is None


def test_parse_3dreasonknee_records():
    raw = ('{"bounding_box":[77,109,266,325,191,304],"final_diagnosis":{"patella_medial_BML":'
           '{"Size_of_BML_(including_cyst)":0,"Number_of_BML_within_subregion":0,"%_of_lesion_that_is_BML_(excluding_cyst)":0}}}')
    d = labels.parse_diagnosis(raw)
    assert d == {"patella_medial_BML": {"Size_of_BML_(including_cyst)": 0, "Number_of_BML_within_subregion": 0,
                                         "%_of_lesion_that_is_BML_(excluding_cyst)": 0}}
    assert labels.parse_diagnosis("Answer: " + json.dumps({"ACL": {"Complete_Tear?": 1}}) + " done") == {"ACL": {"Complete_Tear?": 1}}
    assert labels.study_id_from_image("/data/images/9010308/00M/20040915_10243212_1.nii.gz") == "9010308/00M/20040915_10243212_1"
    row = {"patient_id": "9010308", "time": "00M", "study_folder": "20040915", "series_folder": "10243212", "knee_side": "1"}
    assert labels.study_id_from_split_row(row) == "9010308/00M/20040915_10243212_1"
    assert labels.to_int("2") == 2 and labels.to_int(True) == 1 and labels.to_int("yes") == 1 and labels.to_int("x") is None


def test_decision_rule():
    from kneemoaks_ai.metrics import decide

    p = np.array([[0.7, 0.1, 0.15, 0.05], [0.3, 0.1, 0.5, 0.1], [0.55, 0.05, 0.1, 0.3]])
    assert decide(p, 0.5).tolist() == [0, 2, 0]
    assert decide(p, 0.4).tolist() == [0, 2, 3]
