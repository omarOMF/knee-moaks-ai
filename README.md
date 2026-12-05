# Knee MOAKS AI

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/omarOMF/knee-moaks-ai/blob/main/notebooks/knee_moaks_ai_colab.ipynb)

Automated MOAKS scoring of knee MRI. Give it a knee scan and it returns every MOAKS item it was trained on. Each item comes with:

- a grade,
- a probability,
- a heat map of where in the knee the grade came from.

It also writes an interactive report and a CSV in the same layout as the Knee MOAKS plugin for Weasis.

It is trained on the Osteoarthritis Initiative (OAI): about 8,000 OAI knee MRIs that expert readers scored with MOAKS. Every scan also has a map of the MOAKS subregions, made by the 3DReasonKnee project (Rajpurkar lab, CC BY 4.0).

> **Status:** the code runs end to end. It is tested on synthetic knees here and in CI on every change. It has not been trained on OAI yet, so there are no real results yet. This is a research prototype, not for clinical use.

## How it works

```
OAI sagittal 3D DESS ──► standardize ──► 2.5D CNN ──► feature volume
                         (orientation,                 │
                          left→right,                  ├─► segmentation head: 23 MOAKS regions
                          0.7 mm grid,                 │      (trained on 3DReasonKnee masks)
                          intensity)                   │
                                                       └─► one attention query per MOAKS item,
                                                           restricted to that item's region
                                                           ──► grade + heat map
```

* **Reads like a radiologist.** The network first finds the MOAKS regions: 15 bone subregions, both menisci, the cruciates, the patellar tendon, Hoffa's fat pad and the effusion recess. Then it grades each item only from voxels inside that item's region. For example, the BML in the medial femur central subregion is graded from that subregion alone.
* **Explainable by construction.** The heat map in the report is the attention weighting the grade was computed from, not a separate saliency map added afterwards.
* **Same split as the published benchmarks.** It uses 3DReasonKnee's subject-disjoint train/val/test split, so test results can be compared with:
  - 3DReasonKnee (2025): exact-grade accuracy 0.61;
  - Knee3DVLM (2026): macro AUC 0.79 over 57 normal/abnormal targets.
  
  Both are vision-language models.
* **Fits the reading workflow.** `knee_moaks_long.csv` uses the Weasis plugin's columns and item ids, with reader `AI`. Suggested grades can be compared with, or loaded alongside, a human read.

## Try it in Google Colab

Click **Open in Colab** above, then run the cells from top to bottom. The notebook installs everything, shows a real knee with its MOAKS subregions, and fits those subregions onto your own knee from an uploaded DICOM zip. Upload only de-identified research scans that you're allowed to process in the cloud.

On your own computer, the same step is:

```bash
pip install git+https://github.com/omarOMF/knee-moaks-ai
kneemoaks-ai regions --input my_knee_study.zip --out my-knee --open
```

## Quick look, no data needed

```bash
pip install -e .
kneemoaks-ai demo --open
```

The demo makes 60 synthetic knees in the exact OAI and 3DReasonKnee file formats, then runs every step on them: conversion, training, evaluation, and scoring one held-out knee from its DICOM folder. It then opens the report. On a laptop CPU it takes about 10 to 20 minutes.

The synthetic knees are geometric phantoms. Their only purpose is to prove that the machinery works.

## See it on a real knee, no data needed

```bash
git clone --depth 1 https://github.com/mhalle/spl-knee-atlas
pip install pynrrd
python examples/real_knee_regions.py spl-knee-atlas out/
```

This draws the MOAKS subregions on a real knee MRI from Harvard's SPL Knee Atlas, using the atlas's expert anatomy labels. It opens in the same interactive report. These are the regions the model learns to find before it grades.

## Training on OAI

You need:

1. **OAI access through the NIMH Data Archive (NDA).** Download the OAI image packages that hold the sagittal 3D DESS series for the scans in 3DReasonKnee's split files (`data/split_files/*.csv` lists patient, visit, date and series folder).
   - Baseline is image package `0.C.2`.
   - Start with baseline only if disk is tight: one DESS series is about 47 MB of DICOM.
   - The cache this tool builds is about 6 MB per scan.
2. **The 3DReasonKnee release** (`huggingface.co/datasets/rajpurkarlab/3DReasonKnee`):
   - `data/split_files`
   - `data/generate_data` (the MOAKS grades)
   - `data/masks_aa` and `data/masks_ab`, joined with:
     ```bash
     cat masks_aa masks_ab > masks.zip && unzip masks.zip
     ```
3. **An NVIDIA GPU.** 24 GB or more for `configs/default.yaml`; 12–16 GB for `configs/small_gpu.yaml`. A rented cloud GPU works.

```bash
pip install -e .

# 1. check the labels and see which MOAKS items have enough cases to learn
kneemoaks-ai inspect --reasonknee /data/3DReasonKnee/data

# 2. convert and cache the scans (try --limit 50 first)
kneemoaks-ai prepare --reasonknee /data/3DReasonKnee/data --oai /data/OAI \
    --masks /data/3DReasonKnee/masks --out work --config configs/default.yaml --workers 8

# 3. look at any prepared scan with its OAI reference grades and regions (no model, no GPU)
kneemoaks-ai show --work work --study 0 --out reference --open

# 4. train (about 1–2 h per 10 epochs on one A100 with all ~6,000 training scans)
kneemoaks-ai train --work work --out runs/r34

# 5. held-out results with participant-level bootstrap confidence intervals
kneemoaks-ai evaluate --work work --checkpoint runs/r34/best.pt

# 6. score any knee: an OAI or other DICOM folder, or a NIfTI file
kneemoaks-ai predict --checkpoint runs/r34/best.pt --input /path/to/study --out report_9001695 --open
```

`evaluate` writes three files:
- `summary.md`: per-category tables, plus the published OAI results for context;
- `metrics_per_target.csv`: AUC, sensitivity, specificity, balanced accuracy, exact-grade accuracy and weighted kappa for every MOAKS item;
- `roc_by_category.png`.

## The report

A single HTML file that opens offline in any browser:

* A tri-planar viewer (sagittal, coronal and axial) with the model's MOAKS regions in colour, and the heat map of the selected finding.
* The knee map from the Weasis plugin, coloured by predicted grade. Click a subregion to jump to its finding.
* Every MOAKS item, grouped like the plugin's eight structures plus the whole knee. Each shows the predicted grade, the probability of being abnormal, and the full grade distribution.
* The held-out test performance of the model that produced it.

## What to expect

From the literature and the size of the data:

* **Within reach:** effusion-synovitis, Hoffa-synovitis, larger BMLs, osteophytes, ACL tears and meniscal tears.
* **Hard:** small cartilage defects, BML number and percentage, and rare items. Items with fewer than 10 abnormal training cases are listed but not modeled.
* **Different scans:** the model only knows OAI DESS. Routine clinical knee protocols (2D PD/T2 fat-sat) need fine-tuning on locally scored scans before use. The Weasis plugin can produce those scores.

## Layout

| File | What it does |
|---|---|
| `kneemoaks_ai/regions.py` | 3DReasonKnee mask labels, model regions, MOAKS targets, Weasis plugin item mapping |
| `kneemoaks_ai/labels.py` | Streams the 3DReasonKnee question files into a target table |
| `kneemoaks_ai/imaging.py` | Finds OAI series, converts DICOM (dicom2nifti, as 3DReasonKnee did), standardizes volumes |
| `kneemoaks_ai/prepare.py` | Builds the cache |
| `kneemoaks_ai/model.py` | KneeMoaksNet |
| `kneemoaks_ai/train.py`, `evaluate.py`, `metrics.py` | Training and agreement statistics |
| `kneemoaks_ai/predict.py`, `report.py` | Scoring one knee, the HTML report, the plugin CSV |
| `kneemoaks_ai/synthetic.py` | Synthetic knees in OAI and 3DReasonKnee formats, for tests and the demo |

## Data terms and credit

- **OAI:** images and MOAKS reads are used under the NDA data use agreement. Neither data nor trained weights derived from them should be shared outside its terms.
- **3DReasonKnee:** masks and labels are CC BY 4.0. Cite: Sambara et al., *3DReasonKnee: Advancing Grounded Reasoning in Medical Vision Language Models*, arXiv:2510.20967.
- **This code:** MIT.
