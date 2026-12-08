# Knee MOAKS AI

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/omarOMF/knee-moaks-ai/blob/main/notebooks/knee_moaks_ai_colab.ipynb)

Automated MOAKS scoring of knee MRI. Give it a knee scan and it returns every MOAKS item it was trained on. Each item comes with:

- a grade,
- a probability,
- a heat map of where in the knee the grade came from, and its position in scanner coordinates,
- which of the knee's scans the grade was read from.

The results are written as `moaks.json` and `moaks.csv`, which any viewer or database can read, and as a self-contained interactive report. A CSV for the Knee MOAKS plugin for Weasis is one optional export.

It is trained on the Osteoarthritis Initiative (OAI): about 8,000 OAI knee MRIs that expert readers scored with MOAKS. Every scan also has a map of the MOAKS subregions, made by the 3DReasonKnee project (Rajpurkar lab, CC BY 4.0).

> **Status:** the code runs end to end. It is tested on synthetic knees here and in CI on every change. It has not been trained on OAI yet, so there are no real results yet. This is a research prototype, not for clinical use.

## How it works

```
sagittal fat-suppressed ─┐                      same 2.5D CNN    a gate per location
coronal                  ├─► one 0.7 mm grid ──► reads each  ──► weighs the scans ──► feature volume
sagittal DESS (optional) ┘   (registered to the                                        │
                              fat-suppressed scan)            segmentation head ◄─────┤ 23 MOAKS regions
                                                              (3DReasonKnee masks,     │
                                                               moved from DESS)        │
                                                                                       └─► one attention query per
                                                                                           MOAKS item, restricted to
                                                                                           that item's region
                                                                                           ──► grade + heat map
```

* **Reads the scans MOAKS readers use.** MOAKS readers grade bone marrow lesions, effusion and the menisci mostly on fat-suppressed fluid-sensitive scans; DESS shows marrow lesions poorly (Hunter et al. 2011). The model reads OAI's sagittal fat-suppressed and coronal TSE scans, and DESS when there is one. Clinical studies rarely have DESS, so in training each scan is sometimes hidden and the model learns to read whatever is there.
* **Uses 3DReasonKnee's outlines without redrawing them.** They were drawn on DESS. Every scan of a session is put on the fat-suppressed scan's grid and registered to it rigidly (the knee moves a little between sequences), and the outlines follow the DESS transform.

* **Grades each item in its own region.** The network first finds the MOAKS regions: 15 bone subregions, both menisci, the cruciates, the patellar tendon, Hoffa's fat pad and the effusion recess. Then it grades each item only from voxels inside that item's region. For example, the BML in the medial femur central subregion is graded from that subregion alone.
* **Explainable by construction.** The heat map shows, for each finding, how much each location added to the predicted grade over normal. It is an exact split of the location-dependent part of the grade's score, not a saliency map added afterwards. The report also shows how much each scan counted at the strongest evidence.
* **Same split as the published benchmarks.** It uses 3DReasonKnee's subject-disjoint train/val/test split, so test results can be compared with:
  - 3DReasonKnee (2025): exact-grade accuracy 0.61;
  - Knee3DVLM (2026): macro AUC 0.79 over 57 normal/abnormal targets.
  
  Both are vision-language models.
* **Not tied to a viewer.** `moaks.json` holds every item with its grade, probabilities, the scanner position (DICOM patient coordinates) of its heat-map peak, and the share of each scan. `exports/weasis_knee_moaks_long.csv` is the same read in the Weasis plugin's layout; other viewers need only another small adapter.
* **Judged against the readers themselves.** Besides AUC and accuracy, `evaluate` puts the model's weighted kappa with the OAI readers next to the kappa between two expert MOAKS readers, feature by feature. Where experts disagree with each other, a model trained on their grades can't be expected to do better.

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

The demo makes 120 synthetic knees in the exact OAI and 3DReasonKnee file formats, each with a DESS, a fat-suppressed sagittal and a coronal series that are slightly out of line, then runs every step on them: finding the series, registration, training, evaluation, and scoring one held-out knee from its DICOM folder. It then opens the report. On a laptop CPU it takes under an hour.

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

1. **OAI images through the NIMH Data Archive (NDA).** NDA stores OAI images as one archive per series, so only the three series per knee are needed, not whole visits:
   ```bash
   kneemoaks-ai oai-list --image03 image03.txt --reasonknee /data/3DReasonKnee/data --visits 00M --out oai_series
   # give oai_series.txt to NDA's download tool, then
   kneemoaks-ai oai-unpack --archives /data/oai_downloads --out /data/OAI
   ```
   - One DESS series is about 47 MB of DICOM; the three series of a knee about 70 MB.
   - The cache this tool builds is about 15 MB per knee with three scans.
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

# 2. find each knee's three scans, register them, cache them (try --limit 50 first)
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

`evaluate` writes four files:
- `summary.md`: per-category tables, agreement next to two expert readers' agreement, and the published OAI results for context;
- `metrics_per_target.csv`: AUC, sensitivity, specificity, balanced accuracy, exact-grade accuracy and weighted kappas for every MOAKS item;
- `agreement_vs_readers.csv`;
- `roc_by_category.png`.

No participant's knees are in more than one of training, validation and test.

`predict` writes `moaks.json`, `moaks.csv`, `report.html` and `exports/weasis_knee_moaks_long.csv`.

## The report

A single HTML file that opens offline in any browser:

* A tri-planar viewer (sagittal, coronal and axial) with the model's MOAKS regions in colour, and the heat map of the selected finding. A switch shows each of the knee's scans on the same grid.
* For the selected finding, which scans the model read it from.
* A knee map coloured by predicted grade. Click a subregion to jump to its finding.
* Buttons that save the read as MOAKS JSON or CSV.
* Every MOAKS item, grouped like the plugin's eight structures plus the whole knee. Each shows the predicted grade, the probability of being abnormal, and the full grade distribution.
* The held-out test performance of the model that produced it.

## What to expect

From the literature and the size of the data:

* **Within reach:** effusion-synovitis, Hoffa-synovitis, larger BMLs, osteophytes, ACL tears and meniscal tears.
* **Hard:** small cartilage defects, BML number and percentage, and rare items. Items with fewer than 10 abnormal training cases are listed but not modeled.
* **Different scans:** OAI's fat-suppressed and coronal TSE scans are close to routine clinical protocols, but OAI is one scanner model at 3T. Clinical scans must be checked against local readers before use, and may need fine-tuning on locally scored knees.

## Layout

| File | What it does |
|---|---|
| `kneemoaks_ai/regions.py` | 3DReasonKnee mask labels, model regions, MOAKS targets, Weasis plugin item mapping |
| `kneemoaks_ai/labels.py` | Streams the 3DReasonKnee question files into a target table |
| `kneemoaks_ai/series.py` | Which scans the model reads, in OAI and clinical studies; the OAI download list |
| `kneemoaks_ai/imaging.py` | Finds series, converts DICOM (dicom2nifti, as 3DReasonKnee did), puts a knee's scans on one grid |
| `kneemoaks_ai/register.py` | Rigid registration of a session's scans |
| `kneemoaks_ai/prepare.py` | Builds the cache |
| `kneemoaks_ai/model.py` | KneeMoaksNet |
| `kneemoaks_ai/train.py`, `evaluate.py`, `metrics.py` | Training and agreement statistics |
| `kneemoaks_ai/predict.py`, `report.py` | Scoring one knee; `moaks.json`/`moaks.csv`, the HTML report, viewer exports |
| `kneemoaks_ai/synthetic.py` | Synthetic knees in OAI and 3DReasonKnee formats, for tests and the demo |

## Data terms and credit

- **OAI:** images and MOAKS reads are used under the NDA data use agreement. Neither data nor trained weights derived from them should be shared outside its terms.
- **3DReasonKnee:** masks and labels are CC BY 4.0. Cite: Sambara et al., *3DReasonKnee: Advancing Grounded Reasoning in Medical Vision Language Models*, arXiv:2510.20967.
- **This code:** MIT.
