# Plan: automated MOAKS on OAI knee MRI

## Question

Can a model that first localizes each MOAKS subregion and then grades it agree with the OAI's central MOAKS readers on unseen knees?

Two comparisons:
- **Against the readers themselves.** Published MOAKS reliability between readers (Hunter et al., *Osteoarthritis Cartilage* 2011; Roemer et al., *BMC Musculoskelet Disord* 2016) sets the realistic ceiling.
- **Against recent vision-language models on the same knees.** 3DReasonKnee (2025) and Knee3DVLM (2026).

## Data

| Source | What it gives | Terms |
|---|---|---|
| OAI, via NIMH Data Archive | Sagittal 3D DESS images; MOAKS reads (`kMRI_SQ_MOAKS_BICL*`, `kMRI_FNIH_SQ_MOAKS_BICL*`) | OAI data use agreement |
| 3DReasonKnee (`rajpurkarlab/3DReasonKnee`) | MOAKS grades already linked to each DESS series, nnU-Net masks of the MOAKS subregions for every scan, and a subject-disjoint split: 5,977 train / 797 validation / 1,196 test | CC BY 4.0 |

Disk:
- **All visits:** about 375 GB of DICOM for 7,970 series. The cache built from them is about 50 GB.
- **Baseline only:** a good first step at roughly a third of that.

## Method (implemented in this repository)

1. **Standardize each scan:**
   - reorient to RAS and mirror left knees, so medial is always on the same side;
   - resample to 0.7 mm isotropic, 160 × 192 × 192;
   - scale intensity by percentiles.
2. **Encode in 2.5D.** An ImageNet CNN reads 3-slice windows every second slice. Stride-4/8/16 features are fused, then a 3-D block mixes neighbouring slices.
3. **Segment the regions.** A head segments 23 MOAKS regions at stride 4, supervised by 3DReasonKnee's masks.
4. **Grade inside each region.** Each MOAKS target has a learned attention query restricted to its region, and the attended features are classified into that target's grades.
5. **Choose thresholds.** Per-target thresholds are set on validation (Youden). Grade = abnormal if P(abnormal) ≥ threshold, then the most likely abnormal grade.

## Evaluation

Primary:
- per-item AUC (normal vs abnormal), sensitivity, specificity and balanced accuracy at the validation threshold;
- exact-grade agreement and quadratic weighted kappa;
- category means (BML, cartilage, osteophytes, meniscus, ligaments, synovitis, periarticular).

All with 95% CIs from bootstrapping participants.

Ablations, each a one-line config change or a small code change:
- **Pooling:** global pooling instead of region-restricted attention. This tests whether localization matters.
- **Segmentation head:** removed (no mask supervision).
- **Backbone:** ResNet-18, ResNet-34 and ConvNeXt-T.
- **Scans read:** fat-suppressed sagittal + coronal + DESS (default) against DESS alone, and against the two TSE scans alone (the clinical case). The fat-suppressed scan is expected to help BMLs and effusion; Knee3DVLM found that fusing two sequences beat either alone.

Secondary (reader study, small):
- **Design:** about 50 test knees, read with and without the AI's suggested grades (in Weasis with the Knee MOAKS plugin, or any viewer that reads `moaks.json`).
- **Outcomes:** reading time, and agreement with the OAI reference.

## Steps and rough timing

| Step | Work | Time |
|---|---|---|
| 1 | Download 3DReasonKnee, and the three OAI series per knee (`kneemoaks-ai oai-list`; one archive per series) | days (download) |
| 2 | `kneemoaks-ai inspect`, then `prepare --limit 50` to check, then the full `prepare` | 1 day |
| 3 | Baseline training with `configs/default.yaml` | about 1 day on one A100 or similar |
| 4 | Evaluation, ablations, error review in the HTML reports | 1–2 weeks |
| 5 | Reader study with the plugin | 2–3 weeks |
| 6 | Write-up | — |

## Compute

One NVIDIA GPU with 24 GB or more; ResNet-34 at batch size 2 with bf16. A rented A100 or L40S at roughly $1–3 per hour covers a full run for tens of dollars.

The `small_gpu.yaml` settings fit 12–16 GB. Prediction alone runs on a Mac (MPS) or CPU in under a minute per knee.

## Risks

* **Mask quality.** 3DReasonKnee's boxes match expert segmentation with a mean Dice of 0.72, which is enough for pooling regions. The model's own segmentation is supervised by these masks and will inherit their errors.
* **Rare items.** Items with fewer than 10 abnormal training labels are reported but not modeled.
* **Generalization.** OAI's TSE scans resemble clinical PD/T2 fat-sat protocols, but OAI is one scanner model at 3T. Accuracy on clinical scans must be measured against local readers, and fine-tuning on locally scored knees may be needed.
* **Registration.** The masks reach the fat-suppressed scan through a rigid DESS registration; a failed registration (more than 15 mm or 12°) falls back to scanner coordinates and is logged per knee.
* **Sharing.** Weights trained on OAI fall under its data use agreement: check before releasing them.
