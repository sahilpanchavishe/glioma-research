# Day 3 baseline pilot

## Scope and frozen partitions

Day 2 manifests were verified before training: 25 patients, 72 visits, 47 adjacent observed pairs, 45 positive elapsed-time pairs, and no patient overlap in the seed-20261221 split. The frozen split has 17/4/4 train/validation/test patients. Only 34 eligible training pairs from 14 training patients and 6 eligible validation pairs were used; the other training patients have no eligible pair. A train/validation-only preflight inspected 58 distinct visits and confirmed all four modalities, integer labels 0–4, 240 × 240 × 155 LPS images at 1 mm spacing, and matching within- and between-visit affines. Held-out test images and masks were never loaded, scored, plotted, or used for selection. Two untimed pairs remain excluded. The primary B0/B1/B2 comparison uses the same six validation current targets, full volumes, and physical grid.

## Methods

Labels are 0 background, 1 nonenhancing tumor core, 2 surrounding nonenhancing FLAIR hyperintensity (which can include edema), 3 enhancing tissue, and 4 resection cavity, as verified in the [Day 2 report](day2_preprocessing.md). Modality order is T1c, T1 native, T2 FLAIR, T2 weighted; each modality contributes previous, center, next axial slices. B1 uses **current MRI only** (12 channels; 30,469 parameters). B2 uses previous then current MRI (24 channels; 31,333 parameters). Neither receives previous masks, future MRI, or elapsed days. Both use the same width-8 2.5D U-Net, 128 × 128 input, batch 2, AdamW at 0.001, and 0.5 Dice + 0.5 class-weighted cross-entropy; background CE weight is 0.02, foreground weights are 1. B0 copies the previous **ground-truth mask** onto the current atlas grid and predicts zero volume change. B0 therefore has privileged prior-label access and is reported separately from MRI-only models.

For each training pair, eight fixed slices were selected from the current **training** mask, including present class peaks and tumor-free brain slices. The resulting 272 examples contain 204 foreground and 68 tumor-free slices; every training pair has both. Examples were grouped by pair and seen once per epoch; the same schedule, seed, spatial flips and 90° rotations, and targets were used for B1 and B2. Spatial augmentation acts identically on all channels and the current target. Per-visit nonzero-brain Z-score uses only that visit's image intensities, never validation-derived cohort statistics. Input images are bilinearly resized from 240 × 240 to 128 × 128; training targets use nearest-neighbour resizing. Validation traverses all 155 axial slices per current visit, including tumor-free slices, reconstructs each prediction with nearest-neighbour resizing to 240 × 240, reverses LPS-to-RAS display flips, and compares against the untouched original-grid mask. This inverse transform is approximate because downsampling cannot restore small structures. Source scans share one atlas grid; Day 2 measured residual longitudinal QC variation, and no new registration transform was applied.

## Data-loading benchmark

A 16-slice train-only probe compared 0, 1, and 2 workers with a bounded 2-visit RAM cache (384 MiB cap), no persistent volume cache, and explicit worker shutdown. Samples are grouped by pair. Cold rates include process startup and decompression; warm rates include any cache eviction from the two-pair probe. RSS combines parent and workers. `num_workers=0` had the best cold speed and lowest memory for both modes; one worker was only marginally faster on the B2 warm probe. Zero workers were used in training.

| Mode | Workers | Cold samples/s | Warm samples/s | Warm combined RSS MiB |
|---|---:|---:|---:|---:|
| B1 | 0 | 19.6 | 152.3 | 648 |
| B1 | 1 | 6.3 | 135.8 | 1143 |
| B1 | 2 | 8.4 | 99.4 | 1814 |
| B2 | 0 | 11.2 | 14.8 | 771 |
| B2 | 1 | 7.6 | 15.2 | 1510 |
| B2 | 2 | 5.7 | 10.3 | 2020 |

## Overfitting gate

The fixed two-slice **training-only** subset contains enhancing tissue and a tumor-free example. An initial B2 check failed a stricter Dice criterion despite falling loss; the resized positive slice contains only ~1.5% foreground. Reducing the shared cross-entropy background weight from 0.2 to 0.02 resolved the all-background bias. Both models then passed the gate (loss below 75% of initial, foreground Dice at least 0.60, finite gradients). Models and optimizers were reinitialized for the pilot.

| Model | Steps | Loss start → end | Foreground Dice start → end | Finite gradients |
|---|---:|---:|---:|---|
| B1 | 93 | 1.400 → 0.741 | 0.089 → 0.604 | True |
| B2 | 92 | 1.474 → 0.636 | 0.000 → 0.609 | True |

## Three complete pilot epochs

Validation after **every** epoch reconstructed the entire original-grid current volume for each of six pairs. Best checkpoints were chosen by patient-mean macro foreground Dice; this small validation-set selection is optimistic. Only `best` and `latest` checkpoints per model are retained, with atomic writes and epoch/mid-epoch resume state. An initial completed-run resume check exposed a CPU RNG-state tensor moved onto MPS; this was fixed, regression-tested, and resume then completed without repeating epochs or changing measured runtime. Checkpoints, case metrics, and predictions are Git-ignored.

| Model | Epoch | Train loss | Val loss | Patient macro Dice | Train s | Val s | Train samples/s | MPS driver MiB | Process RSS MiB | Free GiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B1 | 1 | 0.886 | 0.548 | 0.177 | 14.9 | 18.2 | 18.3 | 59.5 | 1889.4 | 12.80 |
| B1 | 2 | 0.661 | 0.421 | 0.174 | 14.5 | 27.6 | 18.7 | 59.5 | 1942.1 | 12.80 |
| B1 | 3 | 0.554 | 0.353 | 0.193 | 14.6 | 28.6 | 18.6 | 59.5 | 2014.4 | 12.80 |
| B2 | 1 | 0.933 | 0.608 | 0.102 | 25.8 | 25.3 | 10.6 | 59.5 | 2014.4 | 12.80 |
| B2 | 2 | 0.687 | 0.422 | 0.174 | 26.1 | 17.9 | 10.4 | 59.5 | 2014.4 | 12.80 |
| B2 | 3 | 0.540 | 0.357 | 0.186 | 26.4 | 17.6 | 10.3 | 59.5 | 2014.4 | 12.80 |

Measured training-step time summed over both models was 122.3 s. Full-volume validation took 135.2 s; the model runs, including checkpointing and evaluation, totaled 258.0 s. Peak sampled MPS driver allocation was 59.5 MiB and peak process RSS 2014.4 MiB. The remaining disk space is 12.79 GiB, above the 6 GiB reserve. No thermal sensor was available through this script, so thermal throttling was not quantified.

## B0 versus B1 versus B2 on the same validation pairs

Dice and volume metrics below are from the selected best checkpoint for each learned model. Macro Dice averages labels 1–4 per pair, then reports pair-weighted and patient-balanced means separately. Enhancing tissue is label 3. Volume-change MAE is in cm³ and uses **current predicted volume minus previous ground-truth volume** for B1/B2; this previous ground-truth reference is used in evaluation only. Independently predicted previous-visit volumes were not produced, so an independent-prediction change metric is unavailable. B0's predicted change is exactly zero by construction. B0 mask access makes its segmentation Dice and change MAE a privileged-reference comparator, not an MRI-only baseline. Inference times include forward computation for B1/B2 and an in-memory copy for B0; they exclude NIfTI loading and metric calculation.

| Model | Pair macro Dice | Patient macro Dice | Patient ET Dice | Patient change MAE cm³ | Mean inference s/pair |
|---|---:|---:|---:|---:|---:|
| B0 | 0.188 | 0.195 | 0.168 | 59.24 | 0.007 |
| B1 | 0.190 | 0.193 | 0.314 | 248.93 | 0.400 |
| B2 | 0.182 | 0.186 | 0.261 | 231.61 | 0.406 |

Per-class pair-mean metrics use millimeter-spaced 3D HD95 and voxel-determinant cm³ volumes. Relative error is undefined when the true compartment volume is zero. Dice is undefined when both masks are absent, zero for a false-positive or wholly missed class; HD95 is undefined if either mask is empty. Undefined metrics are counted, not silently assigned zero or excluded without disclosure. False positives on absent classes are counted separately.

| Model | Label | Dice | HD95 mm | Abs. volume error cm³ | Relative error | FP absent cases | Missed cases | Undefined HD95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| B0 | 1 | 0.081 | 25.7 | 7.01 | 3.91 | 2 | 0 | 2 |
| B0 | 2 | 0.373 | 19.6 | 34.71 | 1.21 | 0 | 0 | 0 |
| B0 | 3 | 0.188 | 21.2 | 25.41 | 20.04 | 0 | 0 | 0 |
| B0 | 4 | 0.109 | 32.8 | 8.63 | 4.56 | 0 | 1 | 1 |
| B1 | 1 | 0.000 | — | 3.25 | 1.00 | 0 | 4 | 6 |
| B1 | 2 | 0.370 | 124.6 | 242.55 | 6.96 | 0 | 0 | 0 |
| B1 | 3 | 0.312 | 150.1 | 14.93 | 9.77 | 0 | 0 | 0 |
| B1 | 4 | 0.040 | 105.1 | 15.89 | 581.36 | 0 | 0 | 0 |
| B2 | 1 | 0.000 | — | 3.25 | 1.00 | 0 | 4 | 6 |
| B2 | 2 | 0.427 | 56.6 | 136.55 | 3.29 | 0 | 0 | 0 |
| B2 | 3 | 0.272 | 86.6 | 104.18 | 84.42 | 0 | 0 | 0 |
| B2 | 4 | 0.000 | — | 13.39 | 1.00 | 0 | 6 | 6 |

Patient-balanced aggregates and all pair-level metric records are in the Git-ignored `reports/day3_private/` directory. No significance test was performed on six validation pairs from four patients.

## Failure analysis and figures

Private `figures/day3/` contains loss/Dice curves, per-class comparison, true-versus-predicted compartment volumes, and six-panel MRI/mask overlays for representative and difficult cases. Best and worst roles use B1 macro Dice; separate slices show enhancing-tissue misses and spatial false positives. No learned-model false-positive **absent-class** cases occurred, but spatial ET false-positive voxels were B1 148,987 and B2 639,325; ET false-negative voxels were B1 60,151 and B2 14,259. Ground-truth ET volume was below 1 cm³ in 1 of 6 validation pairs. Aggregate cavity-to-label-2 confusion voxels were B1 32,152 and B2 30,426; B2 missed the cavity class in all six pairs. The learned models' previous-GT-reference volume-change MAE exceeds B0's, and large label-2 or label-3 volume errors show poor calibration. Relative errors can be extreme when true volume is near zero. Class imbalance and 128-pixel resizing can erase small structures. Day 2's within-patient registration QC ranged down to T1 correlation 0.232 across all observed pairs, so paired MRI disagreement may reflect anatomy, treatment change, intensity differences, and residual misregistration. These exploratory findings do not identify a causal failure source.

## Limits and next experiments

Three epochs are a pipeline pilot, not evidence of convergence or temporal superiority. The validation set is too small for stable model ranking or calibrated volume-change claims. The prior ground-truth reference in change MAE is privileged; future work needs independently predicted previous and current volumes, uncertainty calibration, patient-level cross-validation or a larger locked external test, stronger registration QC, and sensitivity analysis for small lesions and label-2 ambiguity. Keep the frozen held-out test untouched until the protocol is finalized. The pipeline is technically ready to prototype a reliability-aware temporal model, but publication-quality evidence is not yet available. No Δt-ConvGRU was implemented.
