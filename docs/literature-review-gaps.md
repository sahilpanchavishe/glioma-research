# Literature review: brain tumour AI on MRI, and where a real gap is left

Prepared for the glioma paper (draft: "Can Automated Segmentation Track Tumour Change After Glioma Treatment?"). Ten files were sent; one is our own draft and two are the same BTDet paper, so eight outside papers are reviewed, plus recent work found by search.

## 1. The uploaded papers, compared

| Paper | Task | Data | How it was tested | Headline | Main weakness for our purposes |
|---|---|---|---|---|---|
| [Uniyal 2026](https://doi.org/10.1007/s44163-025-00753-4), Discover AI | 4-class classification, 2D slices | Kaggle merge of Figshare, SARTAJ and Br35H (7,023 images) | Claims patient-wise 5-fold CV | MobileNet 96.6% accuracy | The merged Kaggle set has no patient IDs, so a patient-wise split cannot be checked; compares stock CNNs only |
| [Hekmat 2026](https://doi.org/10.1007/s42235-026-00850-9) (FRE-Net), J. Bionic Eng. | 4-class and binary classification | Kaggle 7,023 images; Br35H 3,000 | Fixed train/test split (5,712/1,311) | 98.47% and 99.00% | The paper says the 20% test set was used "for model selection and hyperparameter tuning", so the reported accuracy is optimistic |
| [Li 2026](https://doi.org/10.1016/j.bspc.2025.109283) (BTDet), BSPC | Bounding-box detection | Br35H (500 train, 201 validation); LUNA16 | Original split, no external brain test set | mAP50:95 0.753, 2.26 M parameters | Authors list small, undiverse data and no clinical validation as limits |
| Banerjee (PhD report, not peer reviewed as such) | HGG vs LGG grading | BraTS 2017 (210 HGG, 75 LGG) | Leave-one-patient-out | 97% (volumetric model) | Pre-operative only, single time point; dated |
| [Solanki 2023](https://doi.org/10.1109/ACCESS.2023.3242666), IEEE Access | Review | – | – | Survey of ML/DL detection and classification | Descriptive; gaps listed as datasets and accuracy |
| [Kaifi 2023](https://doi.org/10.3390/diagnostics13183007), Diagnostics | Review | – | – | Survey of classification and segmentation methods | Descriptive; no evaluation-quality critique |
| [Fahim 2025](https://doi.org/10.1016/j.array.2025.100571), Array | Systematic review of detection, classification, segmentation | – | – | Rates model families on robustness, speed, interpretability, calibration, failure modes | Names the gap we address: calibration, uncertainty and failure analysis are poorly reported |
| [Hossain 2023](https://doi.org/10.1016/j.wneu.2023.03.115), World Neurosurg. | Bibliometric review (1,747 studies) | – | – | Publication trends | No methodological gap analysis |

**What they have in common.** Six of the eight treat the problem as "is there a tumour, and which type?" on one 2D slice, mostly from the same Kaggle and Br35H collections. Reported accuracy is already 96–99%, so another architecture adds little. Recent audits show that these collections contain duplicate and flipped copies across splits and no patient identifiers, which inflates such scores. None of the eight looks at follow-up imaging, change over time, or post-treatment tumours. Only Fahim 2025 treats calibration and uncertainty as a gap.

## 2. Recent work closer to our question (found by search)

**Post-treatment segmentation.** The BraTS 2024 post-treatment challenge (de Verdier 2024, arXiv:2405.18368) released the largest expert-annotated post-treatment glioma set, with the same four labels as MU-Glioma-Post, including resection cavity. It is a segmentation benchmark at one visit, not a change benchmark.

**Automated response assessment.** Chang 2019 (AutoRANO), Kickingereder 2019 and Vollmuth 2023 (AI decision support improved agreement on time to progression in a multi-reader study) show that automated volumetry helps response assessment. Rudie 2022 classified change between two visits in 298 patients. None reports a calibrated error range on the measured change.

**Uncertainty in brain tumour segmentation.** QU-BraTS (Mehta 2022) benchmarked voxel-level uncertainty across 14 teams. Conformal intervals on volume exist for single scans (Lambert 2024; Gade 2024) and, outside tumours, for volume change obtained by registration (Cheung 2026). Guennoun 2026 gave calibrated volume intervals for meningioma at single visits.

**Longitudinal models.** TST-Net and PGSMT (2026) add temporal memory to segmentation; STRIDE (2026) conditions on scan interval for progression classification; Guo 2026 benchmarked 11 models for pseudoprogression on 180 patients, with accuracy of about 70–74% at both time points. Our own Day 5–6 experiments found no benefit from the time gap and only a small, run-dependent benefit from earlier scans.

**Evaluation quality.** Several 2025–2026 papers audit leakage in the Kaggle brain tumour sets with perceptual hashing (for example Saifullah 2025; arXiv:2610.00421; arXiv:2611.28161). Leakage auditing of these sets is therefore no longer an open gap.

## 3. Gaps, and which ones our work can claim

| Gap | Still open? | Evidence | Fit with our data and code |
|---|---|---|---|
| Higher accuracy on Kaggle/Br35H classification | No: saturated, and leakage audits already exist | Uploaded papers report 96–99% | Poor; different task |
| Calibrated uncertainty on the measured change between visits in post-treatment glioma | Yes, to our knowledge | Fahim 2025 names calibration and uncertainty as under-reported; no glioma change paper found with calibrated intervals | Done; main result of the draft |
| Whether those intervals still hold at another hospital | Yes | All change-interval work found is single-site | Feasible: UCSF post-treatment set (two visits per patient, scan interval given) is public on TCIA |
| A progression decision with a guaranteed error rate, rather than an interval | Yes, to our knowledge | Rudie 2022 reports accuracy but no error guarantee; RANO-style decisions use volume thresholds | Feasible from saved predictions; no retraining |
| Temporal context tested with matched controls and seed variation | Partly | Temporal papers report single-run gains | Done; secondary result |

## 4. Recommended novelty for an IEEE submission

**Core claim (already supported):** calibrated, distribution-free intervals for inter-visit volume change in post-treatment glioma, shown to be valid on held-out patients but usually wider than the change, with the share of pairs whose direction can be trusted.

**Two additions that would make it markedly stronger, in order:**

1. **External validation across hospitals.** Calibrate on MU-Glioma-Post and test coverage on the UCSF two-visit cohort. If coverage drops, report it and test a simple fix (recalibrating on a small local sample). This turns a single-site observation into a finding about deployability.
2. **Guaranteed progression calls.** Turn the intervals into a three-way decision (grew, shrank, cannot tell) using a RANO-style volume threshold, and set the threshold so that the rate of wrong "grew" or "shrank" calls is bounded (conformal risk control). Report how many pairs the AI can decide at a 5% or 10% error budget. This needs only the predictions already saved.

**What to avoid claiming:** a new architecture, first conformal intervals for volume change (Cheung 2026), or a benefit from scan intervals (our own data show none).

## 5. Limits of this review

The uploaded papers were read in full. Papers found by search were read only as abstracts or search snippets unless noted in earlier work (Cheung 2026, Rudie 2022, Abu Khalaf 2021 were read in full on 22 Dec). The search covered PubMed, arXiv and the web, not IEEE Xplore or Scopus directly, so a close IEEE conference paper could still exist.
