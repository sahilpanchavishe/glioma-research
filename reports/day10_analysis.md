# Day 10 | uncertainty analysis and external validation readiness

Development-only analysis from frozen Day 6 out-of-fold predictions (125 patients, 314 pairs, five folds, two seeds). No Day 6 lockbox imaging or outcomes were opened. Day 8 and Day 9 reports were reproduced byte-for-byte from their scripts before this analysis. Patient-level intermediates remain ignored.

## Reproduction and statistical audit

Day 8: exact text reproduced; protocol hash and five interval scores per region match. Day 9: exact text reproduced; the 5% combined-label contrast remains +7.493 correct directions/100 (conditional patient-bootstrap interval +3.253 to +12.201), with 5/125 patients having any wrong call for both size+seed and size+both.

The 5% and 10% patient error counts in Day 9 are rank-limited. Within each 25-patient held fold, leave-one-patient-out calibration thresholds use the largest or second-largest wrong-call confidence among the other 24 patients. A held patient is called only when its confidence exceeds that threshold. Therefore at most one patient can be an error at 5%, and at most two at 10%, per fold. The observed 5/125 and 10/125 counts are the maximum allowed by construction when the top one or two confidence ranks in each fold are wrong. The same totals for two methods do not provide independent confirmation or show equal risk. The reported 7.493 additional correct directions per 100 comparisons (conditional patient bootstrap 3.253–12.201) is a difference in pair decision rate under this rank rule; it does not establish a clinical error guarantee.

Conditional bootstrap intervals hold fitted networks, scales, and fold thresholds fixed. They omit training and calibration uncertainty. The five folds share overlapping training sets and are not independent replications. Familywise patient errors are not independent Bernoulli observations. We make no guarantee claim.

## Matched decision coverage

For each method, confidence ranks are normalized by fold-held-out RMS signal magnitudes. Matched-coverage selection ranks predictions within the same patient-weighted opportunity pool; ties are allocated fractionally. Risk is the patient-weighted share of selected pairs with an incorrect sign. These are retrospective ranking diagnostics, not prospective calibration.

| Coverage | Fixed | Size | Size + seed | Size + history | Size + both |
|---:|---:|---:|---:|---:|---:|
| 5% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| 10% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| 15% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| 20% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| 25% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| 30% | 0.00% | 0.00% | 1.33% | 0.00% | 0.00% |
| 35% | 0.00% | 1.60% | 1.14% | 0.00% | 0.00% |
| 40% | 0.67% | 2.07% | 2.00% | 0.00% | 0.00% |
| 45% | 1.48% | 2.73% | 2.37% | 1.24% | 0.89% |
| 50% | 2.11% | 4.05% | 2.13% | 2.32% | 1.20% |
| 55% | 2.96% | 4.17% | 2.79% | 2.45% | 2.59% |
| 60% | 2.98% | 4.09% | 2.56% | 2.64% | 2.64% |
| 65% | 2.75% | 4.33% | 3.47% | 2.79% | 2.69% |
| 70% | 4.27% | 4.02% | 4.02% | 3.87% | 3.68% |
| 75% | 4.55% | 5.03% | 3.88% | 4.09% | 4.18% |
| 80% | 5.97% | 5.42% | 5.62% | 6.12% | 4.97% |
| 85% | 6.79% | 7.36% | 7.31% | 6.60% | 7.17% |
| 90% | 8.13% | 8.13% | 8.31% | 7.42% | 7.73% |
| 95% | 9.95% | 10.06% | 9.73% | 9.98% | 9.91% |
| 100% | 10.48% | 10.48% | 10.48% | 10.48% | 10.48% |

Risk-coverage values are conditional on these 125 development patients. For comparison at a fixed selected fraction, the table uses the same coverage for every method; lower risk indicates a better ranking only on this cohort.

### Error-budget decision rates and fold mechanics

| Target | Method | Wrong patients | Called patients | Calls % | Correct/100 | Wrong/100 | Wrong among calls % | Raw wrong calls / calls |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 5% | fixed | 5/125 | 86/125 | 49.92 | 48.53 | 1.39 | 2.78 | 5 / 144 |
| 5% | size | 5/125 | 80/125 | 40.77 | 39.15 | 1.63 | 3.99 | 5 / 119 |
| 5% | size+seed | 5/125 | 85/125 | 45.69 | 43.93 | 1.76 | 3.85 | 5 / 136 |
| 5% | size+history | 5/125 | 86/125 | 47.48 | 45.85 | 1.63 | 3.43 | 5 / 141 |
| 5% | size+both | 5/125 | 92/125 | 53.05 | 51.43 | 1.63 | 3.07 | 5 / 155 |
| 10% | fixed | 10/125 | 107/125 | 69.36 | 65.28 | 4.08 | 5.88 | 11 / 209 |
| 10% | size | 10/125 | 105/125 | 64.24 | 60.83 | 3.41 | 5.31 | 10 / 193 |
| 10% | size+seed | 10/125 | 106/125 | 66.01 | 62.60 | 3.41 | 5.17 | 10 / 200 |
| 10% | size+history | 10/125 | 110/125 | 69.99 | 66.64 | 3.35 | 4.78 | 10 / 211 |
| 10% | size+both | 10/125 | 109/125 | 70.51 | 67.16 | 3.35 | 4.75 | 10 / 214 |

| Fold | Errors at 5%: fixed / size / seed / history / both | Errors at 10%: fixed / size / seed / history / both |
|---:|---|---|
| 1 | 1 / 1 / 1 / 1 / 1 | 2 / 2 / 2 / 2 / 2 |
| 2 | 1 / 1 / 1 / 1 / 1 | 2 / 2 / 2 / 2 / 2 |
| 3 | 1 / 1 / 1 / 1 / 1 | 2 / 2 / 2 / 2 / 2 |
| 4 | 1 / 1 / 1 / 1 / 1 | 2 / 2 / 2 / 2 / 2 |
| 5 | 1 / 1 / 1 / 1 / 1 | 2 / 2 / 2 / 2 / 2 |

All five methods have one error patient in each fold at 5% and two in each fold at 10%. Thus these totals are exactly the foldwise rank maxima in this dataset. They are mechanically constrained counts, not independent confirmation.

## Patient-level uncertainty and fold sensitivity

Uncertainty widths below are for combined-label 1–3 Day 8 intervals. Quartiles summarize patient-mean widths, giving each patient equal weight. Per-fold values are means of patient-mean interval widths.

| Method | Median width cm³ | IQR cm³ | 90th percentile cm³ | Mean observed coverage |
|---|---:|---:|---:|---:|
| fixed | 55.02 | 38.98–59.27 | 59.77 | 88.05% |
| size | 44.04 | 32.35–60.55 | 71.12 | 89.05% |
| size+seed | 40.53 | 29.51–56.98 | 72.12 | 89.15% |
| size+history | 41.80 | 30.63–58.35 | 79.42 | 89.25% |
| size+both | 40.96 | 30.57–58.41 | 72.74 | 89.59% |

| Fold | Fixed | Size | Size + seed | Size + history | Size + both |
|---:|---:|---:|---:|---:|---:|
| 1 | 58.59 | 55.63 | 45.60 | 68.62 | 51.06 |
| 2 | 54.39 | 46.91 | 54.83 | 49.70 | 55.20 |
| 3 | 37.74 | 42.68 | 41.36 | 45.33 | 41.20 |
| 4 | 38.86 | 44.25 | 49.92 | 40.44 | 45.75 |
| 5 | 57.40 | 40.38 | 42.41 | 40.19 | 45.41 |

## Does temporal disagreement add information beyond seed disagreement?

We fit a fixed ridge residual model in outer patient-grouped folds. It predicts absolute error of the two-seed current-only volume-change estimate from log size and log seed disagreement; the extension adds log temporal disagreement between current-only and ConvGRU predictions. Features are standardized on outer-training patients, with equal patient weight and ridge alpha 1.0 fixed in `configs/day10_analysis.json`. Each patient is scored only in its held fold. This asks whether temporal disagreement predicts residual magnitude beyond size and ensemble disagreement; it does not establish causal temporal value or calibration.

Baseline patient-mean absolute-error-prediction MAE: 7.336 cm³. With history disagreement: 7.097 cm³. History minus baseline patient-cluster bootstrap difference: -0.239 cm³ [-0.455, -0.017]. Negative favors the added history signal.

| Held fold | History minus baseline prediction MAE cm³ |
|---:|---:|
| 1 | -0.366 |
| 2 | -0.252 |
| 3 | 0.173 |
| 4 | -0.310 |
| 5 | -0.439 |

This is one pre-specified low-capacity analysis on reused development predictions. No multiple-testing correction or confirmatory claim is made. The two-seed ensemble is itself a weak estimate of epistemic uncertainty; seed count is only two.

## UCSF-ALPTDG external validation readiness

UCSF-ALPTDG is a suitable candidate: the official dataset card describes 298 post-treatment patients with two consecutive scans, clinical history and expert voxelwise labels; its split is 248 train and 50 test. Label concepts map directly to our four compartments: NETC→1, SNFH→2, ET→3, RC→4. Structural modalities are reported as T1, T1 postcontrast, T2, and FLAIR. The source paper states access is non-commercial after agreeing to a UCSF data-use agreement. No agreement credentials or authorized local UCSF files are present in this project, so no outcome inspection or download was attempted.

Pre-registered protocol: use the existing frozen MU Day 6 models with no UCSF fine-tuning; calibrate only on the official 248-patient UCSF training partition; evaluate exactly once on the untouched official 50-patient test partition. Primary endpoint is independent predicted change in NETC+SNFH+ET volume, with RC separate. Require positive scan interval, all four modalities and masks, verified label mapping, affine alignment, and patient-disjoint manifests. Freeze preprocessing, modality order, volume code, uncertainty scores, calibration ranks, metrics and exclusions before reading test outcomes. Compute one patient contribution per person, cluster-bootstrap by patient, and report all exclusions and no-call/error rates.

Compute is feasible for inference under the 8 GB device if using bounded two-visit RAM loading and batch size 1–2. The dataset's compressed size and current UCSF download mechanism could not be verified without the gated portal; require a post-download disk audit and at least 6 GiB free before extraction. No UCSF data are currently available locally. This is protocol readiness, not completed external validation.

## Reproducibility and limitations

Day 8/9 reproduction used private Day 6 OOF files and did not inspect the frozen Day 6 lockbox. Day 10's aggregate report contains no patient identifiers. All patient-level derived tables and figures are Git-ignored. The 125-patient development cohort remains the only measured cohort for this analysis. Stronger claims require the pre-registered independent UCSF test protocol to be executed after authorized data access.
