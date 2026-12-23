# Day 8 | Exploratory analysis of development predictions

125 patients, 314 pairs, 5 folds, two seeds. No test outcomes used.
Protocol SHA-256: 4b0dcabe46a93fb84372c42fd745b89bd516acadaf4e4ee495c021aaca4ac1d9

Primary: combined labels 1–3. Compare size+history against size using mean 90% interval score (lower is better).
All methods use the same mean current-only change from two seeds. Each patient has equal weight.
Calibration uses all other patients in the same held fold. This estimates empirical intervals, without a coverage guarantee.
CIs condition on fitted networks and interval widths. They omit refitting and shared calibration uncertainty.
Other contrasts and ET are sensitivity checks. Positive values for wrong calls are undesirable.

## combined

Average absolute error 10.411 cm³
| Method | Covered % | Mean width cm³ | Called % | Right per 100 | Wrong per 100 | Correct among called % | Score cm³ |
|---|---:|---:|---:|---:|---:|---:|---:|
| fixed | 88.05 | 49.40 | 48.19 | 47.36 | 0.83 | 98.28 | 81.949 |
| size | 89.05 | 45.97 | 53.52 | 51.23 | 2.29 | 95.71 | 70.552 |
| size+seed | 89.15 | 46.82 | 54.24 | 53.17 | 1.07 | 98.03 | 66.189 |
| size+history | 89.25 | 48.86 | 49.76 | 48.80 | 0.96 | 98.07 | 70.491 |
| size+both | 89.59 | 47.73 | 50.01 | 49.61 | 0.40 | 99.20 | 63.642 |

Paired differences for size+history minus size, with 95% patient bootstrap intervals

- Coverage (pp) 0.200 [-3.160, 3.373]
- Mean width (cm³) 2.887 [-1.015, 7.817]
- Call rate (pp) -3.760 [-6.973, -0.947]
- Correct per 100 -2.427 [-5.427, 0.227]
- Wrong per 100 -1.333 [-2.800, -0.267]
- Interval score (cm³) -0.061 [-8.688, 7.462]

Score difference by fold (cm³): 21.579, -17.839, 1.018, 0.423, -5.484

Comparison with seed disagreement alone (size+history minus size+seed), score: 4.302 [-2.390, 11.227]

Nominal 90% coverage, size+history observed (%): 89.253 [84.826, 93.200]

Conditional accuracy (%), size+history:
98.07 [95.44, 100.00] (10000 bootstrap draws with calls)

Sensitivity at equal 40% patient-weighted selection. Rank by absolute predicted change divided by scale.
Exact ties are allocated fractionally. This checks ranking, not prospective decision performance.
The paired bootstrap conditions on these selected records.
| Ranking | Incorrect directions per 100 opportunities | Correct among selected % |
|---|---:|---:|
| fixed | 0.27 | 99.33 |
| size | 0.83 | 97.93 |
| size+seed | 0.80 | 98.00 |
| size+history | 0.00 | 100.00 |
| size+both | 0.00 | 100.00 |

Wrong per 100, size+history minus size at equal selection: -0.827 [-1.920, 0.000]

Seed-specific score differences (size+history minus size, cm³):
- Seed 11: -9.636 [-23.186, 1.422]
- Seed 22: -1.196 [-6.824, 4.437]

## ET

Average absolute error 3.182 cm³
| Method | Covered % | Mean width cm³ | Called % | Right per 100 | Wrong per 100 | Correct among called % | Score cm³ |
|---|---:|---:|---:|---:|---:|---:|---:|
| fixed | 89.81 | 18.18 | 31.11 | 30.11 | 1.00 | 96.79 | 29.802 |
| size | 89.29 | 15.27 | 36.04 | 34.21 | 1.83 | 94.93 | 25.544 |
| size+seed | 88.11 | 13.02 | 45.53 | 44.15 | 1.39 | 96.95 | 22.069 |
| size+history | 88.45 | 13.98 | 39.69 | 38.89 | 0.80 | 97.98 | 21.247 |
| size+both | 88.85 | 12.89 | 44.75 | 44.19 | 0.56 | 98.75 | 21.505 |

Paired differences for size+history minus size, with 95% patient bootstrap intervals

- Coverage (pp) -0.840 [-4.333, 2.547]
- Mean width (cm³) -1.294 [-2.289, -0.275]
- Call rate (pp) 3.653 [-0.294, 7.760]
- Correct per 100 4.680 [0.960, 8.600]
- Wrong per 100 -1.027 [-2.200, -0.160]
- Interval score (cm³) -4.297 [-8.143, -1.608]

Score difference by fold (cm³): -3.912, -3.867, -15.060, -0.700, 2.055

Comparison with seed disagreement alone (size+history minus size+seed), score: -0.822 [-4.318, 2.025]

Nominal 90% coverage, size+history observed (%): 88.453 [83.560, 92.800]

Conditional accuracy (%), size+history:
97.98 [94.79, 100.00] (10000 bootstrap draws with calls)

Sensitivity at equal 40% patient-weighted selection. Rank by absolute predicted change divided by scale.
Exact ties are allocated fractionally. This checks ranking, not prospective decision performance.
The paired bootstrap conditions on these selected records.
| Ranking | Incorrect directions per 100 opportunities | Correct among selected % |
|---|---:|---:|
| fixed | 1.00 | 97.50 |
| size | 1.83 | 95.43 |
| size+seed | 0.59 | 98.53 |
| size+history | 0.80 | 98.00 |
| size+both | 0.00 | 100.00 |

Wrong per 100, size+history minus size at equal selection: -1.027 [-2.200, -0.160]

Seed-specific score differences (size+history minus size, cm³):
- Seed 11: -2.273 [-4.218, -0.366]
- Seed 22: -5.467 [-9.677, -2.287]

## Empty-class audit

Counts are scan-pair × seed observations, not independent patients.
| Arm | Label | Reference absent | False positives | Mean FP cm³ per absent case | Reference present | Completely missed |
|---|---|---:|---:|---:|---:|---:|
| current | 1 | 280 | 200 | 0.5359 | 348 | 3 |
| current | 2 | 4 | 4 | 8.2127 | 624 | 0 |
| current | 3 | 56 | 50 | 0.6689 | 572 | 0 |
| current | 4 | 76 | 76 | 2.9911 | 552 | 1 |
| convgru | 1 | 280 | 213 | 0.5422 | 348 | 2 |
| convgru | 2 | 4 | 4 | 4.0717 | 624 | 0 |
| convgru | 3 | 56 | 49 | 0.5890 | 572 | 0 |
| convgru | 4 | 76 | 74 | 2.8306 | 552 | 1 |
| convgru_dt_input | 1 | 280 | 216 | 0.6080 | 348 | 3 |
| convgru_dt_input | 2 | 4 | 4 | 3.6435 | 624 | 0 |
| convgru_dt_input | 3 | 56 | 48 | 0.5569 | 572 | 0 |
| convgru_dt_input | 4 | 76 | 76 | 2.9761 | 552 | 1 |
