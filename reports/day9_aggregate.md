# Day 9 | Development analysis only

Script SHA256 4bc77034fcfd33b75b3d2a4145fb729c7d2a131eaf27a89e7a4dfbc666897662
125 patients, 314 pairs. Models held out entire folds. No lockbox outcomes used.
Post hoc following Day 8. Conditional 95% patient bootstrap ranges keep predictions and cutoffs fixed. Shared training and calibration uncertainty are excluded.
Primary diagnostic contrast: combined labels 1–3, size+both minus size+seed. ET and all other comparisons are exploratory.
The original Day 8 primary comparison remains unchanged. No formal equivalence, clinical or error guarantee is claimed.

## combined

### Incremental value of history for 90% intervals
Lower score is better. Differences are paired by patient. Negative coverage differences mean fewer covered changes.
| Contrast | Score difference cm³ | Coverage difference pp | Mean width difference cm³ | Folds improved | Score range dropping one fold |
|---|---:|---:|---:|---:|---:|
| size+both minus size+seed | -2.547 [-6.711, 1.304] | 0.440 [-2.533, 3.307] | 0.902 [-1.053, 3.058] | 4/5 | -4.341 to -1.498 |
| size+both minus size | -6.910 [-16.090, 0.828] | 0.533 [-3.387, 4.480] | 1.758 [-2.553, 7.666] | 4/5 | -10.107 to -5.080 |
| size+history minus size+seed | 4.302 [-2.264, 11.539] | 0.107 [-3.333, 3.493] | 2.031 [-1.836, 6.092] | 3/5 | -2.353 to 7.667 |
| size+history minus size | -0.061 [-8.870, 7.418] | 0.200 [-2.987, 3.373] | 2.887 [-0.940, 7.825] | 2/5 | -5.471 to 4.384 |

Size+both minus size+seed by fold: 4.630, -2.065, -6.741, -3.706, -4.852
Median patient score difference -2.491. Patients improved 78/125.

### Direction of reference-mask volume change
Budget targets the share of patients with ANY wrong call over their observed pairs. Wrong among calls is a separate descriptive quantity.
Call, correct and wrong per 100 are patient-balanced pair rates. Zero reference change counts as wrong for a nonzero call. A tie at the threshold abstains.
Fixed decision scales differ from Day 8. V is predicted current volume. S=sqrt(V+5), D=absolute seed disagreement, H=absolute current versus ConvGRU disagreement. Numerical units are cm³.
Ranks use absolute predicted change divided by 1, S, hypot(S,D), hypot(S,H), or sqrt(S²+D²+H²). No outcome-based scale tuning.
Within each held fold, the other patients set the cutoff from their largest incorrectly signed confidence. Insufficient calibration patients produce no calls.
These are research directions of mask change, not clinical progression or treatment recommendations.

| Budget | Scale | Patients called | Patients with error | Call % | Correct/100 | Wrong/100 | Wrong among called % | Raw wrong / calls |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 5% | fixed | 86/125 | 5/125 | 49.92 | 48.53 | 1.39 | 2.78 | 5/144 |
| 5% | size | 80/125 | 5/125 | 40.77 | 39.15 | 1.63 | 3.99 | 5/119 |
| 5% | size+seed | 85/125 | 5/125 | 45.69 | 43.93 | 1.76 | 3.85 | 5/136 |
| 5% | size+history | 86/125 | 5/125 | 47.48 | 45.85 | 1.63 | 3.43 | 5/141 |
| 5% | size+both | 92/125 | 5/125 | 53.05 | 51.43 | 1.63 | 3.07 | 5/155 |
| 10% | fixed | 107/125 | 10/125 | 69.36 | 65.28 | 4.08 | 5.88 | 11/209 |
| 10% | size | 105/125 | 10/125 | 64.24 | 60.83 | 3.41 | 5.31 | 10/193 |
| 10% | size+seed | 106/125 | 10/125 | 66.01 | 62.60 | 3.41 | 5.17 | 10/200 |
| 10% | size+history | 110/125 | 10/125 | 69.99 | 66.64 | 3.35 | 4.78 | 10/211 |
| 10% | size+both | 109/125 | 10/125 | 70.51 | 67.16 | 3.35 | 4.75 | 10/214 |

- 5% target, both minus seed: correct per 100 7.493 [3.253, 12.201], patients with error (pp) 0.000 [-2.400, 2.400].
- 10% target, both minus seed: correct per 100 4.560 [1.893, 7.720], patients with error (pp) 0.000 [-2.400, 2.400].

## ET

### Incremental value of history for 90% intervals
Lower score is better. Differences are paired by patient. Negative coverage differences mean fewer covered changes.
| Contrast | Score difference cm³ | Coverage difference pp | Mean width difference cm³ | Folds improved | Score range dropping one fold |
|---|---:|---:|---:|---:|---:|
| size+both minus size+seed | -0.564 [-2.440, 0.958] | 0.747 [-2.907, 4.427] | -0.127 [-0.788, 0.528] | 4/5 | -1.330 to 0.301 |
| size+both minus size | -4.039 [-6.892, -1.585] | -0.440 [-4.641, 3.694] | -2.378 [-3.393, -1.333] | 4/5 | -5.533 to -2.039 |
| size+history minus size+seed | -0.822 [-4.327, 2.004] | 0.347 [-4.373, 5.040] | 0.956 [-0.197, 2.058] | 2/5 | -1.682 to 0.734 |
| size+history minus size | -4.297 [-8.156, -1.624] | -0.840 [-4.307, 2.627] | -1.294 [-2.265, -0.266] | 4/5 | -5.885 to -1.606 |

Size+both minus size+seed by fold: -0.204, -0.876, -4.023, -0.216, 2.499
Median patient score difference -0.191. Patients improved 66/125.

### Direction of reference-mask volume change
Budget targets the share of patients with ANY wrong call over their observed pairs. Wrong among calls is a separate descriptive quantity.
Call, correct and wrong per 100 are patient-balanced pair rates. Zero reference change counts as wrong for a nonzero call. A tie at the threshold abstains.
Fixed decision scales differ from Day 8. V is predicted current volume. S=sqrt(V+5), D=absolute seed disagreement, H=absolute current versus ConvGRU disagreement. Numerical units are cm³.
Ranks use absolute predicted change divided by 1, S, hypot(S,D), hypot(S,H), or sqrt(S²+D²+H²). No outcome-based scale tuning.
Within each held fold, the other patients set the cutoff from their largest incorrectly signed confidence. Insufficient calibration patients produce no calls.
These are research directions of mask change, not clinical progression or treatment recommendations.

| Budget | Scale | Patients called | Patients with error | Call % | Correct/100 | Wrong/100 | Wrong among called % | Raw wrong / calls |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 5% | fixed | 70/125 | 5/125 | 35.49 | 33.49 | 2.00 | 5.63 | 6/104 |
| 5% | size | 70/125 | 5/125 | 33.45 | 32.03 | 1.43 | 4.26 | 5/95 |
| 5% | size+seed | 75/125 | 5/125 | 38.32 | 36.73 | 1.59 | 4.14 | 6/113 |
| 5% | size+history | 73/125 | 5/125 | 36.93 | 35.07 | 1.87 | 5.05 | 6/106 |
| 5% | size+both | 79/125 | 5/125 | 41.27 | 39.48 | 1.79 | 4.33 | 7/123 |
| 10% | fixed | 88/125 | 10/125 | 51.08 | 47.27 | 3.81 | 7.47 | 12/156 |
| 10% | size | 87/125 | 10/125 | 50.31 | 45.72 | 4.59 | 9.12 | 12/151 |
| 10% | size+seed | 90/125 | 10/125 | 52.37 | 47.79 | 4.59 | 8.76 | 12/157 |
| 10% | size+history | 91/125 | 10/125 | 51.37 | 47.19 | 4.19 | 8.15 | 12/156 |
| 10% | size+both | 92/125 | 10/125 | 52.00 | 47.81 | 4.19 | 8.05 | 12/160 |

- 5% target, both minus seed: correct per 100 2.747 [1.040, 4.773], patients with error (pp) 0.000 [0.000, 0.000].
- 10% target, both minus seed: correct per 100 0.027 [-2.040, 1.493], patients with error (pp) 0.000 [-2.400, 2.400].

## Limits
The calibration target concerns all opportunities, including abstentions. It is not a bound conditional on selection. This analysis reuses development data and has no independent confirmation. The interval and decision experiments are distinct. A new patient cohort is needed for independent evaluation.
