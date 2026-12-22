# Day 6: do earlier scans and real time gaps help?

Patient-grouped 5-fold cross-validation, 2 of 2 seeds complete. 125 patients and 314 timed scan pairs, each scored only by models that never saw that patient. 30 lockbox patients were not opened. Final-step weights; nothing was tuned on these scores.

Network width 16, chosen by run time alone. 6,000 steps of 4 slices per run.

Primary metric: present-class Dice: per scan, mean Dice over the classes present in the reference mask; then patient mean, then seed mean. Practical margin ±0.01 Dice. Rules were fixed in the config before training.

## Scores

| Arm | Parameters | Present-class Dice | NETC | SNFH | ET | RC | ET HD95 mm | Volume-change MAE cm³ | Sum of compartment-change MAE cm³ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| current | 340,421 | 0.568 | 0.338 | 0.729 | 0.696 | 0.419 | 17.5 | 10.55 | 20.42 |
| convgru | 340,421 | 0.576 | 0.327 | 0.737 | 0.708 | 0.427 | 14.5 | 10.11 | 19.61 |
| convgru_dt_input | 342,149 | 0.577 | 0.325 | 0.737 | 0.707 | 0.432 | 13.9 | 10.47 | 20.17 |

Class Dice counts only scans where the reference contains that class.

## Primary comparisons

Paired by patient, seed-averaged, 95% bootstrap interval over patients.

| Comparison | Patients | Mean difference | 95% interval | Patients better |
|---|---:|---:|---:|---:|
| convgru − current | 125 | +0.0079 | +0.0021 to +0.0139 | 75/125 |
| convgru_dt_input − convgru | 125 | +0.0005 | -0.0025 to +0.0040 | 62/125 |

The same differences across separately trained models (one per fold and seed), with a t interval:

| Comparison | Models | Mean difference | 95% interval | Models better |
|---|---:|---:|---:|---:|
| convgru − current | 10 | +0.0079 | -0.0016 to +0.0175 | 7/10 |
| convgru_dt_input − convgru | 10 | +0.0005 | -0.0022 to +0.0033 | 6/10 |

Verdicts use the wider of the two intervals at each end:

- convgru − current: **inconclusive**.
- convgru_dt_input − convgru: **no practical difference**.

## Does the trained model use its inputs?

Same weights, altered input. Below zero means the real input was useful.

| Arm and change | Patients | Mean difference | 95% interval | Patients better |
|---|---:|---:|---:|---:|
| convgru, history_removed | 125 | -0.0121 | -0.0168 to -0.0077 | 38/125 |
| convgru_dt_input, history_removed | 125 | -0.0139 | -0.0189 to -0.0091 | 33/125 |
| convgru_dt_input, gaps_shuffled | 125 | -0.0000 | -0.0002 to +0.0002 | 70/125 |

Elapsed-time rule: **not passed** (elapsed time counts only if convgru_dt_input minus convgru stays above zero under the interval rule AND shuffled gaps lower its score with a 95% patient interval below zero).

## Volume change

Negative means a smaller error than the comparison arm.

| Comparison | Patients | Mean difference cm³ | 95% interval | Patients with larger error |
|---|---:|---:|---:|---:|
| convgru − current | 125 | -0.44 | -1.14 to +0.15 | 55/125 |
| convgru_dt_input − convgru | 125 | +0.37 | +0.00 to +0.76 | 68/125 |

## Subgroups (exploratory)

Not corrected for multiple looks; use them for ideas, not claims.

| Comparison and group | Patients | Mean difference | 95% interval | Patients better |
|---|---:|---:|---:|---:|
| convgru − current, patients never used before Day 6 | 107 | +0.0076 | +0.0015 to +0.0144 | 64/107 |
| convgru − current, gap up to 77 days | 87 | +0.0108 | +0.0041 to +0.0176 | 58/87 |
| convgru − current, gap over 77 days | 82 | +0.0070 | -0.0006 to +0.0152 | 41/82 |
| convgru − current, true change up to 18.6 cm³ | 81 | +0.0134 | +0.0053 to +0.0225 | 51/81 |
| convgru − current, true change over 18.6 cm³ | 91 | +0.0051 | -0.0019 to +0.0122 | 54/91 |
| convgru_dt_input − convgru, patients never used before Day 6 | 107 | +0.0001 | -0.0034 to +0.0039 | 50/107 |
| convgru_dt_input − convgru, gap up to 77 days | 87 | -0.0042 | -0.0081 to -0.0005 | 34/87 |
| convgru_dt_input − convgru, gap over 77 days | 82 | +0.0041 | -0.0001 to +0.0087 | 52/82 |
| convgru_dt_input − convgru, true change up to 18.6 cm³ | 81 | +0.0007 | -0.0034 to +0.0049 | 43/81 |
| convgru_dt_input − convgru, true change over 18.6 cm³ | 91 | +0.0014 | -0.0031 to +0.0066 | 43/91 |

## Seed spread

| Comparison | Seed 11 | Seed 22 |
|---|---:|---:|
| convgru − current | +0.0151 | +0.0008 |
| convgru_dt_input − convgru | -0.0015 | +0.0026 |

## Limits

One hospital's data. The Day 5 training recipe was chosen on 18 of these patients, so the never-used subgroup is the cleaner check. Cross-validation folds share training patients, so the across-model interval is approximate. MRI is quantised to 8 bits for training; reference masks are not. Reference masks were produced automatically and then refined by hand.

Training time 5.8 h on mps.
