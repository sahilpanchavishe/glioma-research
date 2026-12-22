# Day 6 locked test

Final models trained once per seed on all development patients, then scored once on 28 lockbox patients (73 timed scan pairs) never used in any earlier step. Rules in `configs/day6_lockbox.json`, committed before the lockbox was opened.

| Arm | Present-class Dice | ET Dice | ET HD95 mm | Volume-change MAE cm³ |
|---|---:|---:|---:|---:|
| current | 0.615 | 0.680 | 24.8 | 12.67 |
| convgru | 0.621 | 0.690 | 21.3 | 13.04 |
| convgru_dt_input | 0.612 | 0.686 | 22.0 | 13.17 |

| Comparison | Interval | n | Mean difference | 95% interval | Better |
|---|---|---:|---:|---:|---:|
| convgru − current | patients | 28 | +0.0066 | -0.0005 to +0.0128 | 20/28 |
| convgru − current | seeds | 3 | +0.0066 | +0.0015 to +0.0118 | 3/3 |
| convgru_dt_input − convgru | patients | 28 | -0.0096 | -0.0132 to -0.0063 | 2/28 |
| convgru_dt_input − convgru | seeds | 3 | -0.0096 | -0.0442 to +0.0250 | 0/3 |

- convgru − current: **inconclusive**.
- convgru_dt_input − convgru: **inconclusive**.

| Arm and change | n | Mean difference | 95% interval | Patients better |
|---|---:|---:|---:|---:|
| convgru, history_removed | 28 | -0.0156 | -0.0233 to -0.0076 | 7/28 |
| convgru_dt_input, history_removed | 28 | -0.0125 | -0.0200 to -0.0041 | 5/28 |
| convgru_dt_input, gaps_shuffled | 28 | +0.0001 | -0.0002 to +0.0004 | 14/28 |

| Volume change | n | Mean difference cm³ | 95% interval | Patients with larger error |
|---|---:|---:|---:|---:|
| convgru − current | 28 | +0.37 | -0.78 to +1.82 | 13/28 |
| convgru_dt_input − convgru | 28 | +0.13 | -0.42 to +0.70 | 15/28 |

With 28 patients this test can confirm or contradict cross-validation but has less power. Report both; the cross-validation result has more patients and stays the main estimate; the lockbox is the confirmation check.
