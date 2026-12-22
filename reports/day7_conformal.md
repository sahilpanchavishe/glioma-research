# Day 7: how sure can the AI be about tumour change?

Pre-planned in `configs/day7_conformal.json` (committed before the locked-test results were read). Calibrated on 628 cross-validation residuals; tested on 73 pairs from 28 lockbox patients, averaged over 3 final models.

Width is the full width of the interval. *Direction called* = interval excludes zero, so the AI can say grew or shrank. *Too wide* = median width more than twice the median real change.

## Primary: current-scan model, all tumour, 90%

| Setting | Coverage (95% CI) | Median width cm³ | Median real change cm³ | Width ÷ change | Direction called | Called correctly | Calibrated | Too wide |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| current, labels 1-3, 90% | 90.4% (80.7–97.4) | 46.6 | 15.7 | 3.0× | 42% | 89% | yes | yes |

## Coverage levels (current model, all tumour)

| Setting | Coverage (95% CI) | Median width cm³ | Median real change cm³ | Width ÷ change | Direction called | Called correctly | Calibrated | Too wide |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 80% | 81.7% (71.8–90.2) | 28.6 | 15.7 | 1.8× | 59% | 90% | yes | no |
| 95% | 92.2% (82.4–99.0) | 64.8 | 15.7 | 4.1× | 32% | 91% | yes | yes |

## Every model and region (90%)

| Setting | Coverage (95% CI) | Median width cm³ | Median real change cm³ | Width ÷ change | Direction called | Called correctly | Calibrated | Too wide |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| current, Labels 1-3 (all tumour) | 90.4% (80.7–97.4) | 46.6 | 15.7 | 3.0× | 42% | 89% | yes | yes |
| convgru, Labels 1-3 (all tumour) | 87.7% (77.4–95.5) | 44.6 | 15.7 | 2.8× | 45% | 87% | yes | yes |
| convgru_dt_input, Labels 1-3 (all tumour) | 89.5% (79.4–96.7) | 48.1 | 15.7 | 3.1× | 42% | 88% | yes | yes |
| current, ET (active tumour) | 88.1% (78.6–95.7) | 15.1 | 3.9 | 3.9× | 43% | 97% | yes | yes |
| convgru, ET (active tumour) | 88.1% (78.9–95.5) | 16.4 | 3.9 | 4.2× | 37% | 96% | yes | yes |
| convgru_dt_input, ET (active tumour) | 88.6% (79.5–96.1) | 16.1 | 3.9 | 4.1× | 39% | 97% | yes | yes |
| current, NETC | 94.5% (87.9–100.0) | 14.0 | 0.1 | 127.5× | 6% | 57% | yes | yes |
| convgru, NETC | 92.7% (84.5–100.0) | 13.2 | 0.1 | 119.9× | 6% | 57% | yes | yes |
| convgru_dt_input, NETC | 92.7% (83.9–100.0) | 14.2 | 0.1 | 128.7× | 5% | 58% | yes | yes |
| current, SNFH (swelling) | 94.1% (85.8–99.5) | 38.1 | 12.2 | 3.1× | 45% | 96% | yes | yes |
| convgru, SNFH (swelling) | 91.8% (83.1–97.8) | 36.8 | 12.2 | 3.0× | 48% | 93% | yes | yes |
| convgru_dt_input, SNFH (swelling) | 92.7% (84.4–98.2) | 36.7 | 12.2 | 3.0× | 47% | 95% | yes | yes |
| current, Cavity | 87.7% (78.8–94.6) | 24.1 | 2.1 | 11.6× | 9% | 45% | yes | yes |
| convgru, Cavity | 91.8% (85.0–97.0) | 24.1 | 2.1 | 11.6× | 8% | 41% | yes | yes |
| convgru_dt_input, Cavity | 91.3% (84.0–97.0) | 25.9 | 2.1 | 12.5× | 5% | 50% | yes | yes |

## Size-scaled intervals (secondary method, 90%)

| Setting | Coverage (95% CI) | Median width cm³ | Median real change cm³ | Width ÷ change | Direction called | Called correctly | Calibrated | Too wide |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| current, Labels 1-3 (all tumour) | 87.2% (77.5–95.1) | 39.5 | 15.7 | 2.5× | 50% | 91% | yes | yes |
| convgru, Labels 1-3 (all tumour) | 87.2% (77.2–95.2) | 37.5 | 15.7 | 2.4× | 50% | 89% | yes | yes |
| convgru_dt_input, Labels 1-3 (all tumour) | 88.1% (78.5–95.7) | 40.5 | 15.7 | 2.6× | 47% | 91% | yes | yes |
| current, ET (active tumour) | 86.3% (75.9–94.7) | 12.3 | 3.9 | 3.2× | 45% | 95% | yes | yes |
| convgru, ET (active tumour) | 84.5% (74.5–93.0) | 11.9 | 3.9 | 3.1× | 43% | 97% | yes | yes |
| convgru_dt_input, ET (active tumour) | 85.8% (75.6–94.4) | 12.2 | 3.9 | 3.1× | 43% | 96% | yes | yes |

Limits: Pairs from one patient are not independent, so the conformal guarantee is approximate; CV models differ slightly from the final models; one hospital.
