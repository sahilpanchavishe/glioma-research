# Research Handoff

## Current status

Day 8 completed on development predictions. See reports/day8_development.md.
Day 9 code is tested on synthetic inputs. Real results are pending. Run
./run_day9.sh on the original Mac with the private Day 6 files.
The previous lockbox has been evaluated. Keep it out of development.

The Day 8 primary comparison was inconclusive (score difference −0.061 cm³,
conditional 95% bootstrap interval −8.688 to 7.462). The enhancing-tissue
result was exploratory. Day 9 tests whether history adds information beyond
seed disagreement. Report all comparisons regardless of sign. Neither a
clinical error guarantee nor a first-in-literature claim is established.
See README.md for analysis limits and docs/literature-review-gaps.md for the
original working notes. No manuscript edits are planned at this stage.

## Day 5 pilot

- The native-pixel crop is lossless and gave the best B1 recipe (class-mean
  Dice 0.312 vs 0.276 for the Day 4 recipe, inner fold, three seeds).
- Mixing tumour and tumour-free slices did not fix B1's collapse. That
  explanation is rejected. No recipe learned cavity or nonenhancing core.
- Elapsed time FAILED the continuation rule below. dt_convgru was worse than
  convgru in all three seeds. convgru_dt_input was better in all three, but
  shuffled or constant gaps did not lower its Dice, so the real gap is not
  the source of the gain.
- History gave a small Dice change (convgru minus current: +0.024, +0.013,
  -0.001) and did not improve volume-change error on average.
- macro_foreground_dice rewards never predicting rare classes. Report
  class-mean Dice beside it.

## Day 6 and Day 7 results (final)

Cohort: 153 patients with a timed pair. 125 development patients (314 pairs,
5-fold CV, seeds 11 and 22) and 28 lockbox patients (73 pairs, final models,
seeds 11, 22, 33). Rules were committed before each result was read.

- Time gap: no benefit. CV +0.0005 Dice, lockbox -0.0096; shuffled gaps change
  nothing. Time rule not passed in either. reports/day6_cv.md, day6_lockbox.md.
- Earlier scans: small, run-dependent gain. CV +0.0079 (inconclusive), lockbox
  +0.0066 (inconclusive). Removing history from a trained model costs Dice.
- Volume-change uncertainty (reports/day7_conformal.md, the paper's main
  finding): observed coverage on the lockbox was near the target (90% target,
  90.4% coverage, 95% CI 80.7-97.4) but too wide: median width 46.6 cm3 vs a
  median real change of 15.7 cm3. The AI can call grew-or-shrank for 42% of
  pairs and is right in 89% of those. Active tumour: width 15.1 vs change 3.9
  cm3, called 43%, right 97%. Earlier scans do not narrow the intervals much.

The Day 7 coverage is empirical. Repeated observations and different calibration and evaluation models limit inference.

## Dataset (Days 1-5 pilot)

- MU-Glioma-Post
- 25 patients
- 72 MRI visits
- 47 observed longitudinal pairs
- 45 valid elapsed-time pairs
- Frozen patient split: 17 training, 4 validation, 4 test
- Day 3 and 4 used 34 training pairs and 6 validation pairs
- The pilot test data remained untouched during Days 1–5

## Completed work

Day 1: Dataset acquisition and audit.
Day 2: Preprocessing and data pipeline.
Day 3: B0, B1 and B2 three-epoch pilot.
Day 4: Baseline debugging and 25-epoch extended training.

## Day 4 results

Model | Foreground Dice | ET Dice | Change MAE (cm3)
B0    | 0.195           | 0.168   | 59.24
B1    | 0.175           | 0.000   | 16.26
B2    | 0.391           | 0.564   | 17.61

These change MAE values use previous ground-truth volumes.

Independent volume-change evaluation:
- B1: 4.78 cm3 across 6 pairs.
- B2: 30.66 cm3 across 2 eligible pairs.
- B1 on the same 2 pairs: 0.78 cm3.

These results do not establish temporal superiority or
calibration. Compartment errors can cancel in total-volume
measurements.

## Known problems

- Found on Day 5 by running the Day 4 sampler: tumour and tumour-free slices
  were batched separately, so 68 of 136 optimiser steps per epoch held no
  tumour, and the same 272 slices repeated every epoch. This is a likely
  contributor to B1's collapse, not a proven cause: B2 had the same batches
  and did not collapse. The diagnose stage tests it over three seeds.
- Day 4 B1 vs B2 is one seed each and B1 collapsed, so the gap between them is
  not evidence that history helps.
- B1 selected checkpoint predicts only label 2.
- B2 nearly misses label 1.
- 128x128 spatial round-trip lost 83,338 voxels across
  six validation masks.
- Independent longitudinal change evaluation is limited.
- Baselines are not yet suitable for definitive comparison.

## Resource measurements

- Day 4 total model-run time: 29.9 minutes.
- Peak sampled process RSS: 1310 MiB.
- Remaining disk space: 12.78 GiB.
- Automated tests: 15 passed, 0 failed.

## Historical pilot plan (superseded)

1. Do not build further on elapsed-time decay (continuation rule: both time
   arms beat convgru in every seed AND shuffled gaps make them worse).
2. Measure when history helps or harms before designing any reliability gate.
3. Expand the cohort; four validation patients cannot separate these arms.
4. Complete the literature review before any originality claim. Decaying a
   recurrent state by elapsed time is an established idea (for example GRU-D),
   so dt_convgru alone is a weak novelty claim.
5. Expand beyond 25 patients; the present cohort cannot support a paper.
6. Uncertainty estimation and calibration.

## Original pilot hypothesis

Investigate the benefit of actual inter-scan time intervals
in longitudinal post-treatment glioma segmentation through
time-dependent recurrent memory.

Related methods already exist in temporal segmentation,
time-aware recurrent learning and volumetric uncertainty.
A comprehensive literature review is required before any
claim of priority or originality.

## Reproduction

Read README.md, configs/day4_baselines.json and all reports.

Original MRI data, patient splits, checkpoints and private
results remain local and are excluded from GitHub.

If working on another machine, obtain authorized access to
the same dataset and frozen split before reproducing results.
Do not silently regenerate a different cohort or split.

## Day 10 (complete)

Day 8 and Day 9 were reproduced byte-for-byte from the frozen Day 6 OOF prediction files. Day 10's aggregate results are in `reports/day10_analysis.md`; configuration is in `configs/day10_analysis.json`. `src/day10.py` can reproduce the full analysis, while `--figure-only` regenerates the ignored risk-coverage figure from saved aggregate outputs.

The 5% and 10% leave-one-patient-out rank rules permit at most one and two erroneous patients per held fold. Each method reached that maximum in each fold, so equal aggregate error counts are mechanically constrained and do not independently confirm safety. The +7.493 correct directions per 100 comparison (conditional patient bootstrap 3.253–12.201) and matched-coverage curves are exploratory development results. Bootstrap ranges condition on fixed models and thresholds; overlapping folds are not independent replications. There is no clinical or distribution-free guarantee established here.

Adding temporal disagreement to size and seed disagreement reduced outer-fold patient-weighted residual-prediction MAE by 0.239 cm³ (conditional patient-bootstrap interval −0.455 to −0.017), but one of five folds worsened. This is not evidence of causal temporal benefit or a validated uncertainty estimator.

UCSF-ALPTDG is a suitable external-validation candidate. Its non-commercial data-use agreement is required; access has not been authorized and no data have been downloaded. The predeclared protocol uses the official 248-patient training partition for calibration and preserves the official 50-patient test partition for a single locked evaluation. Verify modality files, numeric label coding, elapsed-day availability and registration after authorized access, before test outcomes are opened.

Day 10 is complete. Preserve the Day 6 lockbox and prior experiments; do not begin the next research day or alter the manuscript until independent validation is authorized and planned.

## Day 11 data integrity and leakage remediation (2026-12-23)

The Day 6 processed cache and project bytecode were removed after verifying the cache can be regenerated from raw scans/masks, the frozen Day 6 pair/split manifests, and `configs/day6_cv.json`. Rebuild development and lockbox cache partitions with the two commands in README.md. No checkpoints, frozen predictions, splits, figures, logs, raw data, or `.venv` were removed. Free space is 26 GiB at final verification (16 GiB immediately after removal).

The full 2,978-file audit found 48 byte-identical file pairs forming six linked patient-ID groups. Eighteen file matches cross the historical Day 6 development/lockbox boundary (four scan links with all four modalities, plus two exact masks); 20 file matches cross Day 6 CV folds (five scan links). A same-patient visit has byte-identical T2-FLAIR and native T1 files; two adjacent timed pairs are excluded pending provider review. Across the six linked ID pairs, clinical days from diagnosis disagree for 25 of 47 cross-patient matched files. NIfTI headers expose no acquisition identifiers, and official de-identification removed accession identifiers, so source identity and acquisition provenance remain unverified.

The generated private grouped split quarantines the old lockbox and linked development IDs (30 IDs, 28 identity groups, 80 pairs). Its development pool has 123 IDs, 119 identity groups and 305 pairs in five grouped folds of 61 pairs each. This is internal development CV only; there is no fresh test partition. `src/day11_integrity.py` regenerates the aggregate audit and private plan from the raw NIfTI files with the settings in `configs/day11_integrity.json`. Details and previous-experiment impact are in `reports/day11_storage_and_integrity.md`.

Preserve every raw file and all frozen historical splits/results. Do not cite Day 6–10 lockbox or OOF-derived findings as independent or clean development evidence. Rerun Day 6 CV, then regenerate Days 8–10 from grouped OOF predictions. Day 7 lockbox coverage remains historical and requires a genuinely new cohort for independent validation. The 27 GB UCSF archive is postponed; no external data were downloaded.

No UCSF data were downloaded and no external evaluation outcomes were opened. Maintain at least 6 GiB free. Continue only with data-integrity remediation and non-data infrastructure until the source curator resolves the linked IDs and modality mismatch. Do not edit the manuscript or make independent-validation claims from the affected lockbox.
