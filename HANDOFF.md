# Research Handoff

## Current status

Day 4 completed. Day 5 code is written and tested on synthetic scans only.
No Day 5 result on real MRI exists yet. Run ./run_day5.sh on the Mac that
holds the data and the frozen split, then update this file from
reports/day5_temporal.md.

## Dataset

- MU-Glioma-Post
- 25 patients
- 72 MRI visits
- 47 observed longitudinal pairs
- 45 valid elapsed-time pairs
- Frozen patient split: 17 training, 4 validation, 4 test
- Day 3 and 4 used 34 training pairs and 6 validation pairs
- Held-out test data remains untouched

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

## Next steps

1. Run ./run_day5.sh on real data and review reports/day5_temporal.md.
2. If no recipe stops the collapse across seeds, fix that before reading the
   temporal arms.
3. Continue with elapsed time only if the time arms beat convgru in every seed
   AND shuffled gaps make them worse. Otherwise move to the reliability gate
   (image disagreement plus time) from the original plan.
4. Complete the literature review before any originality claim. Decaying a
   recurrent state by elapsed time is an established idea (for example GRU-D),
   so dt_convgru alone is a weak novelty claim.
5. Expand beyond 25 patients; the present cohort cannot support a paper.
6. Uncertainty estimation and calibration.

## Proposed novelty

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
