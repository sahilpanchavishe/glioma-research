# Research Handoff

## Current status

Day 4 completed. Day 5 has not started.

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

1. Investigate and resolve B1 class collapse.
2. Evaluate spatial resolution loss using training-only experiments.
3. Establish comparable and reproducible baseline training.
4. Improve independent volume-change evaluation.
5. Implement standard ConvGRU.
6. Implement simple elapsed-time conditioning as a control.
7. Implement the proposed Delta-t ConvGRU.
8. Conduct fixed-time and shuffled-time ablation experiments.
9. Investigate uncertainty estimation and calibration.
10. Plan larger independent evaluation.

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
