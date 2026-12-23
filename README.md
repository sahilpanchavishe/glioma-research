# Longitudinal post-treatment glioma MRI research

Longitudinal MRI segmentation and volume-change uncertainty. Days 1–8 have aggregate results. Day 9 is an exploratory analysis ready to run locally.

## Local setup

Use Python 3.12 on Apple silicon. Check free space before installing packages or processing scans (`df -h .`).

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python src/audit_dataset.py
```

The audit reads existing files from `data/raw/MU-Glioma-Post/` and the two workbooks in `data/metadata/`. It does not modify raw data or download scans. It writes aggregate findings to [the Day 1 report](reports/day1_dataset_audit.md), patient-level JSON and CSV to `reports/day1_private/`, and example figures to `figures/day1/`. The latter paths are Git-ignored because they contain patient identifiers. Review the private files locally.

The script checks filename structure, NIfTI readability, labels, physical voxel volume, scan/mask shape and affine agreement, completeness of modalities, and scan timing from the clinical workbook. Volumes are descriptive sums of segmentation labels 1–3; label 4 (resection cavity) is separate. Nominal timepoint numbers are never used as elapsed time.

## MPS smoke test

```sh
.venv/bin/python -c 'import torch; print(torch.__version__, torch.backends.mps.is_available()); x=torch.ones(2,device="mps"); print((x+x).cpu().tolist())'
```

MPS operations may need to run outside a restricted execution sandbox. Keep full-volume image processing on CPU with bounded memory; use MPS where supported for later model code.

## Day 2 temporal pilot

The [Day 2 report](reports/day2_preprocessing.md) verifies mask definitions against the official TCIA documentation and records temporal pairing, registration QC, preprocessing, splits, figures, and the MPS benchmark. Run from the repository root with the existing `.venv`:

```sh
.venv/bin/python src/day2_analysis.py
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python src/benchmark_mps.py
```

`src/day2_analysis.py` reads the Day 1 private audit, writes patient-pair manifests, exclusion records, registration QC, and patient-grouped pilot splits to `reports/day2_private/`, and creates exploratory figures in `figures/day2/`. Those paths are Git-ignored. Time-aware `PairDataset` samples include only pairs with a positive elapsed day count. The 2.5D loader in `src/preprocessing.py` retains only per-modality normalization statistics, uses on-demand compressed NIfTI slice reads, and makes a 12-channel MRI stack from three adjacent slices across four modalities. Its default 128 × 128 resize uses nearest-neighbour interpolation for masks.

`src/benchmark_mps.py` runs only forward and backward smoke tests on random tensors at batch sizes 1 and 2. No training epoch or model fitting is performed. The current pilot split is development-only and must not be used as a final publication test set.

Before creating a training or evaluation loader, read `reports/day2_private/splits.json` and use `filter_partition(rows, splits, "train" | "validation" | "test")` from `src/preprocessing.py` on the visit observations or pair manifest. This selects whole patients, including all their visits and pairs, and keeps temporal information out of the other partitions.

## Day 3 baseline pilot

The [Day 3 report](reports/day3_baselines.md) compares a privileged previous-mask persistence baseline (B0), current-MRI U-Net (B1), and previous-plus-current MRI U-Net (B2). The frozen Day 2 split is reused. Only training and validation MRI are accessed. Run from the repository root with the existing `.venv`, after checking that at least 6 GiB remains free:

```sh
df -h .
.venv/bin/python src/day3_data.py --verify-only
.venv/bin/python src/day3_data.py
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python src/day3_train.py --sanity-only
.venv/bin/python src/day3_train.py --resume
.venv/bin/python src/day3_report.py
```

The strict sanity check must pass before pilot training. The three-epoch run saves `best` and `latest` checkpoints in `checkpoints/day3/`. `--resume` continues from the latest checkpoint, including a mid-epoch batch offset. Reports with patient-level metrics, selected training slices, and benchmark details are in `reports/day3_private/`; figures and checkpoints are in `figures/day3/` and `checkpoints/day3/`. All three paths are Git-ignored. The aggregate report is safe to review and track. No full-volume disk cache is created.

## Day 4 extended baseline study

The [Day 4 report](reports/day4_baseline_improvement.md) audits Day 3 errors, freezes one shared 25-epoch training protocol, reevaluates B0/B1/B2, and distinguishes previous-ground-truth-referenced volume change from independently predicted volume change. The 17/4/4 patient split, 34 training pairs, and six validation pairs remain frozen. No held-out test images are opened.

Run these commands from the repository root in the existing `.venv`. The audit reads training and validation scans and writes patient-level records to ignored `reports/day4_private/`. The training command creates only bounded `best` and `latest` checkpoints per model; `--resume` verifies a configuration signature and continues from the saved batch or epoch. Run evaluation and figures only after both models complete.

```sh
df -h .
.venv/bin/python src/day4_audit.py
.venv/bin/python src/day4_brain_support_audit.py
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python src/day4_train.py --mode both
# After interruption:
.venv/bin/python src/day4_train.py --mode both --resume
.venv/bin/python src/day4_sample_balance.py
.venv/bin/python src/day4_evaluate.py
.venv/bin/python src/day4_failure_analysis.py
.venv/bin/python src/day4_figures.py
.venv/bin/python src/day4_report.py
```

The locked settings are in `configs/day4_baselines.json`. MPS may require execution outside a restricted sandbox. `reports/day4_private/`, `figures/day4/`, and `checkpoints/day4/` are Git-ignored. Their case records, plots, and model weights remain local. The aggregate Day 4 report contains no patient identifiers. The 25-epoch runs are development experiments and are not proof of convergence or clinical reliability.

## Day 5 collapse diagnosis and temporal arms

```sh
./run_day5.sh
```

This runs the tests, then `src/day5_run.py` stages `check`, `diagnose` and `temporal`, then writes `reports/day5_temporal.md`. Stop it any time; a rerun skips finished runs. If the code or config changes, affected runs repeat. Settings are in `configs/day5_temporal.json`.

- `check` compares the 128 × 128 resize with a lossless native-pixel crop, on training patients.
- `diagnose` tests four B1 training recipes on an inner split of the 17 training patients. Validation patients are not read.
- `temporal` trains five arms (`current`, `early`, `convgru`, `convgru_dt_input`, `dt_convgru`) over three seeds and scores final-epoch weights on the four validation patients. History dropout lets every arm segment a visit with no earlier scan, so independent volume change covers all six pairs.

Resized scans are held in RAM (limit 2,700 MiB; close other apps on an 8 GB Mac) and are never written to disk. `python tests/phantom.py /tmp/phantom` writes a synthetic cohort for dry runs; numbers from it are not results.

## Day 6 cross-validation on the full cohort

```sh
./run_day6.sh
tail -3 reports/day6_private/console.log
```

The script starts in the background, survives closing Terminal, refuses to start twice, and skips finished runs when restarted. Settings and decision rules are in `configs/day6_cv.json` and were fixed before training.

- `prepare` builds the full pair manifest, checks that every Day 2 pair is reproduced, and freezes the lockbox (the four Day 2 test patients plus patients never used before, 30 in total) and five patient-grouped folds.
- `cache` writes a compressed 8-bit slice cache to `data/processed/day6_cache` (about 2 GB, Git-ignored, development patients only). Delete it when the project ends. This is an agreed exception to the no-disk-cache rule.
- `bench` times width 16 and, if needed, width 8, and picks the wider one that fits in 11 hours. No accuracy is used.
- `train` runs `current`, `convgru` and `convgru_dt_input` for each fold and seed from identical starting weights.
- `src/day6_report.py` writes `reports/day6_cv.md` without patient identifiers.

`PYTHONPATH=tests python tests/phantom6.py /tmp/phantom6` writes a synthetic cohort for dry runs. In it, lockbox scans are empty files, so opening one crashes the run.

## Days 7–9 | Reliability of measured change

- [Day 7](reports/day7_conformal.md) reports empirical interval coverage. The lockbox has already been evaluated. Do not tune on it. The 628 scores repeat 314 pairs across seeds and do not establish a distribution-free guarantee.
- [Day 8](reports/day8_development.md) is the supplied aggregate report. Its protocol hash matches `src/day8.py`. To reproduce locally use `.venv/bin/python src/day8.py`. It writes `reports/day8_aggregate.md`, kept separate from the archived report.
- [Literature notes](docs/literature-review-gaps.md) are preliminary. Claims about priority, distribution-free validity or clinical use require separate verification.
- Day 9 is a post hoc analysis. From the project root on the original machine run:

```sh
./run_day9.sh
```

This runs synthetic checks and verifies the ten Day 8 scores against local development predictions before producing `reports/day9_aggregate.md`. It needs NumPy and the original `reports/day6_private/{pairs.json,split.json,runs/*.json}`. It uses no MRI files, lockbox outcomes, model training or network access. Review the aggregate file before committing it. Keep the private inputs local.

The main Day 9 contrast is size + both disagreement signals versus size + seed disagreement on labels 1–3. Lower interval scores favor adding history. Report width, coverage, fold variation and enhancing tissue separately. The 5% and 10% targets concern patients with any wrong directional call across their observed visits. They do not bound the error rate among calls. Abstention can lower error at the cost of fewer decisions. These exploratory comparisons need independent validation.

## Day 10 uncertainty audit and validation readiness

The [Day 10 aggregate analysis](reports/day10_analysis.md) reproduces Day 8 and Day 9 from the local frozen Day 6 out-of-fold predictions and audits the leave-one-patient-out risk rank. It compares fixed, volume-size, seed-disagreement, temporal-history-disagreement, and combined scores at matched decision coverage, reports patient and fold sensitivity, and tests whether history disagreement improves outer-fold prediction of absolute residual error. It does not open Day 6 lockbox results.

Run the analysis with `.venv/bin/python src/day10.py`. To regenerate the risk-coverage figure from saved private aggregates without rereading predictions, run `.venv/bin/python src/day10.py --figure-only`. The patient-level intermediate data in `reports/day10_private/` and the plot in `figures/day10/` are Git-ignored.

The 5% and 10% rank rules mechanically limit erroneous patients to at most one and two per 25-patient fold, respectively. The observed counts reached those limits in each fold; equal counts across methods are not independent confirmation. Bootstrap intervals condition on fitted models and cutoffs, folds share training data, and this is development-only evidence without an established clinical error guarantee. UCSF-ALPTDG is the planned independent cohort, pending its non-commercial data-use agreement. Its official training partition is reserved for calibration and its 50-patient test partition for one locked evaluation. No external data have been downloaded.

## Day 11 preparation: storage and source integrity

The Day 6 derived slice cache was removed after verifying its 540 visit records and four generated components per visit. It can be rebuilt from the raw data, frozen Day 6 manifests, source code, and configuration without retraining; reconstruction commands and measured sizes are in [the Day 11 preparation report](reports/day11_storage_and_integrity.md). The raw files, models, frozen predictions, splits, figures, logs, and `.venv` were preserved. The project has 26 GiB free at final verification.

A full byte-integrity scan and a new grouped-fold plan are reproducible with:

```sh
df -h .
.venv/bin/python src/day11_integrity.py
.venv/bin/python -m unittest discover -s tests -v
```

The audit requires at least 6 GiB free and writes patient-level match details and the grouped split only under Git-ignored `reports/day11_private/`. Configuration is in `configs/day11_integrity.json`. It found 48 exact file pairs forming six linked patient-ID groups. Eighteen exact matches crossed the historical Day 6 development/lockbox boundary; five development visit links crossed CV folds. One same-patient visit has byte-identical T2-FLAIR and native T1 files, so two adjacent timed pairs are excluded from the new plan pending provider review.

The grouped development pool contains 123 IDs, 119 identity groups and 305 timed pairs in five pair-balanced folds. The old lockbox plus linked counterparts is quarantined as historical data (30 IDs, 80 pairs), not a fresh test set. Days 6–10 need rerunning from grouped folds before their estimates are used as development evidence. Their previous results and the original Day 2 and Day 6 splits remain unchanged. Source identity and acquisition provenance cannot be confirmed from the de-identified NIfTI files and workbook. The 27 GB UCSF archive was not downloaded; no independent longitudinal test cohort is currently available. See [the Day 11 report](reports/day11_storage_and_integrity.md).
