# Day 11 preparation: storage cleanup and data integrity audit

Date: 2026-12-23

## Storage cleanup

The Day 6 cache was verified before removal. It contained 540 visit records and 2,160 files: 540 each of `.img`, `.msk`, `.sup`, and `.json`. All records had their associated payloads and valid compressed-image offsets. The visits corresponded to 314 development pairs (439 unique visits) and 73 lockbox pairs (101 unique visits).

The cache is a derived acceleration artifact, not a unique model result. The image payloads contain cropped and 8-bit-quantized normalized MRI slices; masks and brain-support arrays are generated from the source MRI and masks; JSON indices and crop statistics are computed by the same code. Model checkpoints, frozen predictions, patient splits, reports, and logs are outside the cache and were preserved. The cache builder does not consume predictions.

The cache occupied 2,438,473,363 bytes (about 2.27 GiB). It was removed along with project `src/__pycache__` and `tests/__pycache__` directories. Raw data, checkpoints, private prediction files, patient splits, figures, logs, and `.venv` were preserved. Available disk space was 16 GiB immediately after removal and 26 GiB at final verification; both measurements exceed the 6 GiB reserve.

To rebuild both cache partitions on the original machine, retain the existing raw dataset, frozen Day 6 private manifests, and configs, then run:

```sh
.venv/bin/python src/day6_run.py --stage cache --config configs/day6_cv.json
.venv/bin/python src/day6_lockbox.py --stage cache --config configs/day6_cv.json
```

These commands rebuild development and lockbox visit slices respectively. They do not retrain models. The commands require `reports/day6_private/pairs.json`, `reports/day6_private/split.json`, `configs/day6_cv.json`, `configs/day6_lockbox.json`, and the original data. They should only be run after checking that at least 6 GiB remains free. Cache reconstruction was not run as part of this cleanup.

## Identical raw-file investigation

Every non-empty raw file was SHA-256 hashed. This was a byte-integrity check only: raw file bytes were read for hashes, but no NIfTI volumes were decoded and no model predictions or evaluation outcomes were opened. Exact file names were mapped to patient, timepoint, and modality roles, then compared with the existing Day 6 split metadata. The frozen split remains unchanged.

The audit found 48 pairs of identical non-empty files, with about 233.3 MB of repeated bytes beyond the first copy. Forty-seven matches were across different patient identifiers but the same modality; one was a same-patient cross-modality match (T2-FLAIR and T1 non-contrast). Among the cross-patient matches:

- 18 file matches crossed development and lockbox: 16 MRI files and 2 tumor masks. These represented 4 distinct patient/timepoint links, each with exact matches in all four MRI modalities; 2 links also had an identical tumor mask.
- 29 file matches were within development: 28 MRI files and 1 tumor mask. These represented 7 distinct patient/timepoint links. Five links crossed Day 6 CV folds and two were within one fold.

This is a confirmed duplicate-content integrity issue and a material risk of patient-level leakage. Exact MRI content appears on both sides of the historical development/lockbox boundary, and identical masks also cross that boundary. It cannot be dismissed as merely a filename coincidence. The byte audit does not establish whether the source records are aliases, duplicated exports, or an upstream dataset error; provenance must be checked with the data provider. The same-patient cross-modality match also needs review because two named modalities have identical file bytes.

Historical Day 6–10 results and the frozen split have not been changed. The lockbox results must no longer be described as independent of the development data without resolving this finding. Prior reports remain historical records, not silently corrected results. Re-evaluation requires a documented source-level identity audit and a newly defined, patient-disjoint evaluation protocol; the existing split must remain archived for reproducibility. No individual identifiers or file paths are included in this aggregate report.

## Verification

- Automated suite: 46 tests passed, 0 failed. Tests ran with bytecode writing disabled.
- Post-cleanup free space: 26 GiB at final verification (16 GiB immediately after removal).
- Raw data, checkpoints, frozen predictions, splits, figures, logs, and `.venv`: preserved.
- No external data were downloaded. No manuscript changes were made.

## Day 11 infrastructure readiness

Proceed only with non-data infrastructure work until source provenance is resolved. The first external-validation gate should group observations by verified source-level patient identity and reject any exact duplicate scan content across calibration and evaluation partitions. Record modality, visit, label, and elapsed-time compatibility from official documentation before defining mappings. Do not open any external evaluation outcomes until access terms and the patient-disjoint protocol are approved. No complete UCSF dataset was downloaded.
