# Day 11: data integrity and leakage remediation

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

The audit scanned all 2,978 non-empty NIfTI files in the local collection. Local counts were 203 patient IDs, 594 complete visits, two incomplete visits, 391 adjacent observed pairs, and 387 positive elapsed-time pairs from 153 patients. The audit found 48 pairs of byte-identical files, with 233,316,843 repeated bytes beyond the first copy. Forty-seven were across different patient IDs and the same modality: 11 pairs for each of four MRI modalities and three tumor-mask pairs. One match was within a patient visit but across T2-FLAIR and native T1 modalities.

All 48 duplicate pairs had identical NIfTI geometry and header fields; there were no geometry disagreements, NIfTI extensions, or nonempty description fields. The four MRI modalities in the cross-patient links therefore carry exactly the same file bytes, including the NIfTI header and voxel payload. These are exact-copy findings, not perceptual similarity matches.

The clinical workbook has one de-identified row for each of the 203 IDs, but does not provide acquisition UIDs. Across the six linked patient-ID pairs, race, primary diagnosis, and grade agree in all six; sex agrees in five and differs in one; age at diagnosis agrees in three and differs in three. For the 47 cross-patient identical file matches, the named timepoint index is the same in 31 and differs in 16. The workbook's days-from-diagnosis value agrees in 22 matched files and differs in 25. Thus the rows do not establish a consistent source identity or scan date for the exact copies.

The [TCIA collection page](https://www.cancerimagingarchive.net/collection/mu-glioma-post/) lists 203 subjects and 2,978 NIfTI images. Its data description says protected identifiers such as medical-record and accession numbers are removed during de-identification. The same page says duplicate cases were excluded before the final 203-patient cohort; the byte-identical files under separate patient IDs are a discrepancy that warrants curator review. The [dataset paper](https://doi.org/10.1038/s41597-025-06011-7) describes 203 patients and 594 post-treatment timepoints, consistent with the locally complete visits. The available NIfTI headers and workbook cannot identify the originating DICOM study/series or confirm whether the six linked IDs are aliases, duplicated exports, or a curation error. Provider-level provenance confirmation remains unresolved.

The Day 2 25-patient split had no byte-identical files crossing its train/validation/test boundaries: 16 matches were within its training patients, while nine linked an original pilot test patient to an ID outside that pilot. Those outside IDs were later included in the expanded Day 6 cohort. The original Day 2 split is preserved. The Day 5 inner split was separately checked: none of its exact-duplicate file matches crossed its inner fit/validation boundary.

Among the Day 6 matches:

- 18 file matches crossed development and historical lockbox: 16 MRI files and 2 tumor masks. They represented four visit links across two linked patient-ID pairs; each visit link had exact copies in all four MRI modalities, and two also had identical masks.
- 29 file matches were within development: 28 MRI files and one tumor mask. They represented seven visit links across four linked patient-ID pairs. Twenty file matches crossed folds; nine were within one fold. Five visit links crossed folds and two were within a fold.

This is a confirmed duplicate-content integrity issue and a material patient-level leakage path. Exact MRI content and two masks appear on both sides of the historical development/lockbox boundary. The same-patient T2-FLAIR/native-T1 copy is a modality-integrity problem until the provider verifies it. It is not possible to infer which patient-ID row or modality should be corrected from local data alone.

Historical Day 6–10 results and the frozen split have not been changed. The lockbox results must no longer be described as independent of the development data without resolving this finding. Prior reports remain historical records, not silently corrected results. Re-evaluation requires a documented source-level identity audit and a newly defined, patient-disjoint evaluation protocol; the existing split must remain archived for reproducibility. No individual identifiers or file paths are included in this aggregate report.

## Leakage-resistant grouping and usable cohort

The automated audit is implemented in `src/day11_integrity.py`, with settings in `configs/day11_integrity.json`. It hashes non-empty NIfTI files, builds connected components over patient IDs linked by exact duplicate files, excludes timed pairs touching the one suspect same-patient cross-modality visit, and writes patient-level links and fold membership only to Git-ignored `reports/day11_private/`.

The new split is separate from the frozen Day 2 and Day 6 splits. It quarantines the 28 eligible patients in the old Day 6 lockbox and the two development IDs linked to them. The quarantine contains 30 patient IDs, 28 independent identity groups, and 80 timed pair records. These patients are historically accessed and are **not** an independent test set. The remaining development pool has 123 patient IDs, 119 linked-identity groups, and 305 timed pair records after removing two suspect intervals. It is assigned to five grouped CV folds with 61 timed pairs per fold (patient-ID counts: 25, 25, 25, 23, 25). Each fold is a validation partition against the other four folds; every linked component stays in one fold. This is a reproducible development plan, not a new test set.

Across the full timed-pair cohort, excluding the two modality-suspect intervals leaves 385 pair records from 153 IDs. The six linked components reduce the independent identity-group count from 153 to 147. Pair records are retained as observations, but linked patient IDs must be treated as one group and must not be counted as independent patients. No raw file is deleted or rewritten.

## Previous experiment impact

- **Days 1–4:** descriptive and 25-patient pilot outputs remain historical. The original 17/4/4 split has no exact duplicate file crossing among its train, validation, and test patients. Its test data are not a future fresh test cohort because an original test patient has exact copies in IDs added to Day 6.
- **Day 5:** its inner training/validation split has no exact duplicate file crossing. The original training partition does contain linked IDs, so training examples are not fully independent; retain results as exploratory and rerun only if relying on those estimates.
- **Day 6 CV:** rerun. Exact copies crossed five CV visit links and 20 file matches crossed folds. Use the new grouped development folds and keep the modality-suspect intervals excluded.
- **Day 6 lockbox and Day 7:** preserve outputs, but do not use their metrics as independent lockbox evidence. Two linked development patient IDs carried exact scans into the old lockbox. A same-cohort rerun cannot restore independent-test status.
- **Days 8–10:** rerun from new leakage-resistant out-of-fold predictions before using their uncertainty or decision-rate findings as development evidence. Their original inputs came from the Day 6 CV folds with duplicate-linked patients across folds.

The current local cohort has no fresh independent longitudinal test set. The 50 IDs without a valid timed pair are not a substitute for an independent temporal cohort, and their prior access history is not fully tracked. The proposed UCSF archive is approximately 27 GB, larger than the current free space while maintaining the required reserve; it was not downloaded.

## Verification

- Automated suite after Day 11 tooling: 51 tests passed, 0 failed. Tests ran with bytecode writing disabled.
- The Day 11 grouped split reproduced byte-for-byte under two different `PYTHONHASHSEED` settings.
- Post-cleanup free space: 26 GiB at final check; maintain at least 6 GiB before any later cache reconstruction.
- Raw data, checkpoints, frozen predictions, splits, figures, logs, and `.venv`: preserved.
- No external data were downloaded. No manuscript changes were made.

## Day 11 infrastructure readiness

Run the audit again with `.venv/bin/python src/day11_integrity.py`; it stops when free space is below 6 GiB and writes no raw-data outputs. Run tests with `.venv/bin/python -m unittest discover -s tests -v`. Continue only with non-data infrastructure until the source curator resolves identity, visit, and modality provenance. Do not download the UCSF archive or call any existing local test pool independent.
