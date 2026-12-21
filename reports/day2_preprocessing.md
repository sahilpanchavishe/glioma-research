# Day 2 preprocessing and temporal pilot

## Official mask definitions

The [TCIA MU-Glioma-Post collection](https://www.cancerimagingarchive.net/collection/mu-glioma-post/) and the [dataset paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC12635165/) define label 1 as nonenhancing tumor core (NETC), 2 as surrounding nonenhancing FLAIR hyperintensity (SNFH; infiltrative tumor **and** vasogenic edema), 3 as enhancing tissue (ET), and 4 as resection cavity (RC). Background is 0. These agree with the local workbook in broad terms, but label 2 is not a pure tumor compartment. The source segmentations were produced by an automated pipeline and refined; local labels must not be treated as independent clinical ground truth. The manifest records every compartment separately and the sum of labels 1–3 only as a descriptive mask-derived measure.

## Temporal manifest and splits

- 72 visits from 25 downloaded patients yield 47 adjacent **observed** visit pairs. Missing intervening nominal timepoints are not synthesized.
- 45 pairs have positive elapsed days and are eligible for time-aware experiments. 2 are excluded because a clinical scan day is missing; see the Git-ignored `reports/day2_private/exclusions.csv`. Untimed pairs remain in the descriptive manifest.
- Pilot patient split (seed 20261221): train 17, validation 4, test 4 patients. All visits and pairs for a patient stay in one partition. Use `filter_partition` before constructing a loader. These are development splits only; with 25 patients they cannot support a publication-grade test estimate.
- Each pair stores visit identifiers, days from diagnosis, elapsed days, individual label 1–4 volumes and changes, and labels 1–3 total change in `reports/day2_private/pairs.csv` and `.json`.

## Longitudinal registration quality

All pairwise T1-native affines map the two grid corners to the same world coordinates (maximum displacement 0.000 mm). This confirms a common coordinate grid but does not prove anatomical registration. On T1-native images downsampled every fourth voxel, nonzero-brain Dice is median 0.966 (range 0.915–0.987); brain centroid separation is median 1.94 mm (maximum 7.52); and within-overlap intensity normalized cross-correlation is median 0.650 (minimum 0.232). These metrics are sensitive to changing brain extraction, anatomy, treatment effects, and intensity; they are QC signals, not registration error bounds. The ignored registration overlay shows the lowest-Dice and median-Dice pairs for review. No new registration transform was estimated or applied.

## Preprocessing and loader

`src/preprocessing.py` lazily opens compressed NIfTI proxies, computes per-visit/per-modality nonzero-region Z-score statistics, extracts three adjacent axial slices from each of four modalities (12 channels), converts the local LPS storage to RAS display orientation, and resizes masks with nearest-neighbour interpolation. It retains scalar statistics, not full MRI arrays. Single-visit and eligible-pair PyTorch datasets use `num_workers=0` to avoid duplicate volume reads and memory pressure. The pilot output is 128 × 128 pixels. Original data stay untouched; no persistent preprocessed volume cache is written.

## Exploratory figures

Git-ignored `figures/day2/` contains cohort volume, temporal gap and change distributions; example patient trajectories; longitudinal image/segmentation overlays; and a raw-versus-normalized comparison. These are descriptive views of the downloaded subset.

## MPS pilot and capacity estimate

The Apple M1 MPS pilot used a 12-channel, 5-class, base-width-8 U-Net (30,469 parameters) at 128 × 128. Batch 1 median forward/backward times were 0.003/0.006 s; batch 2 times were 0.003/0.008 s (one warmup, three measured repetitions). Batch 2 maximum sampled post-backward PyTorch MPS allocated/driver memory was 2.6/68.0 MiB; process maximum RSS was 575.2 MiB. A cold real-data visit/pair loader sample took 0.31/0.58 s; repeating that sample with cached normalization statistics took 0.06/0.13 s. These are forward/backward smoke tests on random tensors, not training throughput or model accuracy.

Using the [TCIA collection's 596-visit count](https://www.cancerimagingarchive.net/collection/mu-glioma-post/) as a planning scenario, all 155 slices per visit would give 46,190 batch-2 steps per epoch. The measured **compute-only** rate implies 0.15 h/epoch or 14.6 h for 100 epochs. A direct extrapolation that also charges the one-sample warm compressed-file loader time for every slice is 1.8 h/epoch; this is a rough I/O scenario, not a measured training epoch. Validation, optimizer updates, augmentation, thermal throttling, and paired-input overhead are excluded. A persistent whole-volume float16 cache plus uint8 masks would require about 44.6 GiB, exceeding the current 11.9 GiB free and the 6 GiB reserve. On-demand slices avoid this cache.


## Limitations and next decision

The sample has only 25 patients and includes missing dates, absent visits, changing post-treatment tissue, and possible residual longitudinal misregistration. Use patient-grouped evaluation, keep label 2 and cavity 4 separate, and treat temporal QC as an input reliability signal. The next modeling step should start with the small 2.5D U-Net configuration and on-demand slices, then validate paired-input registration and calibration on a larger, fully downloaded cohort before publication claims.
