# Day 4: extended B1/B2 baseline study

All values below are measured on the frozen development split. This 25-epoch pilot is not a convergence, clinical reliability, or statistical superiority claim. Patient-level records, figures, and checkpoints are Git-ignored.

## Cohort and correctness gate

Day 1–2 established 25 patients, 72 visits, 47 observed pairs and 45 with valid elapsed days. The frozen seed-20261221 split remains 17 training, four validation, and four held-out test patients. The 34 timed training and six timed validation pairs were used throughout; test images and masks were not opened. Day 3 preflight checked train/validation modalities in T1c, T1n, T2f, T2w order, labels 0–4, LPS orientation, 240 × 240 × 155 shape, 1 mm spacing, and common MRI/mask affines. Positive elapsed days and previous-before-current order were enforced. Per-visit, nonzero-MRI Z-scoring uses only the visit being processed. Three adjacent axial slices per modality are resized bilinearly; masks use nearest-neighbour interpolation. Full-volume validation reconstructs each of 155 slices to the native grid, with no validation augmentation or mask-based slice selection.

The ground-truth transform round trip changed **83,338** voxels across six validation masks (median 13,396 per mask). One tiny class-4 instance disappeared. This is a real resolution limit of 128 × 128 nearest-neighbour downsampling, not a label-map bug. Synthetic 2 × 3 × 4 mm voxels yielded 0.024 cm³ per voxel in the automated physical-volume test. MRI-derived brain support, dilated by one native voxel, was selected from training-only measurements: among 2,530,269 training foreground voxels, 20 lay outside the raw nonzero-MRI union and 0 outside its one-voxel dilation. No ground-truth tumor mask enters inference support.

No label-map, affine, temporal-order, physical-volume, Dice, HD95, or checkpoint-resume implementation error was found in the reviewed code and synthetic tests. The measurable transform loss and Day 3 sampling imbalance were pipeline limitations addressed by a locked Day 4 configuration; no raw image or mask was edited.

## Day 3 failure diagnosis and class imbalance

Day 3 used 204 foreground and 68 tumor-free sampled slices (75% foreground). Across the 34 training current masks, class counts on full native volumes and the Day 3 128-pixel sample were:

| Label | Meaning | Native voxels | Native % | Day 3 sampled voxels | Day 4 sampled voxels |
|---:|---|---:|---:|---:|---:|
| 0 | Background | 301,021,731 | 99.1664 | 4,377,755 | 4,397,181 |
| 1 | Nonenhancing core | 69,109 | 0.0228 | 2,981 | 2,527 |
| 2 | FLAIR hyperintensity | 1,819,627 | 0.5994 | 52,283 | 38,683 |
| 3 | Enhancing tissue | 453,188 | 0.1493 | 17,279 | 13,888 |
| 4 | Resection cavity | 188,345 | 0.0620 | 6,150 | 4,169 |

There were 2457 tumor-containing and 2141 tumor-free brain slices in the training current visits. The locked Day 4 sampler selected 136 foreground and 136 tumor-free slices; its class-1, class-3 and class-4 positive voxel counts are lower than Day 3's. Day 3 full-volume validation produced the following measured errors (row = truth, column = prediction for confusion counts in the private audit):

| Day 3 model | Predicted class-2 voxels | Predicted class-3 voxels | Tumor-free slices with false-positive foreground | False-positive foreground voxels on those slices | Foreground voxels beyond MRI support |
|---|---:|---:|---:|---:|---:|
| B1 | 2,022,245 | 234,264 | 418/418 | 887,126 | 454,964 |
| B2 | 1,386,248 | 770,494 | 327/418 | 427,830 | 31,829 |

| Day 3 model | Label | TP voxels | FP voxels | FN voxels | Precision | Recall |
|---|---:|---:|---:|---:|---:|---:|
| B1 | 1 | 0 | 0 | 19,494 | — | 0.000 |
| B1 | 2 | 530,873 | 1,491,372 | 36,071 | 0.263 | 0.936 |
| B1 | 3 | 85,277 | 148,987 | 60,151 | 0.364 | 0.586 |
| B1 | 4 | 4,065 | 66,100 | 76,257 | 0.058 | 0.051 |
| B2 | 1 | 0 | 0 | 19,494 | — | 0.000 |
| B2 | 2 | 485,224 | 901,024 | 81,720 | 0.350 | 0.856 |
| B2 | 3 | 131,169 | 639,325 | 14,259 | 0.170 | 0.902 |
| B2 | 4 | 0 | 0 | 80,322 | — | 0.000 |

| Day 3 model | Label | Ground-truth total cm³ | Predicted total cm³ |
|---|---:|---:|---:|
| B1 | 1 | 19.49 | 0.00 |
| B1 | 2 | 566.94 | 2022.25 |
| B1 | 3 | 145.43 | 234.26 |
| B1 | 4 | 80.32 | 70.16 |
| B2 | 1 | 19.49 | 0.00 |
| B2 | 2 | 566.94 | 1386.25 |
| B2 | 3 | 145.43 | 770.49 |
| B2 | 4 | 80.32 | 0.00 |

Cavity voxels predicted as FLAIR tissue (true label 4 → predicted label 2): B1 32,152, B2 30,426. Day 3 B1 and B2 predicted no class-1 voxels; B2 also predicted no class-4 voxels. The class-2 and class-3 volume excess and tumor-free-slice false positives explain much of their unusually large volume errors. Six fixed training-patient full-volume probes gave pair-mean foreground Dice 0.220 for B1 and 0.197 for B2, versus 0.190 and 0.182 on validation. This descriptive gap is too small to diagnose generalization by itself.

## Locked training protocol

Before training, the shared settings were frozen in `configs/day4_baselines.json`: 128 × 128, width-8 2.5D U-Net on Apple MPS, batch 2, 25 epochs, AdamW at 0.001, cosine decay to 0.00001, seed 20261221, and full-volume validation after each epoch. B1 has 12 current-MRI channels; B2 has 24 previous-plus-current MRI channels. Neither receives elapsed days or a previous mask. The same 272 training examples per epoch consist of four foreground and four tumor-free brain slices per pair, with class-peak foreground inclusion. Every epoch has 136 optimizer steps per model. Small 7° rotations, 3-pixel translations and left/right flips share one transform across all MRI channels and the target; intensity scaling 0.9–1.1 and Gaussian noise SD 0.02 affect MRI only. The bounded two-visit RAM cache and zero DataLoader workers follow Day 3's measured loading benchmark (B1 cold 19.6, warm 152.3 samples/s; B2 cold 11.2, warm 14.8 samples/s with zero workers; 1–2 workers increased RSS). No full-volume disk cache was created.

The original 0.02 background CE weight and 75% foreground slice sampling were associated with widespread false positives. The locked Day 4 loss uses 0.5 present-class soft Dice plus 0.5 cross-entropy with background weight 0.2 and each foreground weight 1 (maximum 5:1 ratio). This is an evidence-motivated bounded adjustment, not a validation-tuned optimum. Both models started from fresh initialization and use identical sampling, augmentation, loss, optimizer steps, and validation. Best checkpoint was chosen by patient-mean foreground Dice; latest and best are retained atomically with batch-offset resume. Selection on only four validation patients remains optimistic.

## Actual epoch-wise results

| Model | Epoch | Train loss | Val loss | Patient FG Dice | ET Dice | LR | Epoch s | Free GiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| B1 | 1 | 0.546 | 0.438 | 0.000 | 0.000 | 0.001000 | 27.3 | 12.82 |
| B1 | 2 | 0.360 | 0.355 | 0.000 | 0.000 | 0.000996 | 26.3 | 12.82 |
| B1 | 3 | 0.312 | 0.331 | 0.000 | 0.000 | 0.000984 | 27.1 | 12.82 |
| B1 | 4 | 0.293 | 0.313 | 0.000 | 0.000 | 0.000965 | 26.7 | 12.82 |
| B1 | 5 | 0.283 | 0.306 | 0.000 | 0.000 | 0.000939 | 26.1 | 12.82 |
| B1 | 6 | 0.278 | 0.297 | 0.000 | 0.000 | 0.000905 | 26.3 | 12.82 |
| B1 | 7 | 0.272 | 0.291 | 0.000 | 0.000 | 0.000866 | 26.9 | 12.82 |
| B1 | 8 | 0.267 | 0.289 | 0.000 | 0.000 | 0.000821 | 26.7 | 12.82 |
| B1 | 9 | 0.263 | 0.286 | 0.000 | 0.000 | 0.000770 | 27.2 | 12.82 |
| B1 | 10 | 0.259 | 0.286 | 0.163 | 0.000 | 0.000716 | 26.8 | 12.82 |
| B1 | 11 | 0.257 | 0.283 | 0.161 | 0.000 | 0.000658 | 26.7 | 12.82 |
| B1 | 12 | 0.254 | 0.277 | 0.167 | 0.000 | 0.000598 | 26.8 | 12.82 |
| B1 | 13 | 0.253 | 0.275 | 0.168 | 0.000 | 0.000536 | 27.0 | 12.82 |
| B1 | 14 | 0.251 | 0.274 | 0.173 | 0.000 | 0.000474 | 26.4 | 12.82 |
| B1 | 15 | 0.248 | 0.276 | 0.170 | 0.000 | 0.000412 | 26.7 | 12.82 |
| B1 | 16 | 0.247 | 0.268 | 0.165 | 0.000 | 0.000352 | 26.8 | 12.82 |
| B1 | 17 | 0.245 | 0.273 | 0.173 | 0.000 | 0.000294 | 26.8 | 12.82 |
| B1 | 18 | 0.244 | 0.269 | 0.170 | 0.000 | 0.000240 | 26.8 | 12.82 |
| B1 | 19 | 0.243 | 0.271 | 0.171 | 0.000 | 0.000189 | 26.9 | 12.82 |
| B1 | 20 | 0.242 | 0.273 | 0.172 | 0.000 | 0.000144 | 26.9 | 12.82 |
| B1 | 21 | 0.242 | 0.269 | 0.175 | 0.000 | 0.000105 | 27.3 | 12.82 |
| B1 | 22 | 0.241 | 0.270 | 0.175 | 0.000 | 0.000071 | 28.8 | 12.82 |
| B1 | 23 | 0.241 | 0.270 | 0.175 | 0.000 | 0.000045 | 26.7 | 12.82 |
| B1 | 24 | 0.240 | 0.271 | 0.175 | 0.000 | 0.000026 | 27.7 | 12.82 |
| B1 | 25 | 0.241 | 0.271 | 0.175 | 0.000 | 0.000014 | 27.0 | 12.82 |
| B2 | 1 | 0.688 | 0.512 | 0.149 | 0.000 | 0.001000 | 43.6 | 12.82 |
| B2 | 2 | 0.396 | 0.342 | 0.132 | 0.000 | 0.000996 | 43.6 | 12.82 |
| B2 | 3 | 0.289 | 0.277 | 0.190 | 0.083 | 0.000984 | 46.0 | 12.81 |
| B2 | 4 | 0.243 | 0.270 | 0.230 | 0.344 | 0.000965 | 44.4 | 12.81 |
| B2 | 5 | 0.220 | 0.228 | 0.293 | 0.472 | 0.000939 | 43.9 | 12.80 |
| B2 | 6 | 0.202 | 0.225 | 0.282 | 0.456 | 0.000905 | 44.0 | 12.80 |
| B2 | 7 | 0.195 | 0.218 | 0.298 | 0.489 | 0.000866 | 44.7 | 12.80 |
| B2 | 8 | 0.187 | 0.206 | 0.287 | 0.447 | 0.000821 | 45.6 | 12.80 |
| B2 | 9 | 0.178 | 0.207 | 0.354 | 0.525 | 0.000770 | 43.9 | 12.80 |
| B2 | 10 | 0.174 | 0.217 | 0.337 | 0.465 | 0.000716 | 44.4 | 12.80 |
| B2 | 11 | 0.173 | 0.201 | 0.367 | 0.516 | 0.000658 | 44.2 | 12.80 |
| B2 | 12 | 0.159 | 0.212 | 0.364 | 0.515 | 0.000598 | 44.1 | 12.80 |
| B2 | 13 | 0.160 | 0.204 | 0.366 | 0.507 | 0.000536 | 44.4 | 12.80 |
| B2 | 14 | 0.155 | 0.205 | 0.371 | 0.503 | 0.000474 | 44.1 | 12.81 |
| B2 | 15 | 0.150 | 0.210 | 0.379 | 0.545 | 0.000412 | 44.3 | 12.81 |
| B2 | 16 | 0.147 | 0.202 | 0.378 | 0.517 | 0.000352 | 44.4 | 12.81 |
| B2 | 17 | 0.147 | 0.211 | 0.379 | 0.529 | 0.000294 | 44.5 | 12.80 |
| B2 | 18 | 0.146 | 0.199 | 0.380 | 0.538 | 0.000240 | 44.8 | 12.80 |
| B2 | 19 | 0.142 | 0.212 | 0.374 | 0.558 | 0.000189 | 44.1 | 12.80 |
| B2 | 20 | 0.141 | 0.209 | 0.389 | 0.560 | 0.000144 | 44.4 | 12.80 |
| B2 | 21 | 0.139 | 0.202 | 0.390 | 0.562 | 0.000105 | 44.6 | 12.80 |
| B2 | 22 | 0.138 | 0.209 | 0.388 | 0.564 | 0.000071 | 47.5 | 12.80 |
| B2 | 23 | 0.138 | 0.204 | 0.391 | 0.564 | 0.000045 | 46.9 | 12.80 |
| B2 | 24 | 0.137 | 0.206 | 0.391 | 0.565 | 0.000026 | 45.3 | 12.80 |
| B2 | 25 | 0.137 | 0.207 | 0.388 | 0.565 | 0.000014 | 45.1 | 12.80 |

## B0, B1 and B2 final validation metrics

B0 is **oracle persistence**: it uses the previous ground-truth mask on the common grid and predicts zero change. B1/B2 are MRI-only. Dice and change MAE in the first table are patient-balanced; RMSE and signed bias are pair-level. Volume-change errors there use the previous ground-truth volume as the reference so they remain comparable with Day 3. The true change is current GT minus previous GT for labels 1–3.

| Model | Best epoch | Parameters | Patient FG Dice | Patient ET Dice | GT-reference change MAE cm³ | RMSE cm³ | Signed bias cm³ | Inference s/pair |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B0 | — | 0 | 0.195 | 0.168 | 59.24 | 79.05 | 27.83 | 0.007 |
| B1 | 23 | 30,469 | 0.175 | 0.000 | 16.26 | 17.04 | 9.02 | 0.420 |
| B2 | 23 | 31,333 | 0.391 | 0.564 | 17.61 | 19.46 | -7.68 | 0.410 |

| Model | Day 3 FG Dice | Day 4 FG Dice | Absolute Δ | Percent Δ | Day 3 ET Dice | Day 4 ET Dice | Day 3 change MAE cm³ | Day 4 change MAE cm³ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| B0 | 0.195 | 0.195 | +0.000 | +0.0% | 0.168 | 0.168 | 59.24 | 59.24 |
| B1 | 0.193 | 0.175 | -0.017 | -9.0% | 0.314 | 0.000 | 248.93 | 16.26 |
| B2 | 0.186 | 0.391 | +0.205 | +110.4% | 0.261 | 0.564 | 231.61 | 17.61 |

| Model | ET Dice absolute Δ | ET Dice percent Δ | GT-ref MAE reduction cm³ | GT-ref MAE reduction % |
|---|---:|---:|---:|---:|
| B0 | +0.000 | +0.0% | +0.00 | +0.0% |
| B1 | -0.314 | -100.0% | +232.67 | +93.5% |
| B2 | +0.303 | +116.2% | +214.01 | +92.4% |

The Day 3 comparison uses the same six eligible pairs and patient-mean Dice convention. Day 4 also changes sampling, loss, augmentation, duration and MRI-only support, so any difference cannot be attributed to one change. Three versus 25 epochs does not establish convergence.

### Per-class segmentation

Dice, HD95 and volume error are patient-balanced; precision and recall are pooled voxel counts over six pairs. HD95 is in physical millimetres. Relative volume error is undefined for zero true volume.

| Model | Label | Dice | HD95 mm | Abs volume error cm³ | Relative error | Precision | Recall | FP absent cases | Missed cases | Both absent |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B0 | 1 | 0.061 | 25.7 | 6.65 | 3.91 | 0.068 | 0.125 | 2 | 0 | 0 |
| B0 | 2 | 0.392 | 19.6 | 31.13 | 0.97 | 0.388 | 0.465 | 0 | 0 | 0 |
| B0 | 3 | 0.168 | 19.4 | 21.78 | 15.11 | 0.219 | 0.277 | 0 | 0 | 0 |
| B0 | 4 | 0.157 | 33.1 | 7.87 | 3.56 | 0.464 | 0.369 | 0 | 1 | 0 |
| B1 | 1 | 0.000 | — | 2.61 | 1.00 | — | 0.000 | 0 | 4 | 2 |
| B1 | 2 | 0.660 | 11.7 | 37.48 | 0.38 | 0.618 | 0.857 | 0 | 0 | 0 |
| B1 | 3 | 0.000 | — | 23.82 | 1.00 | — | 0.000 | 0 | 6 | 0 |
| B1 | 4 | 0.000 | — | 16.20 | 1.00 | — | 0.000 | 0 | 6 | 0 |
| B2 | 1 | 0.001 | 33.1 | 2.60 | 1.00 | 0.326 | 0.001 | 0 | 1 | 2 |
| B2 | 2 | 0.695 | 12.9 | 14.97 | 0.47 | 0.771 | 0.736 | 0 | 0 | 0 |
| B2 | 3 | 0.564 | 32.4 | 2.96 | 0.89 | 0.759 | 0.752 | 0 | 0 | 0 |
| B2 | 4 | 0.238 | 53.8 | 9.68 | 319.51 | 0.355 | 0.249 | 0 | 0 | 0 |

| Day 4 model | Tumor-free slices with predicted foreground | FP foreground voxels there | Predicted foreground outside raw MRI support | Cavity → FLAIR voxels |
|---|---:|---:|---:|---:|
| B1 | 22/418 | 422 | 346 | 48,355 |
| B2 | 82/418 | 22,439 | 75 | 12,510 |

B1 selected-checkpoint predicted voxel counts for labels 0–4: 52,782,025, 0, 785,975, 0, 0.
B2 selected-checkpoint predicted voxel counts for labels 0–4: 52,825,854, 46, 541,616, 144,120, 56,364.

For an empty class in both masks, Dice and HD95 are undefined; one-sided empty Dice is zero and HD95 undefined. Undefined values are omitted only from the corresponding mean and counted above. Extremely large relative errors for near-zero true cavity volume should not be read as stable calibration. Per-class false-positive, false-negative and confusion counts are saved privately. No case was silently dropped.

## Independently predicted volume change

For B1, both previous and current visits were segmented independently with the current-only model (six pairs, four patients). For B2, the previous visit could be segmented only when its own earlier MRI existed in the eligible validation history (two pairs, two patients). No later visit was used to predict an earlier one. The two-pair shared subset is the only like-for-like B1/B2 independent comparison; it is too small for ranking. Predicted-mask persistence uses the predicted previous mask at the current visit where available. B0 uses a previous **ground-truth** mask and is not an independent-prediction method.

| Protocol | Model | Pairs | Patients | Pair MAE cm³ | Patient MAE cm³ | RMSE cm³ | Signed bias cm³ |
|---|---|---:|---:|---:|---:|---:|---:|
| Oracle persistence | B0 | 6 | 4 | 66.92 | 59.24 | 79.05 | 27.83 |
| Previous-GT reference | B1 | 6 | 4 | 14.08 | 16.26 | 17.04 | 9.02 |
| Previous-GT reference | B2 | 6 | 4 | 17.29 | 17.61 | 19.46 | -7.68 |
| Independent | B1 | 6 | 4 | 4.78 | 4.40 | 6.97 | -3.00 |
| Independent | B2 | 2 | 2 | 30.66 | 30.66 | 32.30 | 30.66 |
| Independent shared subset | B1 | 2 | 2 | 0.78 | 0.78 | 1.08 | 0.74 |
| Independent shared subset | B2 | 2 | 2 | 30.66 | 30.66 | 32.30 | 30.66 |
| Predicted-mask persistence | B1 | 6 | 4 | 66.92 | 59.24 | 79.05 | 27.83 |
| Predicted-mask persistence | B2 | 2 | 2 | 118.01 | 118.01 | 118.58 | 118.01 |

B1's low total independent-change MAE is driven by cancellation: its label-2 and label-3 independent MAEs are much larger than its total-burden MAE. It is therefore not evidence of well-calibrated compartment changes. B2's two-pair independent estimate is too small to interpret as a stable comparison. Per-compartment independent change errors are reported separately; total-burden change includes labels 1–3 only and keeps resection cavity distinct.

| Model | Label | Independent pairs | MAE cm³ | RMSE cm³ | Signed bias cm³ |
|---|---:|---:|---:|---:|---:|
| B1 | 1 | 6 | 7.01 | 8.45 | 2.74 |
| B1 | 2 | 6 | 29.61 | 35.53 | -12.15 |
| B1 | 3 | 6 | 25.41 | 32.30 | 6.41 |
| B1 | 4 | 6 | 8.63 | 12.01 | -2.74 |
| B2 | 1 | 2 | 9.04 | 9.86 | 9.04 |
| B2 | 2 | 2 | 18.47 | 18.86 | 18.47 |
| B2 | 3 | 2 | 3.15 | 3.94 | 3.15 |
| B2 | 4 | 2 | 12.32 | 13.98 | -12.32 |

## Registration and small-lesion description

Day 2 registration QC on these six pairs had median T1n NCC 0.390; median elapsed gap was 74 days. The median absolute true burden change was 63.68 cm³ and median current cavity volume 4.35 cm³. Affines agree on one atlas grid, but this does not prove anatomical alignment. Subgroups below are descriptive and overlap; no significance test or causal interpretation was used.

| Subgroup | Pairs | Patients | B1 FG Dice | B2 FG Dice | B1 GT-ref MAE cm³ | B2 GT-ref MAE cm³ |
|---|---:|---:|---:|---:|---:|---:|
| small et below 1 cm3 | 1 | 1 | 0.069 | 0.084 | 3.30 | 28.81 |
| et at least 1 cm3 | 5 | 4 | 0.192 | 0.431 | 16.24 | 14.98 |
| ncc below median | 3 | 3 | 0.146 | 0.325 | 16.88 | 25.42 |
| ncc at or above median | 3 | 3 | 0.197 | 0.421 | 11.28 | 9.16 |
| gap above median | 3 | 2 | 0.133 | 0.298 | 6.75 | 17.88 |
| gap at or below median | 3 | 2 | 0.210 | 0.448 | 21.41 | 16.69 |
| absolute change above median | 3 | 2 | 0.172 | 0.317 | 12.37 | 18.20 |
| cavity above median | 3 | 3 | 0.172 | 0.339 | 16.87 | 18.58 |

## Resource use, figures and limitations

B1: 25 complete epochs, 3,400 optimizer steps, 6,800 sampled examples, 6.8 min measured training steps and 4.5 min full-volume validation; 11.2 min end-to-end model run. Peak sampled process RSS 1310.4 MiB; peak MPS driver allocation 59.5 MiB. Best epoch 23. Minimum sampled free disk 12.82 GiB.
B2: 25 complete epochs, 3,400 optimizer steps, 6,800 sampled examples, 12.4 min measured training steps and 6.3 min full-volume validation; 18.6 min end-to-end model run. Peak sampled process RSS 1310.4 MiB; peak MPS driver allocation 59.5 MiB. Best epoch 23. Minimum sampled free disk 12.80 GiB.

Free disk at report generation: 12.78 GiB, above the 6 GiB reserve. Thermal state was not directly measurable. B0 inference timing measures the in-memory mask copy; B1/B2 timing measures model forward passes. These timings exclude NIfTI decompression, resizing and metric calculation. Private `figures/day4/` includes epoch curves, comparison, confusion matrices, volume plots, Bland–Altman-style change plots and MRI/segmentation overlays. Their underlying history, case and audit JSON is in `reports/day4_private/`.

Runtime environment: Python 3.12.5, PyTorch 2.16.0, NumPy 2.5.5, NiBabel 5.5.0, SciPy 1.18.1, Matplotlib 3.11.2.

The 128-pixel round trip limits small-lesion fidelity. Day 3 had severe false positives; Day 4 loss and sampling changes may trade false positives for missed small lesions. Four validation patients and just two B2 independent-history pairs cannot support stable model ranking, significance tests, volume calibration, or clinical use. Day 2 QC signals mix anatomy, treatment effects and possible registration mismatch; no new registration was justified by these data. The held-out test remains untouched. No proposed time-aware model was built.

## Recommended next experiments

Before a proposed-model prototype, review class-specific false negatives, foreground probabilities and the 128-pixel transform loss on training data; run a predeclared small set of training-only ablations for sampling and bounded CE weights, while keeping validation use limited. Quantify the effect of native or higher in-plane resolution within the 8 GB memory budget and investigate mask-derived versus MRI-derived support only on training data. For publication-quality work, enlarge the cohort, freeze a validation protocol, obtain a truly independent external or held-out evaluation after design lock, repeat patient-grouped seeds, assess segmentation uncertainty and volume-change calibration, and validate registration and cavity handling. Do not infer temporal superiority from this six-pair pilot.
