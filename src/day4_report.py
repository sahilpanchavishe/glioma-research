"""Write an aggregate-only Day 4 report from private measurements."""
from __future__ import annotations

import json
import math
import shutil
import statistics
import sys
from importlib.metadata import version
from pathlib import Path

P=Path("reports/day4_private")
OUT=Path("reports/day4_baseline_improvement.md")
DAY3={"b0":{"dice":.19464,"et":.168,"mae":59.24},
      "b1":{"dice":.19251,"et":.314,"mae":248.93},
      "b2":{"dice":.18593,"et":.261,"mae":231.61}}
NAMES={1:"Nonenhancing core",2:"FLAIR hyperintensity",3:"Enhancing tissue",4:"Resection cavity"}


def f(x,d=3):
    return "—" if x is None else f"{x:.{d}f}"


def main():
    audit=json.loads((P/"audit.json").read_text())
    final=json.loads((P/"final_summary.json").read_text())
    cases=json.loads((P/"final_cases.json").read_text())
    audits=json.loads((P/"final_audits.json").read_text())
    failure=json.loads((P/"failure_analysis.json").read_text())
    histories={m:json.loads((P/f"{m}_history.json").read_text()) for m in ("b1","b2")}
    runtimes=json.loads((P/"run_times.json").read_text())
    config=json.loads(Path("configs/day4_baselines.json").read_text())
    preflight=json.loads(Path("reports/day3_private/preflight.json").read_text())
    balance=audit["training_balance"]
    day4_balance=json.loads((P/"day4_balance.json").read_text())
    support=json.loads((P/"brain_support_audit.json").read_text())
    lines=["# Day 4: extended B1/B2 baseline study", "",
       "All values below are measured on the frozen development split. This 25-epoch pilot is not a convergence, clinical reliability, or statistical superiority claim. Patient-level records, figures, and checkpoints are Git-ignored.","",
       "## Cohort and correctness gate","",
       "Day 1–2 established 25 patients, 72 visits, 47 observed pairs and 45 with valid elapsed days. The frozen seed-20261221 split remains 17 training, four validation, and four held-out test patients. The 34 timed training and six timed validation pairs were used throughout; test images and masks were not opened. Day 3 preflight checked train/validation modalities in T1c, T1n, T2f, T2w order, labels 0–4, LPS orientation, 240 × 240 × 155 shape, 1 mm spacing, and common MRI/mask affines. Positive elapsed days and previous-before-current order were enforced. Per-visit, nonzero-MRI Z-scoring uses only the visit being processed. Three adjacent axial slices per modality are resized bilinearly; masks use nearest-neighbour interpolation. Full-volume validation reconstructs each of 155 slices to the native grid, with no validation augmentation or mask-based slice selection.","",
       f"The ground-truth transform round trip changed **{sum(x['changed_voxels'] for x in audit['roundtrip']):,}** voxels across six validation masks (median {statistics.median(x['changed_voxels'] for x in audit['roundtrip']):,.0f} per mask). One tiny class-4 instance disappeared. This is a real resolution limit of 128 × 128 nearest-neighbour downsampling, not a label-map bug. Synthetic 2 × 3 × 4 mm voxels yielded 0.024 cm³ per voxel in the automated physical-volume test. MRI-derived brain support, dilated by one native voxel, was selected from training-only measurements: among {support['foreground_voxels']:,} training foreground voxels, {support['outside_raw_mri_union']} lay outside the raw nonzero-MRI union and {support['outside_one_voxel_dilation']} outside its one-voxel dilation. No ground-truth tumor mask enters inference support.","",
       "No label-map, affine, temporal-order, physical-volume, Dice, HD95, or checkpoint-resume implementation error was found in the reviewed code and synthetic tests. The measurable transform loss and Day 3 sampling imbalance were pipeline limitations addressed by a locked Day 4 configuration; no raw image or mask was edited.","",
       "## Day 3 failure diagnosis and class imbalance","",
       "Day 3 used 204 foreground and 68 tumor-free sampled slices (75% foreground). Across the 34 training current masks, class counts on full native volumes and the Day 3 128-pixel sample were:","",
       "| Label | Meaning | Native voxels | Native % | Day 3 sampled voxels | Day 4 sampled voxels |","|---:|---|---:|---:|---:|---:|"]
    total=sum(balance["full_native_voxels"]); sample_total=sum(balance["sampled_128_voxels"])
    for k in range(5):
        lines.append(f"| {k} | {('Background' if k==0 else NAMES[k])} | {balance['full_native_voxels'][k]:,} | {100*balance['full_native_voxels'][k]/total:.4f} | {balance['sampled_128_voxels'][k]:,} | {day4_balance['sampled_128_voxels'][k]:,} |")
    lines += ["",f"There were {balance['full_tumor_slices']} tumor-containing and {balance['full_tumor_free_brain_slices']} tumor-free brain slices in the training current visits. The locked Day 4 sampler selected {day4_balance['sampled_foreground_slices']} foreground and {day4_balance['sampled_tumor_free_slices']} tumor-free slices; its class-1, class-3 and class-4 positive voxel counts are lower than Day 3's. Day 3 full-volume validation produced the following measured errors (row = truth, column = prediction for confusion counts in the private audit):","",
              "| Day 3 model | Predicted class-2 voxels | Predicted class-3 voxels | Tumor-free slices with false-positive foreground | False-positive foreground voxels on those slices | Foreground voxels beyond MRI support |","|---|---:|---:|---:|---:|---:|"]
    for m in ("b1","b2"):
        a=[x[m] for x in audit["validation_cases"]]
        pred=[sum(x["predicted_voxels"][k] for x in a) for k in range(5)]
        lines.append(f"| {m.upper()} | {pred[2]:,} | {pred[3]:,} | {sum(x['tumor_free_slices_with_predicted_foreground'] for x in a)}/{sum(x['tumor_free_slices'] for x in a)} | {sum(x['tumor_free_predicted_foreground_voxels'] for x in a):,} | {sum(x['predicted_foreground_beyond_mri_brain_voxels'] for x in a):,} |")
    lines += ["","| Day 3 model | Label | TP voxels | FP voxels | FN voxels | Precision | Recall |","|---|---:|---:|---:|---:|---:|---:|"]
    for m in ("b1","b2"):
        a=[x[m] for x in audit["validation_cases"]]
        for k in range(1,5):
            tp=sum(x["classes"][str(k)]["tp_voxels"] for x in a)
            fp=sum(x["classes"][str(k)]["fp_voxels"] for x in a)
            fn=sum(x["classes"][str(k)]["fn_voxels"] for x in a)
            lines.append(f"| {m.upper()} | {k} | {tp:,} | {fp:,} | {fn:,} | {f(tp/(tp+fp) if tp+fp else None)} | {f(tp/(tp+fn) if tp+fn else None)} |")
    lines += ["","| Day 3 model | Label | Ground-truth total cm³ | Predicted total cm³ |","|---|---:|---:|---:|"]
    for m in ("b1","b2"):
        a=[x[m] for x in audit["validation_cases"]]
        for k in range(1,5):
            lines.append(f"| {m.upper()} | {k} | {sum(x['true_volumes_cm3'][str(k)] for x in a):.2f} | {sum(x['predicted_volumes_cm3'][str(k)] for x in a):.2f} |")
    lines += ["",f"Cavity voxels predicted as FLAIR tissue (true label 4 → predicted label 2): B1 {sum(x['b1']['confusion'][4][2] for x in audit['validation_cases']):,}, B2 {sum(x['b2']['confusion'][4][2] for x in audit['validation_cases']):,}. Day 3 B1 and B2 predicted no class-1 voxels; B2 also predicted no class-4 voxels. The class-2 and class-3 volume excess and tumor-free-slice false positives explain much of their unusually large volume errors. Six fixed training-patient full-volume probes gave pair-mean foreground Dice " +
              f"{f(statistics.mean(x['b1']['macro_dice'] for x in audit['training_probe_cases']))} for B1 and {f(statistics.mean(x['b2']['macro_dice'] for x in audit['training_probe_cases']))} for B2, versus {f(statistics.mean(x['b1']['macro_dice'] for x in audit['validation_cases']))} and {f(statistics.mean(x['b2']['macro_dice'] for x in audit['validation_cases']))} on validation. This descriptive gap is too small to diagnose generalization by itself.","",
              "## Locked training protocol","",
              "Before training, the shared settings were frozen in `configs/day4_baselines.json`: 128 × 128, width-8 2.5D U-Net on Apple MPS, batch 2, 25 epochs, AdamW at 0.001, cosine decay to 0.00001, seed 20261221, and full-volume validation after each epoch. B1 has 12 current-MRI channels; B2 has 24 previous-plus-current MRI channels. Neither receives elapsed days or a previous mask. The same 272 training examples per epoch consist of four foreground and four tumor-free brain slices per pair, with class-peak foreground inclusion. Every epoch has 136 optimizer steps per model. Small 7° rotations, 3-pixel translations and left/right flips share one transform across all MRI channels and the target; intensity scaling 0.9–1.1 and Gaussian noise SD 0.02 affect MRI only. The bounded two-visit RAM cache and zero DataLoader workers follow Day 3's measured loading benchmark (B1 cold 19.6, warm 152.3 samples/s; B2 cold 11.2, warm 14.8 samples/s with zero workers; 1–2 workers increased RSS). No full-volume disk cache was created.","",
              "The original 0.02 background CE weight and 75% foreground slice sampling were associated with widespread false positives. The locked Day 4 loss uses 0.5 present-class soft Dice plus 0.5 cross-entropy with background weight 0.2 and each foreground weight 1 (maximum 5:1 ratio). This is an evidence-motivated bounded adjustment, not a validation-tuned optimum. Both models started from fresh initialization and use identical sampling, augmentation, loss, optimizer steps, and validation. Best checkpoint was chosen by patient-mean foreground Dice; latest and best are retained atomically with batch-offset resume. Selection on only four validation patients remains optimistic.","",
              "## Actual epoch-wise results","",
              "| Model | Epoch | Train loss | Val loss | Patient FG Dice | ET Dice | LR | Epoch s | Free GiB |","|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for m in ("b1","b2"):
        for h in histories[m]:
            lines.append(f"| {m.upper()} | {h['epoch']} | {f(h['train_loss'])} | {f(h['validation_loss'])} | {f(h['patient_metrics']['macro_foreground_dice'])} | {f(h['patient_metrics']['enhancing_tissue_dice'])} | {h['learning_rate']:.6f} | {h['epoch_seconds']:.1f} | {h['free_disk_gib']:.2f} |")
    lines += ["","## B0, B1 and B2 final validation metrics","",
              "B0 is **oracle persistence**: it uses the previous ground-truth mask on the common grid and predicts zero change. B1/B2 are MRI-only. Dice and change MAE in the first table are patient-balanced; RMSE and signed bias are pair-level. Volume-change errors there use the previous ground-truth volume as the reference so they remain comparable with Day 3. The true change is current GT minus previous GT for labels 1–3.","",
              "| Model | Best epoch | Parameters | Patient FG Dice | Patient ET Dice | GT-reference change MAE cm³ | RMSE cm³ | Signed bias cm³ | Inference s/pair |","|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for m in ("b0","b1","b2"):
        s=final[m];c=s["previous_gt_reference_change"]
        lines.append(f"| {m.upper()} | {s['best_epoch'] or '—'} | {s['parameters']:,} | {f(s['patient_mean']['macro_foreground_dice'])} | {f(s['patient_mean']['enhancing_tissue_dice'])} | {f(c['patient_mean_mae_cm3'],2)} | {f(c['rmse_cm3'],2)} | {f(c['signed_bias_cm3'],2)} | {f(s['pair_mean']['inference_seconds_per_pair'])} |")
    lines += ["","| Model | Day 3 FG Dice | Day 4 FG Dice | Absolute Δ | Percent Δ | Day 3 ET Dice | Day 4 ET Dice | Day 3 change MAE cm³ | Day 4 change MAE cm³ |","|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for m in ("b0","b1","b2"):
        s=final[m]; d=DAY3[m].copy(); dice=s["patient_mean"]["macro_foreground_dice"]
        if m=="b0":
            d={"dice":dice,"et":s["patient_mean"]["enhancing_tissue_dice"],
               "mae":s["previous_gt_reference_change"]["patient_mean_mae_cm3"]}
        lines.append(f"| {m.upper()} | {f(d['dice'])} | {f(dice)} | {dice-d['dice']:+.3f} | {100*(dice-d['dice'])/d['dice']:+.1f}% | {f(d['et'])} | {f(s['patient_mean']['enhancing_tissue_dice'])} | {d['mae']:.2f} | {s['previous_gt_reference_change']['patient_mean_mae_cm3']:.2f} |")
    lines += ["","| Model | ET Dice absolute Δ | ET Dice percent Δ | GT-ref MAE reduction cm³ | GT-ref MAE reduction % |","|---|---:|---:|---:|---:|"]
    for m in ("b0","b1","b2"):
        s=final[m];d=DAY3[m].copy()
        if m=="b0":
            d={"dice":s["patient_mean"]["macro_foreground_dice"],
               "et":s["patient_mean"]["enhancing_tissue_dice"],
               "mae":s["previous_gt_reference_change"]["patient_mean_mae_cm3"]}
        et=s["patient_mean"]["enhancing_tissue_dice"]
        mae=s["previous_gt_reference_change"]["patient_mean_mae_cm3"]
        lines.append(f"| {m.upper()} | {et-d['et']:+.3f} | {100*(et-d['et'])/d['et']:+.1f}% | {d['mae']-mae:+.2f} | {100*(d['mae']-mae)/d['mae']:+.1f}% |")
    lines += ["","The Day 3 comparison uses the same six eligible pairs and patient-mean Dice convention. Day 4 also changes sampling, loss, augmentation, duration and MRI-only support, so any difference cannot be attributed to one change. Three versus 25 epochs does not establish convergence.","",
              "### Per-class segmentation","",
              "Dice, HD95 and volume error are patient-balanced; precision and recall are pooled voxel counts over six pairs. HD95 is in physical millimetres. Relative volume error is undefined for zero true volume.","",
              "| Model | Label | Dice | HD95 mm | Abs volume error cm³ | Relative error | Precision | Recall | FP absent cases | Missed cases | Both absent |","|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for m in ("b0","b1","b2"):
        s=final[m]
        for k in range(1,5):
            c=s["patient_mean"]["classes"][str(k)];p=s["precision_recall"][str(k)];e=s["pair_mean"]["classes"][str(k)]
            lines.append(f"| {m.upper()} | {k} | {f(c['dice'])} | {f(c['hd95_mm'],1)} | {f(c['absolute_volume_error_cm3'],2)} | {f(c['relative_volume_error'],2)} | {f(p['precision'])} | {f(p['recall'])} | {e['false_positive_cases']} | {e['missed_cases']} | {e['both_absent_cases']} |")
    lines += ["","| Day 4 model | Tumor-free slices with predicted foreground | FP foreground voxels there | Predicted foreground outside raw MRI support | Cavity → FLAIR voxels |","|---|---:|---:|---:|---:|"]
    for m in ("b1","b2"):
        a=audits[m]
        lines.append(f"| {m.upper()} | {sum(x['tumor_free_slices_with_predicted_foreground'] for x in a)}/{sum(x['tumor_free_slices'] for x in a)} | {sum(x['tumor_free_predicted_foreground_voxels'] for x in a):,} | {sum(x['predicted_foreground_beyond_mri_brain_voxels'] for x in a):,} | {sum(x['confusion'][4][2] for x in a):,} |")
    lines.append("")
    for m in ("b1","b2"):
        counts=[sum(x["predicted_voxels"][k] for x in audits[m]) for k in range(5)]
        lines.append(f"{m.upper()} selected-checkpoint predicted voxel counts for labels 0–4: " + ", ".join(f"{v:,}" for v in counts) + ".")
    lines += ["","For an empty class in both masks, Dice and HD95 are undefined; one-sided empty Dice is zero and HD95 undefined. Undefined values are omitted only from the corresponding mean and counted above. Extremely large relative errors for near-zero true cavity volume should not be read as stable calibration. Per-class false-positive, false-negative and confusion counts are saved privately. No case was silently dropped.","",
              "## Independently predicted volume change","",
              "For B1, both previous and current visits were segmented independently with the current-only model (six pairs, four patients). For B2, the previous visit could be segmented only when its own earlier MRI existed in the eligible validation history (two pairs, two patients). No later visit was used to predict an earlier one. The two-pair shared subset is the only like-for-like B1/B2 independent comparison; it is too small for ranking. Predicted-mask persistence uses the predicted previous mask at the current visit where available. B0 uses a previous **ground-truth** mask and is not an independent-prediction method.","",
              "| Protocol | Model | Pairs | Patients | Pair MAE cm³ | Patient MAE cm³ | RMSE cm³ | Signed bias cm³ |","|---|---|---:|---:|---:|---:|---:|---:|"]
    for key,name in (("previous_gt_reference_change","Previous-GT reference"),("independent_change","Independent"),
                     ("independent_shared_subset","Independent shared subset"),("predicted_persistence_change","Predicted-mask persistence")):
        for m in ("b0","b1","b2"):
            if m=="b0" and key!="previous_gt_reference_change":continue
            c=final[m][key]
            if c["pairs"]:
                lines.append(f"| {name if m!='b0' else 'Oracle persistence'} | {m.upper()} | {c['pairs']} | {c['patients']} | {f(c['mae_cm3'],2)} | {f(c['patient_mean_mae_cm3'],2)} | {f(c['rmse_cm3'],2)} | {f(c['signed_bias_cm3'],2)} |")
    lines += ["","B1's low total independent-change MAE is driven by cancellation: its label-2 and label-3 independent MAEs are much larger than its total-burden MAE. It is therefore not evidence of well-calibrated compartment changes. B2's two-pair independent estimate is too small to interpret as a stable comparison. Per-compartment independent change errors are reported separately; total-burden change includes labels 1–3 only and keeps resection cavity distinct.","",
              "| Model | Label | Independent pairs | MAE cm³ | RMSE cm³ | Signed bias cm³ |","|---|---:|---:|---:|---:|---:|"]
    for m in ("b1","b2"):
        change=final[m]["independent_change"]
        for k in range(1,5):
            c=change["compartments"][str(k)]
            lines.append(f"| {m.upper()} | {k} | {change['pairs']} | {f(c['mae_cm3'],2)} | {f(c['rmse_cm3'],2)} | {f(c['signed_bias_cm3'],2)} |")
    lines += ["",
              "## Registration and small-lesion description","",
              f"Day 2 registration QC on these six pairs had median T1n NCC {f(failure['thresholds']['ncc_median'])}; median elapsed gap was {f(failure['thresholds']['gap_median_days'],0)} days. The median absolute true burden change was {f(failure['thresholds']['absolute_change_median_cm3'],2)} cm³ and median current cavity volume {f(failure['thresholds']['cavity_median_cm3'],2)} cm³. Affines agree on one atlas grid, but this does not prove anatomical alignment. Subgroups below are descriptive and overlap; no significance test or causal interpretation was used.","",
              "| Subgroup | Pairs | Patients | B1 FG Dice | B2 FG Dice | B1 GT-ref MAE cm³ | B2 GT-ref MAE cm³ |","|---|---:|---:|---:|---:|---:|---:|"]
    for name in ("small_et_below_1_cm3","et_at_least_1_cm3","ncc_below_median","ncc_at_or_above_median","gap_above_median","gap_at_or_below_median","absolute_change_above_median","cavity_above_median"):
        x=failure["subsets"][name]
        lines.append(f"| {name.replace('_',' ')} | {x['n_pairs']} | {x['n_patients']} | {f(x['b1_mean_dice'])} | {f(x['b2_mean_dice'])} | {f(x['b1_mean_gt_reference_change_error_cm3'],2)} | {f(x['b2_mean_gt_reference_change_error_cm3'],2)} |")
    lines += ["","## Resource use, figures and limitations","",]
    for m in ("b1","b2"):
        h=histories[m]
        lines.append(f"{m.upper()}: {len(h)} complete epochs, {sum(x['optimizer_steps'] for x in h):,} optimizer steps, {sum(x['training_examples'] for x in h):,} sampled examples, {sum(x['train_seconds'] for x in h)/60:.1f} min measured training steps and {sum(x['validation_seconds'] for x in h)/60:.1f} min full-volume validation; {runtimes[m]/60:.1f} min end-to-end model run. Peak sampled process RSS {max(x['peak_process_rss_mib'] for x in h):.1f} MiB; peak MPS driver allocation {max(x['mps_driver_mib'] for x in h):.1f} MiB. Best epoch {final[m]['best_epoch']}. Minimum sampled free disk {min(x['free_disk_gib'] for x in h):.2f} GiB.")
    lines += ["",f"Free disk at report generation: {shutil.disk_usage('.').free/2**30:.2f} GiB, above the 6 GiB reserve. Thermal state was not directly measurable. B0 inference timing measures the in-memory mask copy; B1/B2 timing measures model forward passes. These timings exclude NIfTI decompression, resizing and metric calculation. Private `figures/day4/` includes epoch curves, comparison, confusion matrices, volume plots, Bland–Altman-style change plots and MRI/segmentation overlays. Their underlying history, case and audit JSON is in `reports/day4_private/`.","",
              f"Runtime environment: Python {sys.version.split()[0]}, PyTorch {version('torch')}, NumPy {version('numpy')}, NiBabel {version('nibabel')}, SciPy {version('scipy')}, Matplotlib {version('matplotlib')}.","",
              "The 128-pixel round trip limits small-lesion fidelity. Day 3 had severe false positives; Day 4 loss and sampling changes may trade false positives for missed small lesions. Four validation patients and just two B2 independent-history pairs cannot support stable model ranking, significance tests, volume calibration, or clinical use. Day 2 QC signals mix anatomy, treatment effects and possible registration mismatch; no new registration was justified by these data. The held-out test remains untouched. No proposed time-aware model was built.","",
              "## Recommended next experiments","",
              "Before a proposed-model prototype, review class-specific false negatives, foreground probabilities and the 128-pixel transform loss on training data; run a predeclared small set of training-only ablations for sampling and bounded CE weights, while keeping validation use limited. Quantify the effect of native or higher in-plane resolution within the 8 GB memory budget and investigate mask-derived versus MRI-derived support only on training data. For publication-quality work, enlarge the cohort, freeze a validation protocol, obtain a truly independent external or held-out evaluation after design lock, repeat patient-grouped seeds, assess segmentation uncertainty and volume-change calibration, and validate registration and cavity handling. Do not infer temporal superiority from this six-pair pilot.",""]
    OUT.write_text("\n".join(lines))
    print(json.dumps({"report":str(OUT),"epochs":{m:len(histories[m]) for m in histories},"free_gib":shutil.disk_usage('.').free/2**30}))


if __name__=="__main__":main()
