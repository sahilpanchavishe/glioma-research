"""Aggregate Day 3 measurements and create private validation failure figures."""
from __future__ import annotations

import json
import hashlib
import math
import shutil
import statistics
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import scipy
import torch
from torch.utils.data import DataLoader

from day3_data import ROOT, SHAPE, PairSliceDataset, VolumeCache, assert_storage, load_frozen_partitions, read_native_mask, reconstruct_native
from day3_evaluation import LABELS, summarize_cases
from preprocessing import TinyUNet, visit_path

PRIVATE = Path("reports/day3_private")
FIGURES = Path("figures/day3")
CHECKPOINTS = Path("checkpoints/day3")


def best_entry(mode):
    history = json.loads((PRIVATE/f"{mode}_history.json").read_text())
    if [entry["epoch"] for entry in history] != [1, 2, 3]:
        raise RuntimeError(f"{mode} has not completed three epochs")
    return max(history, key=lambda x: x["val_patient_macro_dice"]), history


def load_best_model(mode):
    model = TinyUNet(input_channels=12 if mode == "b1" else 24).to("mps")
    state = torch.load(CHECKPOINTS/f"{mode}_best.pt", map_location="mps", weights_only=False)
    model.load_state_dict(state["model"])
    model.eval()
    return model


def predict_volume(model, mode, pair, cache):
    dataset = PairSliceDataset([pair], [(0, z) for z in range(SHAPE[2])], mode)
    dataset.cache = cache
    loader = DataLoader(dataset, batch_size=2, num_workers=0, shuffle=False)
    output = np.zeros(SHAPE, dtype=np.uint8)
    with torch.inference_mode():
        for images, _, _, zs in loader:
            logits = model(images.to("mps"))
            prediction = logits.argmax(1).to("cpu").numpy().astype(np.uint8)
            for i, z in enumerate(zs.tolist()):
                output[:, :, z] = reconstruct_native(prediction[i], SHAPE[:2])
    return output


def plot_curves(histories):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), constrained_layout=True)
    for mode, history in histories.items():
        epochs = [h["epoch"] for h in history]
        axes[0].plot(epochs, [h["train_loss"] for h in history], marker="o", label=f"{mode.upper()} train")
        axes[0].plot(epochs, [h["val_loss"] for h in history], marker="s", linestyle="--", label=f"{mode.upper()} validation")
        axes[1].plot(epochs, [h["val_patient_macro_dice"] for h in history], marker="o", label=mode.upper())
    axes[0].set(xlabel="Epoch", ylabel="Dice + CE loss", title="Training and full-volume validation")
    axes[1].set(xlabel="Epoch", ylabel="Patient-mean foreground Dice", title="Validation Dice")
    for ax in axes:
        ax.set_xticks([1, 2, 3]); ax.legend(fontsize=8); ax.grid(alpha=0.2)
    fig.savefig(FIGURES/"loss_and_dice_curves.png", dpi=150)
    plt.close(fig)


def plot_class_comparison(summaries):
    fig, ax = plt.subplots(figsize=(8, 4), constrained_layout=True)
    x = np.arange(4)
    for i, mode in enumerate(("b0", "b1", "b2")):
        y = [summaries[mode]["patient_mean"]["classes"][str(label)]["dice"] or 0 for label in LABELS]
        ax.bar(x+(i-1)*0.25, y, width=0.24, label=mode.upper())
    ax.set_xticks(x, ["1 NETC", "2 SNFH", "3 ET", "4 cavity"])
    ax.set(ylabel="Patient-mean Dice", ylim=(0, 1), title="Pilot validation compartments")
    ax.legend(); ax.grid(axis="y", alpha=0.2)
    fig.savefig(FIGURES/"per_class_comparison.png", dpi=150)
    plt.close(fig)


def plot_volumes(cases_by_mode):
    fig, axes = plt.subplots(2, 2, figsize=(8, 7), constrained_layout=True)
    colors = {"b0": "#777777", "b1": "#1f77b4", "b2": "#d95f02"}
    for label, ax in zip(LABELS, axes.flat):
        maxima = []
        for mode, cases in cases_by_mode.items():
            true = [c["classes"][str(label)]["true_volume_cm3"] for c in cases]
            pred = [c["classes"][str(label)]["predicted_volume_cm3"] for c in cases]
            maxima.extend(true+pred)
            ax.scatter(true, pred, label=mode.upper(), color=colors[mode], alpha=0.7, s=22)
        upper = max(maxima)*1.05 if maxima else 1
        ax.plot([0, upper], [0, upper], "k--", linewidth=0.7)
        ax.set(xlim=(0, upper), ylim=(0, upper), xlabel="Ground truth cm³", ylabel="Predicted cm³", title=f"Label {label}")
    axes.flat[0].legend(fontsize=8)
    fig.savefig(FIGURES/"ground_truth_vs_predicted_volumes.png", dpi=150)
    plt.close(fig)


COLORS = {1: (1, 0.1, 0.1, 0.38), 2: (0.1, 0.85, 0.1, 0.35),
          3: (1, 0.8, 0.05, 0.55), 4: (0, 0.8, 1, 0.45)}


def overlay(ax, scan, mask, title):
    plane = np.rot90(scan)
    positive = plane[np.isfinite(plane) & (plane > 0)]
    lo, hi = np.percentile(positive, [1, 99]) if positive.size else (0, 1)
    ax.imshow(plane, cmap="gray", vmin=lo, vmax=hi)
    if mask is not None:
        labels = np.rot90(mask)
        rgba = np.zeros((*labels.shape, 4), dtype=np.float32)
        for label, color in COLORS.items():
            rgba[labels == label] = color
        ax.imshow(rgba, interpolation="nearest")
    ax.set_title(title, fontsize=9); ax.axis("off")


def plot_case(pair, predictions, role, z):
    patient, prev, curr = pair["patient"], pair["previous_timepoint"], pair["current_timepoint"]
    prev_mask, _, _ = read_native_mask(patient, prev)
    gt, _, _ = read_native_mask(patient, curr)
    scans = []
    for t in (prev, curr):
        image = nib.load(str(visit_path(ROOT, patient, t, "brain_t2f")))
        scans.append(np.asarray(image.dataobj[:, :, z], dtype=np.float32))
    fig, axes = plt.subplots(2, 3, figsize=(10, 7), constrained_layout=True)
    panels = [(scans[0], prev_mask, "Previous MRI + previous GT"),
              (scans[1], None, "Current MRI"), (scans[1], gt, "Current GT"),
              (scans[1], prev_mask, "B0 persistence"),
              (scans[1], predictions["b1"], "B1 current-only"),
              (scans[1], predictions["b2"], "B2 temporal MRI")]
    for ax, (scan, mask, title) in zip(axes.flat, panels):
        overlay(ax, scan, mask[:, :, z] if mask is not None else None, title)
    fig.suptitle(f"{role}: {patient} TP{prev}→TP{curr}, slice {z}")
    fig.savefig(FIGURES/f"overlay_{role}.png", dpi=150)
    plt.close(fig)


def fmt(x, digits=3):
    return "—" if x is None else f"{x:.{digits}f}"


def make_report(splits, selected, loaders, sanity, histories, entries, cases_by_mode, summaries, failure):
    train_pairs, val_pairs = selected["train"], selected["validation"]
    preflight = json.loads((PRIVATE/"preflight.json").read_text())
    sampled = json.loads((PRIVATE/"training_slices.json").read_text())
    sample_groups = {}
    for index, z in sampled:
        sample_groups.setdefault(index, []).append(z)
    foreground_samples = background_samples = 0
    for index, zs in sample_groups.items():
        pair = train_pairs[index]
        mask, _, _ = read_native_mask(pair["patient"], pair["current_timepoint"])
        foreground_samples += sum(bool(np.any(mask[:, :, z])) for z in zs)
        background_samples += sum(not np.any(mask[:, :, z]) for z in zs)
    if len(sample_groups) != len(train_pairs) or foreground_samples + background_samples != len(sampled):
        raise RuntimeError("training sampling audit failed")
    params = {mode: entries[mode]["cases"][0]["model_parameters"] for mode in ("b1", "b2")}
    train_seconds = sum(h["train_seconds"] for history in histories.values() for h in history)
    validation_seconds = sum(h["validation_seconds"] for history in histories.values() for h in history)
    runtimes = json.loads((PRIVATE/"training_runtime.json").read_text())
    peak_mps = max(h["peak_mps_driver_mib"] for history in histories.values() for h in history)
    peak_rss = max(h["process_peak_rss_mib"] for history in histories.values() for h in history)
    disk_free = shutil.disk_usage(".").free/2**30
    loader_lines = "\n".join(f"| {r['mode'].upper()} | {r['num_workers']} | {fmt(r.get('cold_samples_per_s'),1)} | {fmt(r.get('warm_samples_per_s'),1)} | {fmt(r.get('warm_combined_rss_mib'),0)} |" for r in loaders)
    summary_lines = []
    for mode in ("b0", "b1", "b2"):
        s = summaries[mode]
        summary_lines.append(f"| {mode.upper()} | {fmt(s['pair_mean']['macro_foreground_dice'])} | {fmt(s['patient_mean']['macro_foreground_dice'])} | {fmt(s['patient_mean']['enhancing_tissue_dice'])} | {fmt(s['patient_mean']['volume_change_mae_previous_gt_reference_cm3'],2)} | {fmt(s['pair_mean']['inference_seconds_per_pair'],3)} |")
    class_lines = []
    for mode in ("b0", "b1", "b2"):
        for label in LABELS:
            c = summaries[mode]["pair_mean"]["classes"][str(label)]
            class_lines.append(f"| {mode.upper()} | {label} | {fmt(c['dice'])} | {fmt(c['hd95_mm'],1)} | {fmt(c['absolute_volume_error_cm3'],2)} | {fmt(c['relative_volume_error'],2)} | {c['false_positive_cases']} | {c['missed_cases']} | {c['hd95_undefined_cases']} |")
    epochs = "\n".join(f"| {mode.upper()} | {h['epoch']} | {h['train_loss']:.3f} | {h['val_loss']:.3f} | {h['val_patient_macro_dice']:.3f} | {h['train_seconds']:.1f} | {h['validation_seconds']:.1f} | {h['train_samples_per_s']:.1f} | {h['peak_mps_driver_mib']:.1f} | {h['process_peak_rss_mib']:.1f} | {h['disk_free_gib']:.2f} |" for mode, history in histories.items() for h in history)
    sanity_lines = "\n".join(f"| {x['mode'].upper()} | {x['steps']} | {x['initial_loss']:.3f} → {x['final_loss']:.3f} | {x['initial_foreground_dice']:.3f} → {x['final_foreground_dice']:.3f} | {x['gradients_finite']} |" for x in sanity["results"])
    report = f"""# Day 3 baseline pilot

## Scope and frozen partitions

Day 2 manifests were verified before training: 25 patients, 72 visits, 47 adjacent observed pairs, 45 positive elapsed-time pairs, and no patient overlap in the seed-20261221 split. The frozen split has 17/4/4 train/validation/test patients. Only {len(train_pairs)} eligible training pairs from {len({p['patient'] for p in train_pairs})} training patients and {len(val_pairs)} eligible validation pairs were used; the other training patients have no eligible pair. A train/validation-only preflight inspected {preflight['inspected_train_validation_visits']} distinct visits and confirmed all four modalities, integer labels 0–4, 240 × 240 × 155 LPS images at 1 mm spacing, and matching within- and between-visit affines. Held-out test images and masks were never loaded, scored, plotted, or used for selection. Two untimed pairs remain excluded. The primary B0/B1/B2 comparison uses the same six validation current targets, full volumes, and physical grid.

## Methods

Labels are 0 background, 1 nonenhancing tumor core, 2 surrounding nonenhancing FLAIR hyperintensity (which can include edema), 3 enhancing tissue, and 4 resection cavity, as verified in the [Day 2 report](day2_preprocessing.md). Modality order is T1c, T1 native, T2 FLAIR, T2 weighted; each modality contributes previous, center, next axial slices. B1 uses **current MRI only** (12 channels; {params['b1']:,} parameters). B2 uses previous then current MRI (24 channels; {params['b2']:,} parameters). Neither receives previous masks, future MRI, or elapsed days. Both use the same width-8 2.5D U-Net, 128 × 128 input, batch 2, AdamW at 0.001, and 0.5 Dice + 0.5 class-weighted cross-entropy; background CE weight is 0.02, foreground weights are 1. B0 copies the previous **ground-truth mask** onto the current atlas grid and predicts zero volume change. B0 therefore has privileged prior-label access and is reported separately from MRI-only models.

For each training pair, eight fixed slices were selected from the current **training** mask, including present class peaks and tumor-free brain slices. The resulting {len(sampled)} examples contain {foreground_samples} foreground and {background_samples} tumor-free slices; every training pair has both. Examples were grouped by pair and seen once per epoch; the same schedule, seed, spatial flips and 90° rotations, and targets were used for B1 and B2. Spatial augmentation acts identically on all channels and the current target. Per-visit nonzero-brain Z-score uses only that visit's image intensities, never validation-derived cohort statistics. Input images are bilinearly resized from 240 × 240 to 128 × 128; training targets use nearest-neighbour resizing. Validation traverses all 155 axial slices per current visit, including tumor-free slices, reconstructs each prediction with nearest-neighbour resizing to 240 × 240, reverses LPS-to-RAS display flips, and compares against the untouched original-grid mask. This inverse transform is approximate because downsampling cannot restore small structures. Source scans share one atlas grid; Day 2 measured residual longitudinal QC variation, and no new registration transform was applied.

## Data-loading benchmark

A 16-slice train-only probe compared 0, 1, and 2 workers with a bounded 2-visit RAM cache (384 MiB cap), no persistent volume cache, and explicit worker shutdown. Samples are grouped by pair. Cold rates include process startup and decompression; warm rates include any cache eviction from the two-pair probe. RSS combines parent and workers. `num_workers=0` had the best cold speed and lowest memory for both modes; one worker was only marginally faster on the B2 warm probe. Zero workers were used in training.

| Mode | Workers | Cold samples/s | Warm samples/s | Warm combined RSS MiB |
|---|---:|---:|---:|---:|
{loader_lines}

## Overfitting gate

The fixed two-slice **training-only** subset contains enhancing tissue and a tumor-free example. An initial B2 check failed a stricter Dice criterion despite falling loss; the resized positive slice contains only ~1.5% foreground. Reducing the shared cross-entropy background weight from 0.2 to 0.02 resolved the all-background bias. Both models then passed the gate (loss below 75% of initial, foreground Dice at least 0.60, finite gradients). Models and optimizers were reinitialized for the pilot.

| Model | Steps | Loss start → end | Foreground Dice start → end | Finite gradients |
|---|---:|---:|---:|---|
{sanity_lines}

## Three complete pilot epochs

Validation after **every** epoch reconstructed the entire original-grid current volume for each of six pairs. Best checkpoints were chosen by patient-mean macro foreground Dice; this small validation-set selection is optimistic. Only `best` and `latest` checkpoints per model are retained, with atomic writes and epoch/mid-epoch resume state. An initial completed-run resume check exposed a CPU RNG-state tensor moved onto MPS; this was fixed, regression-tested, and resume then completed without repeating epochs or changing measured runtime. Checkpoints, case metrics, and predictions are Git-ignored.

| Model | Epoch | Train loss | Val loss | Patient macro Dice | Train s | Val s | Train samples/s | MPS driver MiB | Process RSS MiB | Free GiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
{epochs}

Measured training-step time summed over both models was {train_seconds:.1f} s. Full-volume validation took {validation_seconds:.1f} s; the model runs, including checkpointing and evaluation, totaled {sum(runtimes.values()):.1f} s. Peak sampled MPS driver allocation was {peak_mps:.1f} MiB and peak process RSS {peak_rss:.1f} MiB. The remaining disk space is {disk_free:.2f} GiB, above the 6 GiB reserve. No thermal sensor was available through this script, so thermal throttling was not quantified.

## B0 versus B1 versus B2 on the same validation pairs

Dice and volume metrics below are from the selected best checkpoint for each learned model. Macro Dice averages labels 1–4 per pair, then reports pair-weighted and patient-balanced means separately. Enhancing tissue is label 3. Volume-change MAE is in cm³ and uses **current predicted volume minus previous ground-truth volume** for B1/B2; this previous ground-truth reference is used in evaluation only. Independently predicted previous-visit volumes were not produced, so an independent-prediction change metric is unavailable. B0's predicted change is exactly zero by construction. B0 mask access makes its segmentation Dice and change MAE a privileged-reference comparator, not an MRI-only baseline. Inference times include forward computation for B1/B2 and an in-memory copy for B0; they exclude NIfTI loading and metric calculation.

| Model | Pair macro Dice | Patient macro Dice | Patient ET Dice | Patient change MAE cm³ | Mean inference s/pair |
|---|---:|---:|---:|---:|---:|
{chr(10).join(summary_lines)}

Per-class pair-mean metrics use millimeter-spaced 3D HD95 and voxel-determinant cm³ volumes. Relative error is undefined when the true compartment volume is zero. Dice is undefined when both masks are absent, zero for a false-positive or wholly missed class; HD95 is undefined if either mask is empty. Undefined metrics are counted, not silently assigned zero or excluded without disclosure. False positives on absent classes are counted separately.

| Model | Label | Dice | HD95 mm | Abs. volume error cm³ | Relative error | FP absent cases | Missed cases | Undefined HD95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(class_lines)}

Patient-balanced aggregates and all pair-level metric records are in the Git-ignored `reports/day3_private/` directory. No significance test was performed on six validation pairs from four patients.

## Failure analysis and figures

Private `figures/day3/` contains loss/Dice curves, per-class comparison, true-versus-predicted compartment volumes, and six-panel MRI/mask overlays for representative and difficult cases. Best and worst roles use B1 macro Dice; separate slices show enhancing-tissue misses and spatial false positives. No learned-model false-positive **absent-class** cases occurred, but spatial ET false-positive voxels were B1 {failure['b1_et_fp']:,} and B2 {failure['b2_et_fp']:,}; ET false-negative voxels were B1 {failure['b1_et_fn']:,} and B2 {failure['b2_et_fn']:,}. Ground-truth ET volume was below 1 cm³ in {failure['small_et_pairs']} of {len(val_pairs)} validation pairs. Aggregate cavity-to-label-2 confusion voxels were B1 {failure['b1_cavity_as_2']:,} and B2 {failure['b2_cavity_as_2']:,}; B2 missed the cavity class in all six pairs. The learned models' previous-GT-reference volume-change MAE exceeds B0's, and large label-2 or label-3 volume errors show poor calibration. Relative errors can be extreme when true volume is near zero. Class imbalance and 128-pixel resizing can erase small structures. Day 2's within-patient registration QC ranged down to T1 correlation 0.232 across all observed pairs, so paired MRI disagreement may reflect anatomy, treatment change, intensity differences, and residual misregistration. These exploratory findings do not identify a causal failure source.

## Limits and next experiments

Three epochs are a pipeline pilot, not evidence of convergence or temporal superiority. The validation set is too small for stable model ranking or calibrated volume-change claims. The prior ground-truth reference in change MAE is privileged; future work needs independently predicted previous and current volumes, uncertainty calibration, patient-level cross-validation or a larger locked external test, stronger registration QC, and sensitivity analysis for small lesions and label-2 ambiguity. Keep the frozen held-out test untouched until the protocol is finalized. The pipeline is technically ready to prototype a reliability-aware temporal model, but publication-quality evidence is not yet available. No Δt-ConvGRU was implemented.
"""
    Path("reports/day3_baselines.md").write_text(report)


def main():
    assert_storage()
    if not torch.backends.mps.is_available():
        raise RuntimeError("MPS unavailable")
    splits, selected = load_frozen_partitions()
    val_pairs = selected["validation"]
    config = {"seed": 20261221, "frozen_split_sha256": hashlib.sha256(Path("reports/day2_private/splits.json").read_bytes()).hexdigest(),
              "pair_manifest_sha256": hashlib.sha256(Path("reports/day2_private/pairs.json").read_bytes()).hexdigest(),
              "training_slices_sha256": hashlib.sha256((PRIVATE/"training_slices.json").read_bytes()).hexdigest(),
              "torch": torch.__version__, "numpy": np.__version__, "nibabel": nib.__version__, "scipy": scipy.__version__,
              "device": "mps", "architecture": {"base_width": 8, "classes": 5, "b1_channels": 12, "b2_channels": 24},
              "optimizer": {"name": "AdamW", "learning_rate": 0.001},
              "loss": {"dice_weight": 0.5, "cross_entropy_weight": 0.5, "class_weights": [0.02, 1, 1, 1, 1]},
              "training": {"epochs": 3, "batch_size": 2, "slices_per_pair": 8, "num_workers": 0, "cache_visits": 2, "cache_limit_mib": 384}}
    (PRIVATE/"run_config.json").write_text(json.dumps(config, indent=2) + "\n")
    loaders = json.loads((PRIVATE/"loader_benchmark.json").read_text())
    sanity = json.loads((PRIVATE/"sanity.json").read_text())
    histories, entries = {}, {}
    for mode in ("b1", "b2"):
        entries[mode], histories[mode] = best_entry(mode)
    cases_by_mode = {"b0": json.loads((PRIVATE/"b0_cases.json").read_text()),
                     "b1": entries["b1"]["cases"], "b2": entries["b2"]["cases"]}
    summaries = {mode: summarize_cases(cases) for mode, cases in cases_by_mode.items()}
    FIGURES.mkdir(parents=True, exist_ok=True)
    plot_curves(histories)
    plot_class_comparison(summaries)
    plot_volumes(cases_by_mode)
    model_b1, model_b2 = load_best_model("b1"), load_best_model("b2")
    cache_b1, cache_b2 = VolumeCache(ROOT), VolumeCache(ROOT)
    cases = entries["b1"]["cases"]
    ranked = sorted(range(len(cases)), key=lambda i: cases[i]["macro_foreground_dice"] or -1)
    roles = {"worst": ranked[0], "representative": ranked[len(ranked)//2], "best": ranked[-1]}
    roles["lowest_et"] = min(range(len(cases)), key=lambda i: cases[i]["classes"]["3"]["dice"] or -1)
    false_positive = next((i for i, c in enumerate(cases) if any(c["classes"][str(l)]["status"] == "false_positive" for l in LABELS)), None)
    if false_positive is not None:
        roles["absent_class_fp"] = false_positive
    predictions = {}
    failure = {"small_et_pairs": sum(c["classes"]["3"]["true_volume_cm3"] < 1 for c in cases),
               "b1_cavity_as_2": 0, "b2_cavity_as_2": 0,
               "b1_et_fp": 0, "b2_et_fp": 0, "b1_et_fn": 0, "b2_et_fn": 0}
    for i, pair in enumerate(val_pairs):
        key = (pair["patient"], pair["current_timepoint"])
        b1 = predict_volume(model_b1, "b1", pair, cache_b1)
        b2 = predict_volume(model_b2, "b2", pair, cache_b2)
        gt, _, _ = read_native_mask(pair["patient"], pair["current_timepoint"])
        failure["b1_cavity_as_2"] += int(np.count_nonzero((gt == 4) & (b1 == 2)))
        failure["b2_cavity_as_2"] += int(np.count_nonzero((gt == 4) & (b2 == 2)))
        for name, pred in (("b1", b1), ("b2", b2)):
            failure[f"{name}_et_fp"] += int(np.count_nonzero((gt != 3) & (pred == 3)))
            failure[f"{name}_et_fn"] += int(np.count_nonzero((gt == 3) & (pred != 3)))
        predictions[key] = {"b1": b1, "b2": b2}
        print(json.dumps({"event": "figure_prediction", "pair": i+1, "of": len(val_pairs)}), flush=True)
    extra_roles = {}
    for role, missed in (("missed_et", True), ("false_positive", False)):
        best_count = 0
        best_position = None
        for i, pair in enumerate(val_pairs):
            key = (pair["patient"], pair["current_timepoint"])
            gt, _, _ = read_native_mask(pair["patient"], pair["current_timepoint"])
            p1, p2 = predictions[key]["b1"], predictions[key]["b2"]
            mask = ((gt == 3) & ((p1 != 3) | (p2 != 3))) if missed else ((gt != 3) & ((p1 == 3) | (p2 == 3)))
            counts = np.count_nonzero(mask, axis=(0, 1))
            if int(counts.max()) > best_count:
                best_count = int(counts.max())
                best_position = (i, int(np.argmax(counts)))
        if best_position is not None:
            extra_roles[role] = best_position
    for role, i in roles.items():
        pair = val_pairs[i]
        key = (pair["patient"], pair["current_timepoint"])
        gt, _, _ = read_native_mask(pair["patient"], pair["current_timepoint"])
        if role == "lowest_et" and np.any(gt == 3):
            z = int(np.argmax(np.count_nonzero(gt == 3, axis=(0, 1))))
        elif role == "absent_class_fp":
            label = next(l for l in LABELS if cases[i]["classes"][str(l)]["status"] == "false_positive")
            z = int(np.argmax(np.count_nonzero(predictions[key]["b1"] == label, axis=(0, 1))))
        else:
            z = int(np.argmax(np.count_nonzero(gt > 0, axis=(0, 1))))
        plot_case(pair, predictions[key], role, z)
    for role, (i, z) in extra_roles.items():
        pair = val_pairs[i]
        key = (pair["patient"], pair["current_timepoint"])
        plot_case(pair, predictions[key], role, z)
    (PRIVATE/"failure_analysis.json").write_text(json.dumps(failure, indent=2) + "\n")
    make_report(splits, selected, loaders, sanity, histories, entries, cases_by_mode, summaries, failure)
    print(json.dumps({"event": "report_complete", "best_epochs": {m: entries[m]["epoch"] for m in ("b1", "b2")},
                      "patient_macro_dice": {m: summaries[m]["patient_mean"]["macro_foreground_dice"] for m in ("b0", "b1", "b2")},
                      "free_gib": shutil.disk_usage(".").free/2**30}), flush=True)


if __name__ == "__main__":
    main()
