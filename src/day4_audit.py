"""Train/validation-only Day 4 failure audit; no test images or volume cache."""
from __future__ import annotations

import json
import math
import statistics
import time
from collections import defaultdict
from pathlib import Path

import nibabel as nib
import numpy as np

from day3_data import ROOT, SHAPE, VolumeCache, assert_storage, load_frozen_partitions, native_to_ras, read_native_mask, reconstruct_native
from day3_evaluation import compartment_volumes, dice_binary
from day3_report import load_best_model, predict_volume
from preprocessing import MODALITIES, resize_plane, visit_path

PRIVATE = Path("reports/day4_private")


def roundtrip_mask(mask: np.ndarray):
    result = np.empty_like(mask)
    for z in range(mask.shape[2]):
        small = resize_plane(native_to_ras(mask[:, :, z]), (128, 128), mask=True)
        result[:, :, z] = reconstruct_native(small, mask.shape[:2])
    return result


def class_counts(mask: np.ndarray):
    counts = np.bincount(mask.ravel(), minlength=5)
    return [int(x) for x in counts[:5]]


def dice_classes(pred, gt):
    return {str(label): dice_binary(pred == label, gt == label)[0] for label in range(1, 5)}


def mean_defined(values):
    values = [x for x in values if x is not None and math.isfinite(x)]
    return float(statistics.mean(values)) if values else None


def available_brain(patient, timepoint, cache: VolumeCache):
    """MRI-only nonzero union; independent of tumor segmentation labels."""
    item = cache.get(patient, timepoint, need_mask=False)
    brain = np.zeros(SHAPE, dtype=bool)
    for volume in item["volumes"]:
        brain |= np.isfinite(volume) & (volume != 0)
    return brain


def prediction_audit(pred, gt, brain, affine):
    confusion = np.bincount((gt.astype(np.int32)*5 + pred.astype(np.int32)).ravel(), minlength=25).reshape(5, 5)
    pred_counts, gt_counts = class_counts(pred), class_counts(gt)
    free = np.count_nonzero(gt > 0, axis=(0, 1)) == 0
    false_free = np.count_nonzero(pred[:, :, free] > 0, axis=(0, 1)) if np.any(free) else np.array([], dtype=int)
    classes = {}
    for label in range(1, 5):
        tp = int(confusion[label, label]); fp = int(confusion[:, label].sum()-tp); fn = int(confusion[label, :].sum()-tp)
        classes[str(label)] = {"tp_voxels": tp, "fp_voxels": fp, "fn_voxels": fn,
                               "precision": tp/(tp+fp) if tp+fp else None,
                               "recall": tp/(tp+fn) if tp+fn else None,
                               "dice": 2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None}
    volume_pred, volume_gt = compartment_volumes(pred, affine), compartment_volumes(gt, affine)
    return {"confusion": confusion.tolist(), "predicted_voxels": pred_counts, "true_voxels": gt_counts,
            "predicted_volumes_cm3": {str(k): v for k, v in volume_pred.items()},
            "true_volumes_cm3": {str(k): v for k, v in volume_gt.items()},
            "classes": classes,
            "tumor_free_slices": int(free.sum()),
            "tumor_free_slices_with_predicted_foreground": int(np.count_nonzero(false_free)),
            "tumor_free_predicted_foreground_voxels": int(false_free.sum()),
            "predicted_foreground_beyond_mri_brain_voxels": int(np.count_nonzero((pred > 0) & ~brain)),
            "true_foreground_beyond_mri_brain_voxels": int(np.count_nonzero((gt > 0) & ~brain)),
            "brain_voxels": int(brain.sum()),
            "macro_dice": mean_defined([classes[str(k)]["dice"] for k in range(1, 5)])}


def training_balance(pairs, samples):
    full = np.zeros(5, dtype=np.int64)
    sampled = np.zeros(5, dtype=np.int64)
    tumor_free_brain_slices = 0
    tumor_slices = 0
    foreground_samples = 0
    background_samples = 0
    by_pair = defaultdict(list)
    for index, z in samples:
        by_pair[index].append(z)
    for index, pair in enumerate(pairs):
        mask, _, _ = read_native_mask(pair["patient"], pair["current_timepoint"])
        full += np.bincount(mask.ravel(), minlength=5)[:5]
        t1 = nib.load(str(visit_path(ROOT, pair["patient"], pair["current_timepoint"], "brain_t1n")))
        brain = np.asarray(t1.dataobj)
        nonzero_brain = np.count_nonzero(np.isfinite(brain) & (brain != 0), axis=(0, 1)) > 1000
        tumor_on_slice = np.count_nonzero(mask > 0, axis=(0, 1)) > 0
        tumor_free_brain_slices += int(np.count_nonzero(nonzero_brain & ~tumor_on_slice))
        tumor_slices += int(np.count_nonzero(nonzero_brain & tumor_on_slice))
        for z in by_pair[index]:
            small = resize_plane(native_to_ras(mask[:, :, z]), (128, 128), mask=True)
            sampled += np.bincount(small.ravel(), minlength=5)[:5]
            foreground_samples += bool(np.any(small))
            background_samples += not np.any(small)
    return {"full_native_voxels": full.tolist(), "sampled_128_voxels": sampled.tolist(),
            "full_tumor_slices": tumor_slices, "full_tumor_free_brain_slices": tumor_free_brain_slices,
            "sampled_foreground_slices": foreground_samples, "sampled_tumor_free_slices": background_samples,
            "pairs": len(pairs), "sample_count": len(samples)}


def main():
    assert_storage()
    _, selected = load_frozen_partitions()
    train_pairs, val_pairs = selected["train"], selected["validation"]
    samples = [tuple(x) for x in json.loads(Path("reports/day3_private/training_slices.json").read_text())]
    balance = training_balance(train_pairs, samples)
    roundtrips = []
    for pair in val_pairs:
        gt, _, affine = read_native_mask(pair["patient"], pair["current_timepoint"])
        restored = roundtrip_mask(gt)
        true_vol, reconstructed_vol = compartment_volumes(gt, affine), compartment_volumes(restored, affine)
        roundtrips.append({"patient": pair["patient"], "timepoint": pair["current_timepoint"],
                           "changed_voxels": int(np.count_nonzero(gt != restored)),
                           "dice": dice_classes(restored, gt),
                           "volume_error_cm3": {str(k): reconstructed_vol[k]-true_vol[k] for k in range(1, 5)},
                           "lost_classes": [k for k in range(1, 5) if true_vol[k] > 0 and reconstructed_vol[k] == 0]})
    models = {name: load_best_model(name) for name in ("b1", "b2")}
    caches = {name: VolumeCache(ROOT) for name in models}
    cases = []
    qc_rows = json.loads(Path("reports/day2_private/registration_qc.json").read_text())
    qc = {(x["patient"], x["previous_timepoint"], x["current_timepoint"]): x for x in qc_rows}
    for pair in val_pairs:
        patient, prev, curr = pair["patient"], pair["previous_timepoint"], pair["current_timepoint"]
        gt, _, affine = read_native_mask(patient, curr)
        brain = available_brain(patient, curr, caches["b1"])
        result = {"patient": patient, "previous_timepoint": prev, "current_timepoint": curr,
                  "elapsed_days": pair["elapsed_days"],
                  "registration": qc[(patient, prev, curr)],
                  "ground_truth_volume_change_cm3": pair["total_labels_1_3_change_ml"]}
        for mode, model in models.items():
            pred = predict_volume(model, mode, pair, caches[mode])
            result[mode] = prediction_audit(pred, gt, brain, affine)
        cases.append(result)
        print(json.dumps({"event": "validation_audit", "pairs_done": len(cases), "of": len(val_pairs)}), flush=True)
    # Six distinct training patients, selected by fixed order, to measure a
    # full-volume train-versus-validation gap without using validation labels for selection.
    seen_patients = set()
    train_probe = []
    for pair in train_pairs:
        if pair["patient"] not in seen_patients:
            train_probe.append(pair)
            seen_patients.add(pair["patient"])
        if len(train_probe) == 6:
            break
    train_probe_results = []
    for pair in train_probe:
        gt, _, _ = read_native_mask(pair["patient"], pair["current_timepoint"])
        row = {"patient": pair["patient"], "previous_timepoint": pair["previous_timepoint"],
               "current_timepoint": pair["current_timepoint"]}
        for mode, model in models.items():
            pred = predict_volume(model, mode, pair, caches[mode])
            row[mode] = {"macro_dice": mean_defined(list(dice_classes(pred, gt).values()))}
        train_probe_results.append(row)
        print(json.dumps({"event": "training_probe", "pairs_done": len(train_probe_results), "of": len(train_probe)}), flush=True)
    output = {"training_balance": balance, "roundtrip": roundtrips,
              "validation_cases": cases, "training_probe_cases": train_probe_results,
              "held_out_test_images_accessed": False}
    PRIVATE.mkdir(parents=True, exist_ok=True)
    (PRIVATE/"audit.json").write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps({"event": "audit_complete", "train_pairs": len(train_pairs), "validation_pairs": len(val_pairs),
                      "roundtrip_changed_voxels": sum(x["changed_voxels"] for x in roundtrips),
                      "sampled_foreground_slices": balance["sampled_foreground_slices"],
                      "sampled_tumor_free_slices": balance["sampled_tumor_free_slices"]}), flush=True)


if __name__ == "__main__":
    main()
