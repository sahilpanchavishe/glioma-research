"""Shared full-grid segmentation and volume-change evaluation for B0/B1/B2 and later models."""
from __future__ import annotations

import math
import statistics
from collections import defaultdict

import numpy as np
from scipy import ndimage

LABELS = (1, 2, 3, 4)


def voxel_cm3(affine: np.ndarray) -> float:
    value = float(abs(np.linalg.det(np.asarray(affine)[:3, :3])) / 1000)
    if not math.isfinite(value) or value <= 0:
        raise ValueError("invalid physical voxel volume")
    return value


def compartment_volumes(mask: np.ndarray, affine: np.ndarray) -> dict[int, float]:
    scale = voxel_cm3(affine)
    return {label: float(np.count_nonzero(mask == label) * scale) for label in LABELS}


def dice_binary(pred: np.ndarray, gt: np.ndarray):
    """None for both absent; zero for one absent, with explicit status."""
    p, g = int(np.count_nonzero(pred)), int(np.count_nonzero(gt))
    if p == g == 0:
        return None, "both_absent"
    if g == 0:
        return 0.0, "false_positive"
    if p == 0:
        return 0.0, "missed"
    return float(2*np.count_nonzero(pred & gt)/(p+g)), "present"


def hd95_mm(pred: np.ndarray, gt: np.ndarray, spacing: tuple[float, float, float]):
    """Symmetric surface HD95; undefined if either surface is empty."""
    if not np.any(pred) or not np.any(gt):
        return None
    union = pred | gt
    axes = []
    for axis in range(3):
        reduce_axes = tuple(i for i in range(3) if i != axis)
        indices = np.flatnonzero(np.any(union, axis=reduce_axes))
        axes.append(slice(max(0, int(indices[0])-1), min(union.shape[axis], int(indices[-1])+2)))
    box = tuple(axes)
    p = np.asarray(pred[box], dtype=bool)
    g = np.asarray(gt[box], dtype=bool)
    structure = ndimage.generate_binary_structure(3, 1)
    p_surface = p & ~ndimage.binary_erosion(p, structure=structure, border_value=0)
    g_surface = g & ~ndimage.binary_erosion(g, structure=structure, border_value=0)
    distance_to_g = ndimage.distance_transform_edt(~g_surface, sampling=spacing)
    distance_to_p = ndimage.distance_transform_edt(~p_surface, sampling=spacing)
    distances = np.concatenate((distance_to_g[p_surface], distance_to_p[g_surface]))
    return float(np.percentile(distances, 95))


def evaluate_case(pred: np.ndarray, gt: np.ndarray, previous_gt: np.ndarray, affine: np.ndarray,
                  patient: str, pair_id: str, inference_seconds: float, parameters: int,
                  peak_memory_mib: float | None = None, previous_prediction: np.ndarray | None = None):
    if pred.shape != gt.shape or gt.shape != previous_gt.shape:
        raise ValueError("prediction and masks must have identical original-grid shape")
    if any(np.any(mask > 4) for mask in (pred, gt, previous_gt)):
        raise ValueError("unexpected label")
    spacing = tuple(float(x) for x in np.linalg.norm(affine[:3, :3], axis=0))
    pred_vol = compartment_volumes(pred, affine)
    gt_vol = compartment_volumes(gt, affine)
    previous_gt_vol = compartment_volumes(previous_gt, affine)
    classes = {}
    for label in LABELS:
        p, g = pred == label, gt == label
        dice, status = dice_binary(p, g)
        hd95 = hd95_mm(p, g, spacing) if status == "present" else None
        absolute_error = abs(pred_vol[label] - gt_vol[label])
        relative_error = absolute_error / gt_vol[label] if gt_vol[label] > 0 else None
        classes[str(label)] = {"dice": dice, "hd95_mm": hd95, "absolute_volume_error_cm3": absolute_error,
                               "relative_volume_error": relative_error, "status": status,
                               "false_positive_cm3": pred_vol[label] if status == "false_positive" else 0.0,
                               "predicted_volume_cm3": pred_vol[label], "true_volume_cm3": gt_vol[label]}
    valid_dice = [classes[str(label)]["dice"] for label in LABELS if classes[str(label)]["dice"] is not None]
    true_change = sum(gt_vol[i] - previous_gt_vol[i] for i in (1, 2, 3))
    reference_change = sum(pred_vol[i] - previous_gt_vol[i] for i in (1, 2, 3))
    independent_change = None
    if previous_prediction is not None:
        previous_pred_vol = compartment_volumes(previous_prediction, affine)
        independent_change = sum(pred_vol[i] - previous_pred_vol[i] for i in (1, 2, 3))
    return {"patient": patient, "pair_id": pair_id, "classes": classes,
            "macro_foreground_dice": statistics.mean(valid_dice) if valid_dice else None,
            "enhancing_tissue_dice": classes["3"]["dice"],
            "true_change_cm3": true_change,
            "predicted_change_previous_gt_reference_cm3": reference_change,
            "volume_change_mae_previous_gt_reference_cm3": abs(reference_change - true_change),
            "predicted_change_independent_cm3": independent_change,
            "volume_change_mae_independent_cm3": abs(independent_change-true_change) if independent_change is not None else None,
            "inference_seconds": inference_seconds, "model_parameters": parameters,
            "peak_memory_mib": peak_memory_mib}


def _mean(values):
    values = [float(x) for x in values if x is not None and math.isfinite(x)]
    return float(statistics.mean(values)) if values else None


def summarize_cases(cases: list[dict]):
    if not cases:
        raise ValueError("no cases")
    grouped = defaultdict(list)
    for case in cases:
        grouped[case["patient"]].append(case)
    def summarize(rows):
        result = {"macro_foreground_dice": _mean(x["macro_foreground_dice"] for x in rows),
                  "enhancing_tissue_dice": _mean(x["enhancing_tissue_dice"] for x in rows),
                  "volume_change_mae_previous_gt_reference_cm3": _mean(x["volume_change_mae_previous_gt_reference_cm3"] for x in rows),
                  "volume_change_mae_independent_cm3": _mean(x["volume_change_mae_independent_cm3"] for x in rows),
                  "inference_seconds_per_pair": _mean(x["inference_seconds"] for x in rows)}
        result["classes"] = {}
        for label in LABELS:
            name = str(label)
            values = [x["classes"][name] for x in rows]
            result["classes"][name] = {
                "dice": _mean(x["dice"] for x in values),
                "hd95_mm": _mean(x["hd95_mm"] for x in values),
                "absolute_volume_error_cm3": _mean(x["absolute_volume_error_cm3"] for x in values),
                "relative_volume_error": _mean(x["relative_volume_error"] for x in values),
                "false_positive_cases": sum(x["status"] == "false_positive" for x in values),
                "missed_cases": sum(x["status"] == "missed" for x in values),
                "both_absent_cases": sum(x["status"] == "both_absent" for x in values),
                "hd95_undefined_cases": sum(x["hd95_mm"] is None for x in values),
            }
        return result
    pair_summary = summarize(cases)
    patient_summaries = {patient: summarize(rows) for patient, rows in grouped.items()}
    patient_summary = {key: _mean(x[key] for x in patient_summaries.values()) for key in
                       ("macro_foreground_dice", "enhancing_tissue_dice", "volume_change_mae_previous_gt_reference_cm3", "volume_change_mae_independent_cm3", "inference_seconds_per_pair")}
    patient_summary["classes"] = {str(label): {metric: _mean(x["classes"][str(label)][metric] for x in patient_summaries.values())
                                            for metric in ("dice", "hd95_mm", "absolute_volume_error_cm3", "relative_volume_error")}
                                  for label in LABELS}
    return {"pairs": len(cases), "patients": len(grouped), "pair_mean": pair_summary,
            "patient_mean": patient_summary, "per_patient": patient_summaries}
