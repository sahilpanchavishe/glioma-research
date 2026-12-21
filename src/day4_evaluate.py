"""Private full-grid Day 4 evaluation; no held-out imaging is read."""
from __future__ import annotations

import json
import math
import resource
import statistics
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from day3_data import ROOT, SHAPE, VolumeCache, assert_storage, extract_cached, load_frozen_partitions, read_native_mask, reconstruct_native
from day3_evaluation import LABELS, compartment_volumes, evaluate_case, summarize_cases
from day4_audit import prediction_audit
from day4_data import mri_brain_support
from day4_train import config_signature
from preprocessing import TinyUNet

PRIVATE = Path("reports/day4_private")
CHECKPOINTS = Path("checkpoints/day4")


def preceding_context(pair, available_pairs):
    """Find a visit before pair.previous; never use current or later MRI."""
    prior = [p for p in available_pairs if p["patient"] == pair["patient"]
             and p["current_timepoint"] == pair["previous_timepoint"]
             and p["previous_timepoint"] < pair["previous_timepoint"]]
    if len(prior) > 1:
        raise ValueError("ambiguous earlier context")
    return prior[0]["previous_timepoint"] if prior else None


def change_metrics(pred_current, pred_previous, gt_current, gt_previous, affine):
    """Per-compartment and total burden (labels 1-3) physical changes."""
    if len({x.shape for x in (pred_current,pred_previous,gt_current,gt_previous)}) != 1:
        raise ValueError("volume-change masks must share the native grid")
    vc = compartment_volumes(pred_current, affine)
    vp = compartment_volumes(pred_previous, affine)
    gc = compartment_volumes(gt_current, affine)
    gp = compartment_volumes(gt_previous, affine)
    rows = {}
    for label in LABELS:
        truth, predicted = gc[label]-gp[label], vc[label]-vp[label]
        rows[str(label)] = {"true_cm3": truth, "predicted_cm3": predicted,
                            "error_cm3": predicted-truth, "absolute_error_cm3": abs(predicted-truth)}
    truth = sum(rows[str(k)]["true_cm3"] for k in (1, 2, 3))
    predicted = sum(rows[str(k)]["predicted_cm3"] for k in (1, 2, 3))
    return {"compartments": rows, "total_labels_1_3": {"true_cm3": truth,
            "predicted_cm3": predicted, "error_cm3": predicted-truth,
            "absolute_error_cm3": abs(predicted-truth)}}


def predict_visit(model, mode, patient, current_timepoint, previous_timepoint, cache, config):
    if mode == "b2" and (previous_timepoint is None or previous_timepoint >= current_timepoint):
        raise ValueError("B2 requires strictly earlier MRI context")
    current = cache.get(patient, current_timepoint, need_mask=False)
    previous = cache.get(patient, previous_timepoint, need_mask=False) if mode == "b2" else None
    pred = np.zeros(SHAPE, dtype=np.uint8)
    elapsed = 0.0
    with torch.inference_mode():
        for z0 in range(0, SHAPE[2], config["batch_size"]):
            batch = []
            for z in range(z0, min(z0+config["batch_size"], SHAPE[2])):
                curr, _ = extract_cached(current, z, include_mask=False)
                if previous is not None:
                    prev, _ = extract_cached(previous, z, include_mask=False)
                    curr = np.concatenate((prev, curr), axis=0)
                batch.append(curr)
            input_tensor = torch.from_numpy(np.stack(batch)).to("mps")
            torch.mps.synchronize(); start = time.perf_counter()
            label = model(input_tensor).argmax(1)
            torch.mps.synchronize(); elapsed += time.perf_counter()-start
            for j, small in enumerate(label.cpu().numpy()):
                pred[:, :, z0+j] = reconstruct_native(small.astype(np.uint8), SHAPE[:2])
    support = mri_brain_support(current["volumes"], config["inference_brain_support_dilation_voxels"])
    pred[~support] = 0
    return pred, elapsed


def load_model(mode, config):
    channels = 12 if mode == "b1" else 24
    model = TinyUNet(input_channels=channels, classes=5, base=config["base_width"]).to("mps")
    state = torch.load(CHECKPOINTS/f"{mode}_best.pt", map_location="mps", weights_only=False)
    _, selected = load_frozen_partitions()
    samples = json.loads((PRIVATE/"training_slices.json").read_text())
    expected = config_signature(config, mode, selected["train"]+selected["validation"], samples)
    if state["signature"] != expected:
        raise ValueError(f"{mode} checkpoint does not match frozen data and configuration")
    model.load_state_dict(state["model"])
    model.eval()
    return model, state["epoch"], sum(p.numel() for p in model.parameters())


def precision_recall(confusion):
    c = np.asarray(confusion)
    return {str(k): {"precision": float(c[k,k]/c[:,k].sum()) if c[:,k].sum() else None,
                     "recall": float(c[k,k]/c[k,:].sum()) if c[k,:].sum() else None,
                     "tp_voxels": int(c[k,k]), "fp_voxels": int(c[:,k].sum()-c[k,k]),
                     "fn_voxels": int(c[k,:].sum()-c[k,k])} for k in LABELS}


def change_summary(cases, key):
    values = [(x["patient"], x[key]["total_labels_1_3"]["error_cm3"]) for x in cases if x.get(key)]
    if not values:
        return {"pairs": 0, "patients": 0, "mae_cm3": None, "rmse_cm3": None, "signed_bias_cm3": None}
    total_errors = [v for _, v in values]
    patients = set(p for p, _ in values)
    compartments = {}
    for label in LABELS:
        compartment_errors = [x[key]["compartments"][str(label)]["error_cm3"] for x in cases if x.get(key)]
        compartments[str(label)] = {"mae_cm3": statistics.mean(abs(v) for v in compartment_errors),
                                    "rmse_cm3": math.sqrt(statistics.mean(v*v for v in compartment_errors)),
                                    "signed_bias_cm3": statistics.mean(compartment_errors)}
    return {"pairs": len(values), "patients": len(patients),
            "mae_cm3": statistics.mean(abs(v) for v in total_errors),
            "rmse_cm3": math.sqrt(statistics.mean(v*v for v in total_errors)),
            "signed_bias_cm3": statistics.mean(total_errors),
            "patient_mean_mae_cm3": statistics.mean(statistics.mean(abs(v) for p,v in values if p==patient) for patient in patients),
            "compartments": compartments}


def main():
    assert_storage()
    if not torch.backends.mps.is_available():
        raise RuntimeError("MPS unavailable")
    config = json.loads(Path("configs/day4_baselines.json").read_text())
    _, selected = load_frozen_partitions()
    pairs = selected["validation"]
    models = {mode: load_model(mode, config) for mode in ("b1", "b2")}
    caches = {mode: VolumeCache(ROOT, max_visits=2, max_bytes=384*2**20) for mode in models}
    cases = {mode: [] for mode in ("b0", "b1", "b2")}
    audits = {mode: [] for mode in ("b0", "b1", "b2")}
    for pair in pairs:
        patient, prev, curr = pair["patient"], pair["previous_timepoint"], pair["current_timepoint"]
        gt, _, affine = read_native_mask(patient, curr)
        previous_gt, _, _ = read_native_mask(patient, prev)
        prior = preceding_context(pair, pairs)
        row_base = {"patient": patient, "previous_timepoint": prev, "current_timepoint": curr,
                    "elapsed_days": pair["elapsed_days"], "earlier_context": prior}
        start = time.perf_counter()
        b0_prediction = previous_gt.copy()
        b0_seconds = time.perf_counter()-start
        b0 = evaluate_case(b0_prediction, gt, previous_gt, affine, patient, f"{prev}->{curr}", b0_seconds, 0)
        b0.update(row_base)
        b0["oracle_persistence_change"] = change_metrics(b0_prediction, previous_gt, gt, previous_gt, affine)
        cases["b0"].append(b0)
        b0_brain = mri_brain_support(caches["b1"].get(patient, curr)["volumes"], 0)
        audits["b0"].append({**row_base, **prediction_audit(b0_prediction, gt, b0_brain, affine)})
        for mode, (model, best_epoch, parameters) in models.items():
            cache = caches[mode]
            predicted, inference_seconds = predict_visit(model, mode, patient, curr, prev, cache, config)
            previous_pred = None
            previous_seconds = None
            if mode == "b1" or prior is not None:
                previous_pred, previous_seconds = predict_visit(model, mode, patient, prev, prior, cache, config)
            case = evaluate_case(predicted, gt, previous_gt, affine, patient, f"{prev}->{curr}",
                                 inference_seconds, parameters, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20,
                                 previous_prediction=previous_pred)
            case.update(row_base)
            case["best_epoch"] = best_epoch
            case["previous_inference_seconds"] = previous_seconds
            case["previous_gt_reference_change"] = change_metrics(predicted, previous_gt, gt, previous_gt, affine)
            case["independent_change"] = change_metrics(predicted, previous_pred, gt, previous_gt, affine) if previous_pred is not None else None
            case["predicted_persistence_change"] = change_metrics(previous_pred, previous_pred, gt, previous_gt, affine) if previous_pred is not None else None
            brain = mri_brain_support(cache.get(patient, curr)["volumes"], 0)
            audits[mode].append({**row_base, **prediction_audit(predicted, gt, brain, affine)})
            cases[mode].append(case)
        print(json.dumps({"event":"evaluated", "pairs_done": len(cases["b0"]), "of":len(pairs)}), flush=True)
    shared = {(x["patient"],x["previous_timepoint"],x["current_timepoint"])
              for x in cases["b2"] if x["independent_change"] is not None}
    summaries = {}
    for mode in ("b0","b1","b2"):
        summary = summarize_cases(cases[mode]); summary.pop("per_patient")
        confusion = np.sum([np.asarray(x["confusion"], dtype=np.int64) for x in audits[mode]],axis=0) if audits[mode] else None
        summary["precision_recall"] = precision_recall(confusion) if confusion is not None else None
        summary["confusion"] = confusion.tolist() if confusion is not None else None
        summary["previous_gt_reference_change"] = change_summary(cases[mode], "previous_gt_reference_change") if mode != "b0" else change_summary(cases[mode], "oracle_persistence_change")
        summary["independent_change"] = change_summary(cases[mode], "independent_change")
        summary["predicted_persistence_change"] = change_summary(cases[mode], "predicted_persistence_change")
        summary["independent_shared_subset"] = change_summary([x for x in cases[mode] if
            (x["patient"],x["previous_timepoint"],x["current_timepoint"]) in shared], "independent_change")
        summary["parameters"] = models[mode][2] if mode in models else 0
        summary["best_epoch"] = models[mode][1] if mode in models else None
        summaries[mode] = summary
    PRIVATE.mkdir(parents=True, exist_ok=True)
    (PRIVATE/"final_cases.json").write_text(json.dumps(cases,indent=2)+"\n")
    (PRIVATE/"final_audits.json").write_text(json.dumps(audits,indent=2)+"\n")
    (PRIVATE/"final_summary.json").write_text(json.dumps(summaries,indent=2)+"\n")
    print(json.dumps({"event":"evaluation_complete", "summary": {k:{"patient_dice":v["patient_mean"]["macro_foreground_dice"],
       "previous_gt_reference_change":v["previous_gt_reference_change"], "independent_change":v["independent_change"],
       "independent_shared_subset":v["independent_shared_subset"]} for k,v in summaries.items()}}), flush=True)


if __name__ == "__main__":
    main()
