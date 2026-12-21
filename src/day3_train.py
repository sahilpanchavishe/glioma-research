"""Reproducible B0/B1/B2 three-epoch pilot on frozen train/validation patients."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import resource
import shutil
import statistics
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import torch
from torch.utils.data import DataLoader

from day3_data import (ROOT, SHAPE, PairSliceDataset, VolumeCache, assert_storage,
                       bytes_free, choose_training_slices, grouped_samples,
                       load_frozen_partitions, read_native_mask, reconstruct_native)
from day3_evaluation import LABELS, evaluate_case, summarize_cases
from preprocessing import TinyUNet, visit_path

PRIVATE = Path("reports/day3_private")
FIGURES = Path("figures/day3")
CHECKPOINTS = Path("checkpoints/day3")
SEED = 20261221
BATCH_SIZE = 2
EPOCHS = 3


def seed_all(seed=SEED):
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)


def pair_id(pair):
    return f"{pair['previous_timepoint']}->{pair['current_timepoint']}"


def dice_ce_loss(logits, target):
    if logits.ndim != 4 or target.ndim != 3 or logits.shape[0] != target.shape[0] or logits.shape[-2:] != target.shape[-2:]:
        raise ValueError("bad logits/target dimensions")
    if logits.shape[1] != 5 or target.min() < 0 or target.max() > 4:
        raise ValueError("bad class mapping")
    # The fixed sanity slice is ~1.5% foreground after resizing; downweight
    # background so the cross-entropy term cannot be minimized by all-background.
    weights = torch.tensor([0.02, 1, 1, 1, 1], device=logits.device, dtype=logits.dtype)
    ce = torch.nn.functional.cross_entropy(logits, target, weight=weights)
    probs = torch.softmax(logits, dim=1)
    truth = torch.nn.functional.one_hot(target, 5).permute(0, 3, 1, 2)
    scores = []
    for label in LABELS:
        if truth[:, label].sum() > 0:
            numerator = 2*(probs[:, label]*truth[:, label]).sum() + 1e-5
            denominator = probs[:, label].sum() + truth[:, label].sum() + 1e-5
            scores.append(numerator/denominator)
    dice_loss = 1 - torch.stack(scores).mean() if scores else logits.new_tensor(0.0)
    loss = 0.5*ce + 0.5*dice_loss
    if not torch.isfinite(loss):
        raise FloatingPointError("nonfinite loss")
    return loss


def sample_dice(logits, target):
    pred = logits.argmax(1)
    scores = []
    for label in LABELS:
        gt = target == label
        if gt.any():
            p = pred == label
            scores.append(float((2*(p & gt).sum()/(p.sum()+gt.sum())).item()))
    return statistics.mean(scores) if scores else 0.0


def sanity_subset(train_pairs, samples):
    grouped = {}
    for pair_index, z in samples:
        grouped.setdefault(pair_index, []).append(z)
    for pair_index, zs in grouped.items():
        pair = train_pairs[pair_index]
        mask, _, _ = read_native_mask(pair["patient"], pair["current_timepoint"])
        positives = [z for z in zs if np.any(mask[:, :, z] == 3) and np.count_nonzero(mask[:, :, z] == 3) > 100]
        backgrounds = [z for z in zs if not np.any(mask[:, :, z])]
        if positives and backgrounds:
            return [(pair_index, positives[0]), (pair_index, backgrounds[0])]
    raise RuntimeError("no suitable fixed overfit subset with ET and background")


def run_sanity(mode, train_pairs, fixed_samples, device):
    dataset = PairSliceDataset(train_pairs, fixed_samples, mode, augment=False)
    items = [dataset[i] for i in range(len(dataset))]
    x = torch.stack([item[0] for item in items]).to(device)
    y = torch.stack([item[1] for item in items]).to(device)
    if not torch.any(y == 3) or not torch.any(y == 0):
        raise RuntimeError("sanity subset lost class 3 or background after resizing")
    seed_all(111)
    model = TinyUNet(input_channels=12 if mode == "b1" else 24).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    model.train()
    with torch.no_grad():
        initial_logits = model(x)
        first_loss = float(dice_ce_loss(initial_logits, y).item())
        first_dice = sample_dice(initial_logits, y)
    losses = []
    gradients_finite = True
    for step in range(700):
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = dice_ce_loss(logits, y)
        loss.backward()
        if step % 20 == 0:
            vector = torch.nn.utils.parameters_to_vector([p.grad for p in model.parameters() if p.grad is not None])
            gradients_finite &= bool(torch.isfinite(vector).all().item())
        optimizer.step()
        losses.append(float(loss.item()))
        if step >= 79 and losses[-1] < 0.75*first_loss and sample_dice(logits.detach(), y) >= 0.60:
            break
    with torch.no_grad():
        final_logits = model(x)
        final_loss = float(dice_ce_loss(final_logits, y).item())
        final_dice = sample_dice(final_logits, y)
    result = {"mode": mode, "samples": len(fixed_samples), "steps": len(losses),
              "initial_loss": first_loss, "final_loss": final_loss,
              "initial_foreground_dice": first_dice, "final_foreground_dice": final_dice,
              "gradients_finite": gradients_finite, "passed": gradients_finite and final_loss < 0.75*first_loss and final_dice >= 0.60,
              "peak_mps_driver_mib": torch.mps.driver_allocated_memory()/2**20}
    del model, optimizer, x, y, dataset
    torch.mps.empty_cache()
    return result


def atomic_checkpoint(path: Path, payload: dict):
    assert_storage()
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temp)
    os.replace(temp, path)


def load_checkpoint(path: Path, model, optimizer, config_signature: str, device="mps"):
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    if checkpoint["config_signature"] != config_signature:
        raise ValueError("checkpoint configuration mismatch")
    model.load_state_dict(checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    return checkpoint


def save_state(path, model, optimizer, config_signature, epoch, next_batch, running_loss, history, best_dice):
    atomic_checkpoint(path, {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                             "config_signature": config_signature, "epoch": epoch,
                             "next_batch": next_batch, "running_loss": running_loss,
                             "history": history, "best_dice": best_dice,
                             "torch_cpu_rng": torch.get_rng_state()})


def evaluate_b0(val_pairs):
    cases = []
    for pair in val_pairs:
        prev, _, affine = read_native_mask(pair["patient"], pair["previous_timepoint"])
        current, _, _ = read_native_mask(pair["patient"], pair["current_timepoint"])
        start = time.perf_counter()
        pred = prev.copy()
        elapsed = time.perf_counter()-start
        case = evaluate_case(pred, current, prev, affine, pair["patient"], pair_id(pair), elapsed, 0)
        assert abs(case["predicted_change_previous_gt_reference_cm3"]) < 1e-8
        cases.append(case)
    return cases


def validate_model(model, mode, val_pairs, device, return_predictions=False):
    model.eval()
    cache = VolumeCache(ROOT)
    cases, losses, predictions = [], [], {}
    with torch.inference_mode():
        for pair in val_pairs:
            local = PairSliceDataset([pair], [(0, z) for z in range(SHAPE[2])], mode)
            local.cache = cache
            loader = DataLoader(local, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
            prediction = np.zeros(SHAPE, dtype=np.uint8)
            forward_seconds = 0.0
            for images, targets, _, zs in loader:
                images = images.to(device)
                targets = targets.to(device)
                torch.mps.synchronize(); start = time.perf_counter()
                logits = model(images)
                torch.mps.synchronize(); forward_seconds += time.perf_counter()-start
                losses.append(float(dice_ce_loss(logits, targets).item()) * images.shape[0])
                batch_pred = logits.argmax(dim=1).to("cpu").numpy().astype(np.uint8)
                for i, z in enumerate(zs.tolist()):
                    prediction[:, :, z] = reconstruct_native(batch_pred[i], SHAPE[:2])
            gt = cache.get(pair["patient"], pair["current_timepoint"], need_mask=True)["mask"]
            previous_gt, _, affine = read_native_mask(pair["patient"], pair["previous_timepoint"])
            case = evaluate_case(prediction, gt, previous_gt, affine, pair["patient"], pair_id(pair),
                                 forward_seconds, sum(p.numel() for p in model.parameters()),
                                 torch.mps.driver_allocated_memory()/2**20)
            cases.append(case)
            if return_predictions:
                predictions[(pair["patient"], pair["current_timepoint"])] = prediction
            print(json.dumps({"event": "validation_pair", "mode": mode, "pair": len(cases), "of": len(val_pairs),
                              "dice": case["macro_foreground_dice"]}), flush=True)
    return sum(losses)/(len(val_pairs)*SHAPE[2]), cases, predictions


def config_signature(config: dict):
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()


def train_mode(mode, train_pairs, val_pairs, samples, device, resume=False):
    seed_all(SEED)
    model = TinyUNet(input_channels=12 if mode == "b1" else 24, classes=5, base=8).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    config = {"mode": mode, "seed": SEED, "epochs": EPOCHS, "batch_size": BATCH_SIZE,
              "lr": 0.001, "base": 8, "size": 128, "train_pairs": [(p["patient"], p["previous_timepoint"], p["current_timepoint"]) for p in train_pairs],
              "val_pairs": [(p["patient"], p["previous_timepoint"], p["current_timepoint"]) for p in val_pairs],
              "samples": samples}
    signature = config_signature(config)
    latest, best = CHECKPOINTS/f"{mode}_latest.pt", CHECKPOINTS/f"{mode}_best.pt"
    history = []
    best_dice = -1.0
    start_epoch = start_batch = 0
    running_loss = 0.0
    if resume and latest.exists():
        state = load_checkpoint(latest, model, optimizer, signature)
        start_epoch, start_batch = state["epoch"], state["next_batch"]
        running_loss, history, best_dice = state["running_loss"], state["history"], state["best_dice"]
        torch.set_rng_state(state["torch_cpu_rng"].cpu())
    elif latest.exists():
        raise FileExistsError(f"{latest} exists; use --resume")
    total_start = time.perf_counter()
    for epoch in range(start_epoch, EPOCHS):
        assert_storage()
        model.train()
        ordered = grouped_samples(samples, SEED, epoch)
        full_batches = math.ceil(len(ordered)/BATCH_SIZE)
        offset = start_batch*BATCH_SIZE if epoch == start_epoch else 0
        dataset = PairSliceDataset(train_pairs, ordered[offset:], mode, epoch=epoch, augment=True)
        loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
        epoch_start = time.perf_counter()
        loss_sum = running_loss if epoch == start_epoch else 0.0
        seen = offset
        peak_mps = 0.0
        for local_batch, (images, targets, _, _) in enumerate(loader):
            images, targets = images.to(device), targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = dice_ce_loss(logits, targets)
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.item())*images.shape[0]
            seen += images.shape[0]
            batch_number = start_batch+local_batch+1 if epoch == start_epoch else local_batch+1
            if batch_number % 25 == 0 or batch_number == full_batches:
                peak_mps = max(peak_mps, torch.mps.driver_allocated_memory()/2**20)
                save_state(latest, model, optimizer, signature, epoch, batch_number, loss_sum, history, best_dice)
                print(json.dumps({"event": "train_progress", "mode": mode, "epoch": epoch+1,
                                  "batch": batch_number, "batches": full_batches,
                                  "elapsed_s": time.perf_counter()-epoch_start}), flush=True)
        torch.mps.synchronize()
        train_seconds = time.perf_counter()-epoch_start
        train_loss = loss_sum/len(ordered)
        val_start = time.perf_counter()
        val_loss, cases, _ = validate_model(model, mode, val_pairs, device)
        val_seconds = time.perf_counter()-val_start
        summary = summarize_cases(cases)
        score = summary["patient_mean"]["macro_foreground_dice"]
        entry = {"epoch": epoch+1, "train_loss": train_loss, "val_loss": val_loss,
                 "val_patient_macro_dice": score, "val_pair_macro_dice": summary["pair_mean"]["macro_foreground_dice"],
                 "train_seconds": train_seconds, "validation_seconds": val_seconds,
                 "train_samples_per_s": len(ordered)/train_seconds,
                 "peak_mps_driver_mib": max(peak_mps, torch.mps.driver_allocated_memory()/2**20),
                 "process_peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20,
                 "disk_free_gib": bytes_free()/2**30, "summary": summary, "cases": cases}
        history.append(entry)
        if score is not None and score > best_dice:
            best_dice = score
            save_state(best, model, optimizer, signature, epoch+1, 0, 0.0, history, best_dice)
        save_state(latest, model, optimizer, signature, epoch+1, 0, 0.0, history, best_dice)
        (PRIVATE/f"{mode}_history.json").write_text(json.dumps(history, indent=2) + "\n")
        print(json.dumps({"event": "epoch_complete", "mode": mode, "epoch": epoch+1,
                          "train_loss": train_loss, "val_loss": val_loss, "val_patient_macro_dice": score,
                          "train_s": train_seconds, "val_s": val_seconds, "free_gib": entry["disk_free_gib"]}), flush=True)
        start_batch = 0
        running_loss = 0.0
    return history, time.perf_counter()-total_start


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--sanity-only", action="store_true")
    args = parser.parse_args()
    assert_storage()
    if not torch.backends.mps.is_available():
        raise RuntimeError("MPS unavailable")
    PRIVATE.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    CHECKPOINTS.mkdir(parents=True, exist_ok=True)
    splits, selected = load_frozen_partitions()
    train_pairs, val_pairs = selected["train"], selected["validation"]
    samples = json.loads((PRIVATE/"training_slices.json").read_text())
    samples = [tuple(x) for x in samples]
    if len(samples) != len(train_pairs)*8:
        raise ValueError("training slice schedule mismatch")
    print(json.dumps({"event": "setup", "train_pairs": len(train_pairs), "validation_pairs": len(val_pairs),
                      "train_samples_per_epoch": len(samples), "device": "mps", "free_gib": bytes_free()/2**30}), flush=True)
    b0_cases = evaluate_b0(val_pairs)
    (PRIVATE/"b0_cases.json").write_text(json.dumps(b0_cases, indent=2) + "\n")
    print(json.dumps({"event": "b0_complete", "patient_macro_dice": summarize_cases(b0_cases)["patient_mean"]["macro_foreground_dice"]}), flush=True)
    sanity_path = PRIVATE/"sanity.json"
    if not args.resume or not sanity_path.exists():
        fixed = sanity_subset(train_pairs, samples)
        sanity = [run_sanity(mode, train_pairs, fixed, "mps") for mode in ("b1", "b2")]
        sanity_path.write_text(json.dumps({"fixed_samples": fixed, "results": sanity}, indent=2) + "\n")
        print(json.dumps({"event": "sanity_complete", "results": sanity}), flush=True)
        if not all(x["passed"] for x in sanity):
            raise RuntimeError("overfit sanity check failed; pilot not started")
    else:
        sanity = json.loads(sanity_path.read_text())["results"]
        if not all(x["passed"] for x in sanity):
            raise RuntimeError("existing sanity check failed")
    if args.sanity_only:
        return
    seed_all(SEED)  # Fresh pilot models and optimizers; sanity weights are discarded.
    runtime_path = PRIVATE/"training_runtime.json"
    timings = json.loads(runtime_path.read_text()) if args.resume and runtime_path.exists() else {}
    for mode in ("b1", "b2"):
        history, seconds = train_mode(mode, train_pairs, val_pairs, samples, "mps", args.resume)
        if len(history) == EPOCHS and (mode not in timings or seconds >= 1):
            timings[mode] = seconds
    runtime_path.write_text(json.dumps(timings, indent=2) + "\n")
    print(json.dumps({"event": "training_complete", "runtime_s": timings, "free_gib": bytes_free()/2**30}), flush=True)


if __name__ == "__main__":
    main()
