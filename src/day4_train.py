"""Locked 25-epoch B1/B2 training with full-volume validation and safe resume."""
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
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from day3_data import ROOT, SHAPE, PairSliceDataset, VolumeCache, assert_storage, grouped_samples, load_frozen_partitions, read_native_mask, reconstruct_native
from day3_evaluation import compartment_volumes, dice_binary
from day4_data import augment_batch, balanced_slices, mri_brain_support
from day4_loss import dice_ce_loss
from preprocessing import TinyUNet

CONFIG_PATH = Path("configs/day4_baselines.json")
PRIVATE = Path("reports/day4_private")
CHECKPOINTS = Path("checkpoints/day4")


def config_signature(config, mode, pairs, samples):
    values = {"config": config, "mode": mode,
              "split_sha256": hashlib.sha256(Path("reports/day2_private/splits.json").read_bytes()).hexdigest(),
              "pairs": [(p["patient"], p["previous_timepoint"], p["current_timepoint"]) for p in pairs],
              "samples": samples}
    return hashlib.sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)


def atomic_save(path, payload):
    assert_storage()
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temp)
    os.replace(temp, path)


def checkpoint_state(model, optimizer, scheduler, signature, epoch, next_batch, running_loss, history, best_score):
    return {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(), "signature": signature,
            "epoch": epoch, "next_batch": next_batch, "running_loss": running_loss,
            "history": history, "best_score": best_score,
            "torch_cpu_rng": torch.get_rng_state()}


def restore(path, model, optimizer, scheduler, signature, device="mps"):
    state = torch.load(path, map_location=device, weights_only=False)
    if state["signature"] != signature:
        raise ValueError("checkpoint/configuration mismatch")
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    torch.set_rng_state(state["torch_cpu_rng"].cpu())
    return state


def mean_defined(values):
    values = [x for x in values if x is not None]
    return float(statistics.mean(values)) if values else None


def is_better_checkpoint(score, best_score):
    return score is not None and math.isfinite(score) and score > best_score


def quick_case(pred, gt, affine, patient, pair, inference_seconds):
    classes = {str(label): dice_binary(pred == label, gt == label)[0] for label in range(1, 5)}
    pv, gv = compartment_volumes(pred, affine), compartment_volumes(gt, affine)
    return {"patient": patient, "previous_timepoint": pair["previous_timepoint"],
            "current_timepoint": pair["current_timepoint"], "elapsed_days": pair["elapsed_days"],
            "macro_dice": mean_defined(classes.values()), "class_dice": classes,
            "predicted_volumes_cm3": {str(k): pv[k] for k in pv},
            "true_volumes_cm3": {str(k): gv[k] for k in gv},
            "inference_seconds": inference_seconds}


def patient_metrics(cases):
    grouped = defaultdict(list)
    for case in cases:
        grouped[case["patient"]].append(case)
    macro = mean_defined(mean_defined(c["macro_dice"] for c in rows) for rows in grouped.values())
    classes = {str(label): mean_defined(mean_defined(c["class_dice"][str(label)] for c in rows) for rows in grouped.values())
               for label in range(1, 5)}
    return {"macro_foreground_dice": macro, "class_dice": classes, "enhancing_tissue_dice": classes["3"],
            "pairs": len(cases), "patients": len(grouped)}


def validate(model, mode, val_pairs, config):
    model.eval()
    cache = VolumeCache(ROOT, max_visits=config["ram_cache_visits"], max_bytes=config["ram_cache_limit_mib"]*2**20)
    losses = []
    cases = []
    with torch.inference_mode():
        for pair in val_pairs:
            dataset = PairSliceDataset([pair], [(0, z) for z in range(SHAPE[2])], mode)
            dataset.cache = cache
            loader = DataLoader(dataset, batch_size=config["batch_size"], num_workers=0, shuffle=False)
            pred = np.zeros(SHAPE, dtype=np.uint8)
            forward_seconds = 0.0
            for images, targets, _, zs in loader:
                images, targets = images.to("mps"), targets.to("mps")
                torch.mps.synchronize(); start = time.perf_counter()
                logits = model(images)
                torch.mps.synchronize(); forward_seconds += time.perf_counter()-start
                loss = dice_ce_loss(logits, targets, config["cross_entropy_class_weights"])
                losses.append((float(loss.item()), images.shape[0]))
                labels = logits.argmax(1).to("cpu").numpy().astype(np.uint8)
                for i, z in enumerate(zs.tolist()):
                    pred[:, :, z] = reconstruct_native(labels[i], SHAPE[:2])
            current = cache.get(pair["patient"], pair["current_timepoint"], need_mask=True)
            support = mri_brain_support(current["volumes"], config["inference_brain_support_dilation_voxels"])
            pred[~support] = 0  # MRI-derived only; no ground-truth mask enters support.
            gt, _, affine = read_native_mask(pair["patient"], pair["current_timepoint"])
            cases.append(quick_case(pred, gt, affine, pair["patient"], pair, forward_seconds))
    val_loss = sum(x*n for x, n in losses)/sum(n for _, n in losses)
    return val_loss, patient_metrics(cases), cases


def train_one(mode, config, train_pairs, val_pairs, samples, resume):
    seed_all(config["seed"])
    channels = 12 if mode == "b1" else 24
    model = TinyUNet(input_channels=channels, classes=5, base=config["base_width"]).to("mps")
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["initial_learning_rate"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config["epochs"], eta_min=config["minimum_learning_rate"])
    signature = config_signature(config, mode, train_pairs+val_pairs, samples)
    latest = CHECKPOINTS/f"{mode}_latest.pt"
    best = CHECKPOINTS/f"{mode}_best.pt"
    history = []
    epoch0 = batch0 = 0
    running_loss = 0.0
    best_score = -1.0
    if latest.exists():
        if not resume:
            raise FileExistsError(f"{latest} exists; use --resume")
        state = restore(latest, model, optimizer, scheduler, signature)
        epoch0, batch0 = state["epoch"], state["next_batch"]
        running_loss, history, best_score = state["running_loss"], state["history"], state["best_score"]
    started = time.perf_counter()
    for epoch in range(epoch0, config["epochs"]):
        assert_storage()
        lr = optimizer.param_groups[0]["lr"]
        model.train()
        order = grouped_samples(samples, config["seed"], epoch)
        total_batches = math.ceil(len(order)/config["batch_size"])
        start_batch = batch0 if epoch == epoch0 else 0
        offset = start_batch*config["batch_size"]
        dataset = PairSliceDataset(train_pairs, order[offset:], mode, epoch=epoch, augment=False)
        loader = DataLoader(dataset, batch_size=config["batch_size"], num_workers=0, shuffle=False)
        loss_sum = running_loss if epoch == epoch0 else 0.0
        epoch_started = time.perf_counter()
        for local_batch, (images, targets, indices, zs) in enumerate(loader):
            images, targets = images.to("mps"), targets.to("mps")
            images, targets = augment_batch(images, targets, indices, zs, epoch, config)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = dice_ce_loss(logits, targets, config["cross_entropy_class_weights"])
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.item())*images.shape[0]
            batch_number = start_batch+local_batch+1
            if batch_number % 25 == 0 or batch_number == total_batches:
                atomic_save(latest, checkpoint_state(model, optimizer, scheduler, signature, epoch, batch_number, loss_sum, history, best_score))
                print(json.dumps({"event": "progress", "mode": mode, "epoch": epoch+1,
                                  "batch": batch_number, "of": total_batches}), flush=True)
        torch.mps.synchronize()
        train_seconds = time.perf_counter()-epoch_started
        validation_started = time.perf_counter()
        val_loss, patient, cases = validate(model, mode, val_pairs, config)
        validation_seconds = time.perf_counter()-validation_started
        score = patient["macro_foreground_dice"]
        epoch_row = {"epoch": epoch+1, "learning_rate": lr,
                     "train_loss": loss_sum/len(order), "validation_loss": val_loss,
                     "patient_metrics": patient, "validation_cases": cases,
                     "training_examples": len(order), "optimizer_steps": total_batches,
                     "train_seconds": train_seconds, "validation_seconds": validation_seconds,
                     "epoch_seconds": train_seconds+validation_seconds,
                     "peak_process_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20,
                     "mps_driver_mib": torch.mps.driver_allocated_memory()/2**20,
                     "free_disk_gib": shutil.disk_usage(".").free/2**30}
        history.append(epoch_row)
        if is_better_checkpoint(score, best_score):
            best_score = score
            atomic_save(best, checkpoint_state(model, optimizer, scheduler, signature, epoch+1, 0, 0.0, history, best_score))
        scheduler.step()
        atomic_save(latest, checkpoint_state(model, optimizer, scheduler, signature, epoch+1, 0, 0.0, history, best_score))
        (PRIVATE/f"{mode}_history.json").write_text(json.dumps(history, indent=2) + "\n")
        remaining = (config["epochs"]-epoch-1)*epoch_row["epoch_seconds"]
        print(json.dumps({"event": "epoch_complete", "mode": mode, "epoch": epoch+1,
                          "lr": lr, "train_loss": epoch_row["train_loss"], "val_loss": val_loss,
                          "patient_dice": score, "epoch_seconds": epoch_row["epoch_seconds"],
                          "remaining_eta_s": remaining, "free_disk_gib": epoch_row["free_disk_gib"]}), flush=True)
        batch0 = 0
        running_loss = 0.0
    return history, time.perf_counter()-started, sum(p.numel() for p in model.parameters())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--mode", choices=("b1", "b2", "both"), default="both")
    args = parser.parse_args()
    assert_storage()
    if not torch.backends.mps.is_available():
        raise RuntimeError("MPS unavailable")
    config = json.loads(CONFIG_PATH.read_text())
    _, selected = load_frozen_partitions()
    train_pairs, val_pairs = selected["train"], selected["validation"]
    samples = balanced_slices(train_pairs, seed=config["seed"])
    if len(samples) != len(train_pairs)*config["train_slices_per_pair"]:
        raise RuntimeError("training slice schedule mismatch")
    PRIVATE.mkdir(parents=True, exist_ok=True)
    CHECKPOINTS.mkdir(parents=True, exist_ok=True)
    schedule_path = PRIVATE/"training_slices.json"
    if schedule_path.exists() and json.loads(schedule_path.read_text()) != [list(x) for x in samples]:
        raise ValueError("training slices changed")
    schedule_path.write_text(json.dumps(samples) + "\n")
    run_config = {"config": config, "config_sha256": hashlib.sha256(CONFIG_PATH.read_bytes()).hexdigest(),
                  "split_sha256": hashlib.sha256(Path("reports/day2_private/splits.json").read_bytes()).hexdigest(),
                  "pair_manifest_sha256": hashlib.sha256(Path("reports/day2_private/pairs.json").read_bytes()).hexdigest(),
                  "training_samples": len(samples), "training_pairs": len(train_pairs),
                  "validation_pairs": len(val_pairs), "torch": torch.__version__, "numpy": np.__version__}
    (PRIVATE/"run_config.json").write_text(json.dumps(run_config, indent=2) + "\n")
    modes = ("b1", "b2") if args.mode == "both" else (args.mode,)
    timings_path = PRIVATE/"run_times.json"
    timings = json.loads(timings_path.read_text()) if timings_path.exists() else {}
    for mode in modes:
        history, seconds, parameters = train_one(mode, config, train_pairs, val_pairs, samples, args.resume)
        if len(history) == config["epochs"] and (mode not in timings or seconds >= 1):
            timings[mode] = seconds
        timings_path.write_text(json.dumps(timings, indent=2) + "\n")
        print(json.dumps({"event": "mode_complete", "mode": mode, "epochs": len(history),
                          "parameters": parameters, "runtime_s": timings.get(mode),
                          "free_disk_gib": shutil.disk_usage(".").free/2**30}), flush=True)


if __name__ == "__main__":
    main()
