"""Day 6: do earlier scans and real time gaps help? Patient-grouped cross-validation.

  python src/day6_run.py --stage prepare  # manifest, lockbox, folds
  python src/day6_run.py --stage cache    # compressed slice cache (about 2 GB)
  python src/day6_run.py --stage bench    # time both widths, apply the fixed width rule
  python src/day6_run.py --stage train    # folds x arms x seeds; restartable

The 30 lockbox patients are never opened here.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import random
import shutil
import statistics
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from day3_data import SHAPE, assert_storage, read_native_mask
from day3_evaluation import evaluate_case
from day4_evaluate import change_metrics
from day4_loss import dice_ce_loss
from day4_train import atomic_save, seed_all
from day5_data import Geometry, history_of, shuffled_gaps
from day5_models import USES_TIME, build
from day6_data import (PRIVATE, TABLE, SliceStore, batches, build_cache, collate, load_development, prepare,
                       rng_for, visit_keys, write_json)

CONFIG = Path("configs/day6_cv.json")
CHECKPOINTS = Path("checkpoints/day6")
CODE = ("day6_data.py", "day6_run.py", "day5_data.py", "day5_models.py", "day4_loss.py", "preprocessing.py")


def device_name():
    return "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"


def sync(device):
    if device == "mps":
        torch.mps.synchronize()


def log(**row):
    print(json.dumps({"time": time.strftime("%H:%M:%S"), **row}), flush=True)


def signature(config, extra):
    here = Path(__file__).parent
    parts = [config, extra, {n: hashlib.sha256((here/n).read_bytes()).hexdigest() for n in CODE},
             {n: hashlib.sha256((PRIVATE/n).read_bytes()).hexdigest() for n in ("split.json", "pairs.json")}]
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()


def decode(images, device):
    return torch.from_numpy(TABLE).to(device)[torch.from_numpy(images).to(device).long()]


def augment(images, targets, seeds, aug):
    """Day 5 transform (shared by all visits and the mask), with noise drawn on the device."""
    b, t, c, h, w = images.shape
    theta, scale = [], []
    for seed in seeds:
        rng = random.Random(seed)
        a = math.radians(rng.uniform(-aug["rotation_degrees"], aug["rotation_degrees"]))
        tx = rng.uniform(-aug["translation_pixels"], aug["translation_pixels"])*2/w
        ty = rng.uniform(-aug["translation_pixels"], aug["translation_pixels"])*2/h
        flip = -1 if rng.random() < aug["left_right_flip_probability"] else 1
        theta.append([[flip*math.cos(a), -math.sin(a)*h/w, tx], [flip*math.sin(a)*w/h, math.cos(a), ty]])
        scale.append(rng.uniform(aug["intensity_scale_min"], aug["intensity_scale_max"]))
    flat = images.reshape(b, t*c, h, w)
    grid = F.affine_grid(torch.tensor(theta, dtype=flat.dtype, device=flat.device), flat.shape, align_corners=False)
    out = F.grid_sample(flat, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    mask = F.grid_sample(targets[:, None].to(flat.dtype), grid, mode="nearest", padding_mode="zeros", align_corners=False)
    out = out*torch.tensor(scale, dtype=flat.dtype, device=flat.device)[:, None, None, None]
    out = out+aug["gaussian_noise_std"]*torch.randn_like(out)*(out != 0)
    return out.reshape(b, t, c, h, w), mask[:, 0].round().long()


def matched_model(arm, width, config, seed):
    """Every arm starts as the same function: shared weights are identical for a seed,
    and the extra time input starts at zero weight. Otherwise a lucky start could pass
    for a benefit of history or time."""
    settings = {"base_width": width, "temporal": config["temporal"]}
    seed_all(seed)
    reference = build("convgru", settings).state_dict()
    model = build(arm, settings)
    state = model.state_dict()
    for name, value in reference.items():
        if state[name].shape == value.shape:
            state[name] = value.clone()
        else:  # gate convolutions with one more input channel, the last one
            state[name] = torch.zeros_like(state[name])
            state[name][:, :value.shape[1]] = value
    model.load_state_dict(state)
    seed_all(seed)
    return model


def loader(store, pairs, config, seed, max_history, dropout, workers=3, ahead=8):
    """Decode batches in background threads; order and content depend only on the seed."""
    histories = [history_of(p["patient"], p["current_timepoint"], pairs, max_history) for p in pairs]

    def make(step, batch):
        rng = rng_for("step", seed, step)
        drop = [rng.random() < dropout for _ in batch]
        return (*collate(store, pairs, batch, histories, max_history, drop), [rng.getrandbits(40) for _ in batch])

    with ThreadPoolExecutor(workers) as pool:
        source, waiting = enumerate(batches(store, pairs, config, seed)), deque()
        while True:
            while len(waiting) < ahead:
                waiting.append(pool.submit(make, *next(source)))
            yield waiting.popleft().result()


def train(arm, width, config, store, pairs, seed, device, label, steps=None):
    total = steps or config["steps_per_run"]
    model = matched_model(arm, width, config, seed).to(device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["initial_learning_rate"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total, eta_min=config["minimum_learning_rate"])
    history = 0 if arm == "current" else config["max_history"]
    feed = loader(store, pairs, config, seed, history, 0.0 if arm == "current" else config["history_dropout"])
    running, curve, started, timed = [], [], time.perf_counter(), None
    every = max(total//12, 1)
    for step, (images, days, present, targets, seeds) in enumerate(itertools.islice(feed, total), 1):
        images = decode(images, device)
        days, present, targets = (torch.from_numpy(x).to(device) for x in (days, present, targets))
        images, targets = augment(images, targets, seeds, config["augmentation"])
        optimizer.zero_grad(set_to_none=True)
        loss = dice_ce_loss(model(images, days, present), targets, config["cross_entropy_class_weights"])
        loss.backward()
        optimizer.step()
        scheduler.step()
        running.append(loss.detach())
        if step == max(total//4, 1):
            sync(device)
            timed = (step, time.perf_counter())
        if step % every == 0 or step == total:
            curve.append(float(torch.stack(running).mean()))
            running = []
            if not steps:
                log(event="step", run=label, step=step, of=total, train_loss=round(curve[-1], 4),
                    elapsed_s=round(time.perf_counter()-started))
                assert_storage()
    feed.close()
    sync(device)
    rate = (time.perf_counter()-timed[1])/max(total-timed[0], 1)  # skips warm-up
    return model.eval(), {"train_loss": curve, "steps": total, "train_seconds": time.perf_counter()-started, "seconds_per_step": rate,
                          "parameters": sum(p.numel() for p in model.parameters())}


def predict(model, store, geometry, patient, target, chain, max_history, device, batch, gaps=None):
    """Native-grid mask. Slices without MRI support stay background, as on Day 5."""
    if any(t >= target for t, _ in chain):
        raise ValueError("future or current visit in history")
    key, small = (patient, target), np.zeros((SHAPE[2], store.h, store.w), np.uint8)
    wanted, offset = store.index[key]["support_slices"], max_history-len(chain)
    with torch.inference_mode():
        for start in range(0, len(wanted), batch):
            zs = wanted[start:start+batch]
            images = np.zeros((len(zs), max_history+1, 12, store.h, store.w), np.uint8)
            days = np.zeros((len(zs), max_history), np.float32)
            present = np.zeros_like(days)
            for j, z in enumerate(zs):
                images[j, -1] = store.slab(key, z)
                for k, (t, gap) in enumerate(chain):
                    images[j, offset+k] = store.slab((patient, t), z)
                    days[j, offset+k] = gap if gaps is None else gaps
                    present[j, offset+k] = 1.0
            logits = model(decode(images, device), torch.from_numpy(days).to(device), torch.from_numpy(present).to(device))
            small[zs] = logits.argmax(1).to(torch.uint8).cpu().numpy()
    small[~store.support(key)] = 0
    return np.stack([geometry.restore(small[z]) for z in range(SHAPE[2])], axis=2)


def class_dice(pred, gt):
    out = {}
    for c in range(1, 5):
        p, g = pred == c, gt == c
        n = int(p.sum())+int(g.sum())
        out[str(c)] = 2*int((p & g).sum())/n if n else None
    return out


def present_dice(pred, gt):
    """Primary metric: classes absent from the reference are left out, whatever was predicted."""
    scores = class_dice(pred, gt)
    kept = [scores[str(c)] for c in range(1, 5) if np.any(gt == c)]
    return statistics.mean(kept) if kept else None


def score(model, arm, store, geometry, held, config, device, parameters, label):
    use = 0 if arm == "current" else config["max_history"]
    swapped, cases = shuffled_gaps(held), []
    run = lambda patient, t, chain, gaps=None: predict(model, store, geometry, patient, t, chain, use, device,
                                                       config["inference_batch_size"], gaps)
    for patient in sorted({p["patient"] for p in held}):
        rows = sorted((p for p in held if p["patient"] == patient), key=lambda p: p["current_timepoint"])
        done = {}  # each visit is segmented once, with only its own earlier scans
        for p in rows:
            prev, curr = p["previous_timepoint"], p["current_timepoint"]
            for t in (prev, curr):
                if t not in done:
                    done[t] = run(patient, t, history_of(patient, t, held, use))
            gt, _, affine = read_native_mask(patient, curr)
            previous_gt = read_native_mask(patient, prev)[0]
            case = evaluate_case(done[curr], gt, previous_gt, affine, patient, f"{prev}->{curr}", 0.0, parameters,
                                 previous_prediction=done[prev])
            chain = history_of(patient, curr, held, use)
            case.update(elapsed_days=p["elapsed_days"], present_dice=present_dice(done[curr], gt), history_visits=len(chain),
                        independent_change=change_metrics(done[curr], done[prev], gt, previous_gt, affine), interventions={})
            tests = {"history_removed": ([], None)} if use else {}
            if arm in USES_TIME:
                tests["gaps_shuffled"] = (chain, swapped[(patient, curr)])
            for name, (alternative, gaps) in tests.items():
                other = run(patient, curr, alternative, gaps)
                case["interventions"][name] = {"present_dice": present_dice(other, gt),
                                               "voxels_changed": int(np.count_nonzero(other != done[curr]))}
            cases.append(case)
    log(event="scored", run=label, pairs=len(cases))
    return cases


def stage_cache(config, pairs):
    keys = visit_keys(pairs)
    records = build_cache(keys, config, progress=lambda n, of: log(event="cache", visit=n, of=of) if n % 20 == 0 or n == of else None)
    outside = [r["brain_fraction_outside_crop"] for r in records.values()]
    lost = sum(r["tumour_voxels_outside_crop"] for r in records.values())
    size = sum(f.stat().st_size for f in Path("data/processed/day6_cache").iterdir())/2**30
    summary = {"visits": len(keys), "gib": round(size, 2), "worst_brain_fraction_outside_crop": max(outside),
               "visits_over_1_percent_outside": sum(v > .01 for v in outside), "tumour_voxels_outside_crop": lost,
               "tumour_voxels": sum(r["tumour_voxels"] for r in records.values()),
               "visits_without_tumour": sum(not r["tumour_voxels"] for r in records.values())}
    write_json(PRIVATE/"cache.json", summary)
    log(event="cache_complete", **summary, free_gib=round(shutil.disk_usage(".").free/2**30, 1))
    if lost > .001*summary["tumour_voxels"]:
        raise RuntimeError("over 0.1% of reference tumour voxels fall outside the crop; stop and review the window")


def stage_bench(config, store, geometry, pairs, device):
    """Width is chosen by time alone, before any Day 6 accuracy exists."""
    rule, hours, detail = config["width_rule"], {}, {}
    runs = config["folds"]*len(config["seeds"])
    some = sorted({p["patient"] for p in pairs})[:2]  # two, because shuffled gaps come from another patient
    sample = [p for p in pairs if p["patient"] in some]
    for width in (rule["preferred"], rule["fallback"]):
        total = 0.0
        for arm in config["arms"]:
            model, info = train(arm, width, config, store, pairs, 0, device, "bench", steps=60)
            started = time.perf_counter()
            score_cases = score(model, arm, store, geometry, sample, config, device, 0, f"bench {arm} width {width}")
            per_pair = (time.perf_counter()-started)/len(score_cases)
            total += runs*config["steps_per_run"]*info["seconds_per_step"]+len(config["seeds"])*len(pairs)*per_pair
            detail[f"{arm}/{width}"] = {"seconds_per_step": info["seconds_per_step"], "scoring_seconds_per_pair": per_pair, "parameters": info["parameters"]}
        hours[str(width)] = total/3600
        if total/3600 <= rule["maximum_hours"]:
            break
    width = next((w for w in (rule["preferred"], rule["fallback"]) if hours.get(str(w), 1e9) <= rule["maximum_hours"]), rule["fallback"])
    write_json(PRIVATE/"plan.json", {"base_width": width, "estimated_hours": hours, "rule": rule, "detail": detail, "device": device})
    log(event="plan", base_width=width, estimated_hours=hours, detail=detail)


def stage_train(config, store, geometry, split, pairs, device):
    width = json.loads((PRIVATE/"plan.json").read_text())["base_width"]
    order = [(seed, fold, arm) for seed in config["seeds"] for fold in range(config["folds"]) for arm in config["arms"]]
    durations, left = [], len(order)
    for seed, fold, arm in order:
        label = f"{arm}/fold{fold}/seed{seed}"
        path = PRIVATE/"runs"/f"{arm}_fold{fold}_seed{seed}.json"
        sig = signature(config, [arm, fold, seed, width])
        if path.exists() and json.loads(path.read_text())["signature"] == sig:
            left -= 1
            continue
        started, held = time.perf_counter(), set(split["folds"][fold])
        fit_pairs = [p for p in pairs if p["patient"] not in held]
        held_pairs = [p for p in pairs if p["patient"] in held]
        weights = CHECKPOINTS/f"{arm}_fold{fold}_seed{seed}.pt"
        state = torch.load(weights, map_location=device, weights_only=True) if weights.exists() else None
        if state and state["signature"] == sig:
            model = build(arm, {"base_width": width, "temporal": config["temporal"]}).to(device).eval()
            model.load_state_dict(state["model"])
            info = json.loads(state["info"])
        else:
            model, info = train(arm, width, config, store, fit_pairs, seed, device, label)
            atomic_save(weights, {"model": model.state_dict(), "signature": sig, "info": json.dumps(info)})
        cases = score(model, arm, store, geometry, held_pairs, config, device, info["parameters"], label)
        write_json(path, {"signature": sig, "arm": arm, "fold": fold, "seed": seed, "base_width": width, "device": device,
                          "fit_pairs": len(fit_pairs), **info, "cases": cases})
        durations.append(time.perf_counter()-started)
        left -= 1
        log(event="run_complete", run=label, minutes=round(durations[-1]/60, 1), runs_left=left,
            hours_left=round(left*statistics.mean(durations)/3600, 1))
    log(event="all_runs_complete", runs=len(order))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", required=True, choices=("prepare", "cache", "bench", "train"))
    parser.add_argument("--config", type=Path, default=CONFIG)
    args = parser.parse_args()
    assert_storage()
    config = json.loads(args.config.read_text())
    if args.stage == "prepare":
        log(event="cohort", **prepare(config))
        return
    split, pairs = load_development()
    if args.stage == "cache":
        stage_cache(config, pairs)
        return
    c = config["crop"]
    geometry, device = Geometry("crop", c["height"], c["width"], c["top"], c["left"]), device_name()
    store = SliceStore(visit_keys(pairs), c)
    log(event="start", stage=args.stage, device=device, pairs=len(pairs))
    if args.stage == "bench":
        stage_bench(config, store, geometry, pairs, device)
    else:
        stage_train(config, store, geometry, split, pairs, device)


if __name__ == "__main__":
    main()
