"""Day 5: collapse diagnosis on training patients, then matched temporal arms.

  python src/day5_run.py --stage check      # crop coverage and resolution ceiling
  python src/day5_run.py --stage diagnose   # inner fold of the 17 training patients
  python src/day5_run.py --stage temporal   # five arms x seeds, scored on 4 validation patients

Finished runs are skipped on restart. Held-out test patients are filtered out by
load_frozen_partitions before any image path exists.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import resource
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch

from day3_data import SHAPE, assert_storage, load_frozen_partitions, native_to_ras, read_native_mask
from day3_evaluation import LABELS, dice_binary, evaluate_case
from day4_evaluate import change_metrics
from day4_loss import dice_ce_loss
from day4_train import atomic_save, seed_all
from day5_data import (Bank, Geometry, _rng, augment_visits, collate, crop_window, epoch_batches,
                       history_of, inner_split, load_visit, shuffled_gaps, slab, visit_keys)
from day5_models import USES_TIME, build

CONFIG = Path("configs/day5_temporal.json")
PRIVATE = Path("reports/day5_private")
CHECKPOINTS = Path("checkpoints/day5")
CODE = ("day5_data.py", "day5_models.py", "day5_run.py", "day4_loss.py", "preprocessing.py")


def device_name():
    return "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"


def log(**row):
    print(json.dumps(row), flush=True)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2)+"\n")
    temp.replace(path)


def signature(config, extra):
    code = {n: hashlib.sha256((Path(__file__).parent/n).read_bytes()).hexdigest() for n in CODE}
    data = {n: hashlib.sha256(Path(f"reports/day2_private/{n}").read_bytes()).hexdigest() for n in ("splits.json", "pairs.json")}
    return hashlib.sha256(json.dumps([config, extra, code, data], sort_keys=True).encode()).hexdigest()


def mean(values):
    values = [v for v in values if v is not None]
    return statistics.mean(values) if values else None


def peak_rss_mib():
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return value/2**20 if sys.platform == "darwin" else value/2**10


def by_patient(cases, value):
    groups = {}
    for case in cases:
        groups.setdefault(case["patient"], []).append(value(case))
    return {k: mean(v) for k, v in groups.items()}


# ---------------------------------------------------------------- stage: check
def stage_check(config, train_pairs):
    """MRI coverage of the crop, and the best Dice each geometry could ever reach."""
    keys = visit_keys(train_pairs)
    union, supports = np.zeros((SHAPE[1], SHAPE[0]), dtype=bool), {}
    whole = Geometry("crop", SHAPE[1], SHAPE[0])
    for n, key in enumerate(keys):
        image = load_visit(*key, whole, need_mask=False)["image"]
        supports[key] = np.any(image != 0, axis=1).sum(0)
        union |= supports[key] > 0
        log(event="check_support", visit=n+1, of=len(keys))
    top, left = crop_window(union, config["crop_height_ap"], config["crop_width_lr"])
    geometry = Geometry("crop", config["crop_height_ap"], config["crop_width_lr"], top, left)
    outside = []
    for count in supports.values():
        inside = count[top:top+geometry.height, left:left+geometry.width].sum()
        outside.append(1-float(inside/count.sum()))
    ceilings = {"resize128": {c: [] for c in LABELS}, "crop": {c: [] for c in LABELS}}
    changed = {"resize128": 0, "crop": 0}
    currents = sorted({(p["patient"], p["current_timepoint"]) for p in train_pairs})
    for key in currents:
        mask = read_native_mask(*key)[0]
        for name, g in (("resize128", Geometry("resize128")), ("crop", geometry)):
            back = np.stack([g.restore(g.plane(mask[:, :, z], mask=True)) for z in range(SHAPE[2])], axis=2)
            changed[name] += int(np.count_nonzero(back != mask))
            for c in LABELS:
                value, status = dice_binary(back == c, mask == c)
                if status != "both_absent":
                    ceilings[name][c].append(value)
    result = {"geometry": geometry.describe(), "training_visits": len(keys), "training_masks": len(currents),
              "max_brain_fraction_outside_crop": max(outside), "visits_with_any_brain_outside": sum(v > 0 for v in outside),
              "roundtrip_changed_voxels": changed,
              "roundtrip_dice_ceiling": {n: {str(c): {"mean": mean(v), "min": min(v, default=None), "n": len(v)} for c, v in d.items()}
                                         for n, d in ceilings.items()}}
    write_json(PRIVATE/"check.json", result)
    log(event="check_complete", **result)
    if max(outside) > 0.01:
        raise RuntimeError("more than 1% of a training brain falls outside the crop; enlarge crop_* in the config")


def crop_geometry():
    path = PRIVATE/"check.json"
    if not path.exists():
        raise FileNotFoundError("run --stage check first")
    g = json.loads(path.read_text())["geometry"]
    return Geometry(g["kind"], g["height"], g["width"], g["top"], g["left"])


# -------------------------------------------------------------- shared training
def train(arm, config, bank, pairs, recipe, epochs, seed, max_history, dropout, device, label):
    seed_all(seed)
    model = build(arm, config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["initial_learning_rate"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=config["minimum_learning_rate"])
    histories = [history_of(p["patient"], p["current_timepoint"], pairs, max_history) for p in pairs]
    losses, empty_steps, started = [], 0, time.perf_counter()
    for epoch in range(epochs):
        model.train()
        assert_storage()
        total, count = 0.0, 0
        for step, batch in enumerate(epoch_batches(bank, pairs, recipe, config, seed, epoch)):
            rng = _rng("aug", seed, epoch, step)
            drop = [rng.random() < dropout for _ in batch]
            images, days, present, targets = collate(bank, pairs, batch, histories, max_history, drop)
            empty_steps += int(not bool((targets > 0).any()))
            images, days, present, targets = (x.to(device) for x in (images, days, present, targets))
            images, targets = augment_visits(images, targets, [rng.getrandbits(40) for _ in batch], config["augmentation"])
            optimizer.zero_grad(set_to_none=True)
            loss = dice_ce_loss(model(images, days, present), targets, config["cross_entropy_class_weights"])
            loss.backward()
            optimizer.step()
            total += float(loss.item())*len(batch)
            count += len(batch)
        scheduler.step()
        losses.append(total/count)
        log(event="epoch", run=label, epoch=epoch+1, of=epochs, train_loss=round(losses[-1], 4),
            elapsed_s=round(time.perf_counter()-started, 1))
    return model, {"train_loss": losses, "steps_without_tumour": empty_steps, "steps_per_epoch": step+1,
                   "train_seconds": time.perf_counter()-started,
                   "parameters": sum(p.numel() for p in model.parameters() if p.requires_grad)}


def predict(model, visits, geometry, target, chain, max_history, device, batch_size=4, gap_override=None):
    """Full native-grid mask. chain = [(earlier timepoint, days), ...], oldest first."""
    if any(t >= target for t, _ in chain):
        raise ValueError("future or current visit in history")
    out = np.zeros(SHAPE, dtype=np.uint8)
    model.eval()
    offset = max_history-len(chain)
    with torch.inference_mode():
        # Slices without MRI support are zeroed below, so they need no forward pass.
        wanted = [int(z) for z in np.flatnonzero(visits[target]["support"].any(axis=(0, 1)))]
        for start in range(0, len(wanted), batch_size):
            zs = wanted[start:start+batch_size]
            images = np.zeros((len(zs), max_history+1, 12, geometry.height, geometry.width), dtype=np.float32)
            days = np.zeros((len(zs), max_history), dtype=np.float32)
            present = np.zeros_like(days)
            for j, z in enumerate(zs):
                images[j, -1] = slab(visits[target], z)
                for k, (t, gap) in enumerate(chain):
                    images[j, offset+k] = slab(visits[t], z)
                    days[j, offset+k] = gap if gap_override is None else gap_override[k]
                    present[j, offset+k] = 1.0
            logits = model(*(torch.from_numpy(x).to(device) for x in (images, days, present)))
            for j, small in enumerate(logits.argmax(1).cpu().numpy()):
                out[:, :, zs[j]] = geometry.restore(small.astype(np.uint8))
    out[~visits[target]["support"]] = 0
    return out


def patient_visits(patient, pairs, geometry, config):
    keys = visit_keys([p for p in pairs if p["patient"] == patient])
    return {t: load_visit(patient, t, geometry, need_mask=False,
                          support_dilation=config["inference_brain_support_dilation_voxels"]) for _, t in keys}


# ------------------------------------------------------------- stage: diagnose
def stage_diagnose(config, train_pairs, device):
    d = config["diagnosis"]
    fit, held = inner_split(train_pairs, d["inner_validation_patients"], d["inner_split_seed"])
    log(event="inner_split", fit_pairs=len(fit), held_pairs=len(held), held_patients=d["inner_validation_patients"])
    for kind in ("resize128", "crop"):
        recipes = {n: r for n, r in d["recipes"].items() if r["geometry"] == kind}
        todo = []
        for name, recipe in recipes.items():
            for seed in config["seeds"]:
                path = PRIVATE/"diagnose"/f"{name}_seed{seed}.json"
                sig = signature(config, ["diagnose", name, seed])
                if not (path.exists() and json.loads(path.read_text())["signature"] == sig):
                    todo.append((name, recipe, seed, path, sig))
        if not todo:
            continue
        geometry = Geometry("resize128") if kind == "resize128" else crop_geometry()
        bank = Bank(sorted({(p["patient"], p["current_timepoint"]) for p in fit}), geometry, config["ram_bank_limit_mib"],
                    progress=lambda n, of: log(event="bank", geometry=kind, visit=n, of=of))
        for name, recipe, seed, path, sig in todo:
            model, info = train("b1_day4", config, bank, fit, recipe, d["epochs"], seed, 0, 0.0, device, f"{name}/{seed}")
            cases, voxels = [], np.zeros(5, dtype=np.int64)
            for patient in sorted({p["patient"] for p in held}):
                visits = patient_visits(patient, held, geometry, config)
                for p in (p for p in held if p["patient"] == patient):
                    pred = predict(model, visits, geometry, p["current_timepoint"], [], 0, device)
                    gt = read_native_mask(patient, p["current_timepoint"])[0]
                    voxels += np.bincount(pred.ravel(), minlength=5)
                    free = ~np.any(gt > 0, axis=(0, 1))
                    cases.append({"patient": patient, "current_timepoint": p["current_timepoint"],
                                  "dice": {str(c): dice_binary(pred == c, gt == c)[0] for c in LABELS},
                                  "false_positive_voxels_on_tumour_free_slices": int(np.count_nonzero(pred[:, :, free]))})
            result = {"signature": sig, "recipe": name, "seed": seed, "device": device, **info, "cases": cases,
                      "predicted_voxels": voxels.tolist(), "classes_never_predicted": [c for c in LABELS if voxels[c] == 0],
                      "macro_dice": mean(by_patient(cases, lambda c: mean(c["dice"].values())).values()),
                      "class_dice": {str(k): mean(by_patient(cases, lambda c: c["dice"][str(k)]).values()) for k in LABELS}}
            write_json(path, result)
            log(event="run_complete", run=f"{name}/{seed}", macro_dice=result["macro_dice"], class_dice=result["class_dice"],
                never_predicted=result["classes_never_predicted"])
        del bank
    write_json(PRIVATE/"recipe.json", choose_recipe(config))
    log(event="recipe_chosen", **json.loads((PRIVATE/"recipe.json").read_text()))


def choose_recipe(config):
    scores = {}
    for name in config["diagnosis"]["recipes"]:
        rows = [json.loads((PRIVATE/"diagnose"/f"{name}_seed{s}.json").read_text()) for s in config["seeds"]]
        scores[name] = mean(r["macro_dice"] for r in rows)
    best = max(scores, key=lambda n: scores[n])
    return {"chosen": best, "inner_fold_seed_mean_macro_dice": scores, "rule": config["diagnosis"]["selection_rule"]}


# ------------------------------------------------------------- stage: temporal
def stage_temporal(config, train_pairs, val_pairs, device):
    t = config["temporal"]
    name = json.loads((PRIVATE/"recipe.json").read_text())["chosen"]
    recipe = config["diagnosis"]["recipes"][name]
    geometry = crop_geometry() if recipe["geometry"] == "crop" else Geometry("resize128")
    todo = []
    for seed in config["seeds"]:  # one full set of arms per seed, so a partial night is still a fair comparison
        for arm in t["arms"]:
            path = PRIVATE/"temporal"/f"{arm}_seed{seed}.json"
            sig = signature(config, ["temporal", arm, seed, name, geometry.describe()])
            if not (path.exists() and json.loads(path.read_text())["signature"] == sig):
                todo.append((arm, seed, path, sig))
    if not todo:
        log(event="temporal_already_complete")
        return
    median_gap = statistics.median(float(p["elapsed_days"]) for p in train_pairs)
    swapped = shuffled_gaps(val_pairs)
    bank = Bank(visit_keys(train_pairs), geometry, config["ram_bank_limit_mib"],
                progress=lambda n, of: log(event="bank", visit=n, of=of))
    log(event="bank_ready", mib=round(bank.nbytes/2**20), recipe=name, runs=len(todo), median_training_gap_days=median_gap)
    for arm, seed, path, sig in todo:
        model, info = train(arm, config, bank, train_pairs, recipe, t["epochs"], seed,
                            0 if arm == "current" else t["max_history"], 0.0 if arm == "current" else t["history_dropout"], device, f"{arm}/{seed}")
        parameters, cases = info["parameters"], []
        for patient in sorted({p["patient"] for p in val_pairs}):
            visits = patient_visits(patient, val_pairs, geometry, config)
            for p in (p for p in val_pairs if p["patient"] == patient):
                cases.append(score_pair(model, arm, p, val_pairs, visits, geometry, t["max_history"], device,
                                        parameters, median_gap, swapped))
        result = {"signature": sig, "arm": arm, "seed": seed, "recipe": name, "device": device, **info, "cases": cases,
                  "median_training_gap_days": median_gap, "peak_process_rss_mib": peak_rss_mib()}
        if arm == "dt_convgru":
            grid = [0., 7., 30., 90., 180., 365.]
            with torch.no_grad():
                keep = model.decay(torch.tensor(grid, device=device)).cpu().numpy()
            result["memory_retention"] = {str(int(g)): {"mean": float(r.mean()), "min": float(r.min()), "max": float(r.max())}
                                          for g, r in zip(grid, keep)}
        atomic_save(CHECKPOINTS/f"{arm}_seed{seed}.pt", {"model": model.state_dict(), "signature": sig, "arm": arm})
        write_json(path, result)
        log(event="run_complete", run=f"{arm}/{seed}",
            macro_dice=mean(by_patient(cases, lambda c: c["macro_foreground_dice"]).values()),
            independent_change_mae=mean(by_patient(cases, lambda c: c["volume_change_mae_independent_cm3"]).values()))


def score_pair(model, arm, p, pairs, visits, geometry, max_history, device, parameters, median_gap, swapped):
    patient, prev, curr = p["patient"], p["previous_timepoint"], p["current_timepoint"]
    use = 0 if arm == "current" else 1 if arm == "early" else max_history
    chain, prev_chain = history_of(patient, curr, pairs, use), history_of(patient, prev, pairs, use)
    gt, _, affine = read_native_mask(patient, curr)
    previous_gt = read_native_mask(patient, prev)[0]
    started = time.perf_counter()
    pred = predict(model, visits, geometry, curr, chain, max_history, device)
    seconds = time.perf_counter()-started
    previous_pred = predict(model, visits, geometry, prev, prev_chain, max_history, device)
    case = evaluate_case(pred, gt, previous_gt, affine, patient, f"{prev}->{curr}", seconds, parameters,
                         previous_prediction=previous_pred)
    case.update(elapsed_days=p["elapsed_days"], history_visits=len(chain), previous_history_visits=len(prev_chain),
                independent_change=change_metrics(pred, previous_pred, gt, previous_gt, affine), interventions={})
    tests = {}
    if arm != "current":
        tests["history_removed"] = ([], None)
    if arm in USES_TIME:
        tests["gaps_shuffled"] = (chain, [swapped[(patient, curr)]]*len(chain))
        tests["gaps_constant"] = (chain, [median_gap]*len(chain))
    for test, (c, override) in tests.items():
        alt = predict(model, visits, geometry, curr, c, max_history, device, gap_override=override)
        case["interventions"][test] = {
            "macro_foreground_dice": mean(dice_binary(alt == k, gt == k)[0] for k in LABELS),
            "voxels_changed": int(np.count_nonzero(alt != pred))}
    return case


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", choices=("check", "diagnose", "temporal", "all"), default="all")
    parser.add_argument("--config", type=Path, default=CONFIG)
    args = parser.parse_args()
    assert_storage()
    config = json.loads(args.config.read_text())
    _, selected = load_frozen_partitions()
    device = device_name()
    log(event="start", stage=args.stage, device=device, torch=torch.__version__)
    if args.stage in ("check", "all"):
        stage_check(config, selected["train"])
    if args.stage in ("diagnose", "all"):
        stage_diagnose(config, selected["train"], device)
    if args.stage in ("temporal", "all"):
        stage_temporal(config, selected["train"], selected["validation"], device)


if __name__ == "__main__":
    main()
