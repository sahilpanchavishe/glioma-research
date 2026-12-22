"""Day 6 locked test: final models on all development patients, scored once on the lockbox.

  python src/day6_lockbox.py --stage cache   # add lockbox visits to the slice cache
  python src/day6_lockbox.py --stage train   # 3 arms x 3 seeds, restartable
  python src/day6_lockbox.py --stage report  # reports/day6_lockbox.md (no torch needed)

Rules are in configs/day6_lockbox.json and were committed before this ran.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import day6_report as rep
from day6_data import PRIVATE, build_cache, visit_keys, write_json

LOCK_CONFIG = Path("configs/day6_lockbox.json")
OUT = PRIVATE/"lockbox"


def pairs_of():
    split = json.loads((PRIVATE/"split.json").read_text())
    pairs = json.loads((PRIVATE/"pairs.json").read_text())
    lock, dev = set(split["lockbox"]), {p for f in split["folds"] for p in f}
    if lock & dev:
        raise ValueError("lockbox overlaps development")
    timed = [p for p in pairs if p["time_eligible"]]
    return [p for p in timed if p["patient"] in dev], [p for p in timed if p["patient"] in lock]


def stage_cache(config, lock_pairs):
    records = build_cache(visit_keys(lock_pairs), config)
    lost = sum(r["tumour_voxels_outside_crop"] for r in records.values())
    total = sum(r["tumour_voxels"] for r in records.values())
    write_json(OUT/"cache.json", {"visits": len(records), "tumour_voxels_outside_crop": lost, "tumour_voxels": total,
                                  "worst_brain_fraction_outside_crop": max(r["brain_fraction_outside_crop"] for r in records.values())})
    print(json.dumps({"event": "lockbox_cache", "visits": len(records), "tumour_voxels_outside_crop": lost}), flush=True)
    if lost > .001*total:
        raise RuntimeError("over 0.1% of lockbox tumour voxels fall outside the crop")


def stage_train(config, lock, dev_pairs, lock_pairs):
    import torch
    from day3_data import assert_storage
    from day4_train import atomic_save
    from day5_data import Geometry
    from day5_models import build
    from day6_data import SliceStore
    from day6_run import device_name, log, score, signature, train
    width = json.loads((PRIVATE/"plan.json").read_text())["base_width"]
    c, device = config["crop"], device_name()
    geometry = Geometry("crop", c["height"], c["width"], c["top"], c["left"])
    store = SliceStore(visit_keys(dev_pairs+lock_pairs), c)
    lock_hash = hashlib.sha256(LOCK_CONFIG.read_bytes()).hexdigest()
    log(event="lockbox_start", device=device, width=width, development_pairs=len(dev_pairs), lockbox_pairs=len(lock_pairs))
    order = [(s, a) for s in lock["seeds"] for a in lock["arms"]]
    for n, (seed, arm) in enumerate(order, 1):
        path = OUT/f"{arm}_seed{seed}.json"
        sig = signature(config, ["lockbox", arm, seed, width, lock_hash])
        if path.exists() and json.loads(path.read_text())["signature"] == sig:
            continue
        assert_storage()
        started, label = time.perf_counter(), f"final {arm}/seed{seed}"
        weights = Path("checkpoints/day6")/f"final_{arm}_seed{seed}.pt"
        state = torch.load(weights, map_location=device, weights_only=True) if weights.exists() else None
        if state and state["signature"] == sig:
            model = build(arm, {"base_width": width, "temporal": config["temporal"]}).to(device).eval()
            model.load_state_dict(state["model"])
            info = json.loads(state["info"])
        else:
            model, info = train(arm, width, config, store, dev_pairs, seed, device, label)
            atomic_save(weights, {"model": model.state_dict(), "signature": sig, "info": json.dumps(info)})
        cases = score(model, arm, store, geometry, lock_pairs, config, device, info["parameters"], label)
        write_json(path, {"signature": sig, "arm": arm, "seed": seed, "base_width": width, "device": device,
                          "fit_pairs": len(dev_pairs), **info, "cases": cases})
        log(event="run_complete", run=label, minutes=round((time.perf_counter()-started)/60, 1), runs_left=len(order)-n)
    log(event="lockbox_runs_complete")


def stage_report(lock):
    runs = {a: {} for a in lock["arms"]}
    for arm in lock["arms"]:
        for seed in lock["seeds"]:
            path = OUT/f"{arm}_seed{seed}.json"
            if not path.exists():
                raise SystemExit(f"missing {path.name}; finish --stage train first")
            row = json.loads(path.read_text())
            runs[arm][seed] = {"cases": row["cases"], "info": [row]}
    settings = {"analysis": {"bootstrap_samples": lock["bootstrap_samples"], "bootstrap_seed": lock["bootstrap_seed"]}}
    primary = lambda case: case["present_dice"]
    scores = {a: rep.per_patient(runs, a, primary) for a in lock["arms"]}
    change = lambda case: case["volume_change_mae_independent_cm3"]
    first = runs[lock["arms"][0]][lock["seeds"][0]]["cases"]
    margin = lock["practical_margin"]
    lines = ["# Day 6 locked test", "",
             f"Final models trained once per seed on all development patients, then scored once on {len({c['patient'] for c in first})} "
             f"lockbox patients ({len(first)} timed scan pairs) never used in any earlier step. Rules in `configs/day6_lockbox.json`, "
             "committed before the lockbox was opened.", "",
             "| Arm | Present-class Dice | ET Dice | ET HD95 mm | Volume-change MAE cm³ |", "|---|---:|---:|---:|---:|"]
    avg = lambda arm, value: rep.mean(rep.per_patient(runs, arm, value).values())
    et = lambda case: case["classes"]["3"]["dice"] if case["classes"]["3"]["true_volume_cm3"] > 0 else None
    for arm in lock["arms"]:
        lines.append(f"| {arm} | {rep.f(rep.mean(scores[arm].values()))} | {rep.f(avg(arm, et))} | "
                     f"{rep.f(avg(arm, lambda c: c['classes']['3']['hd95_mm']), 1)} | {rep.f(avg(arm, change), 2)} |")
    lines += ["", "| Comparison | Interval | n | Mean difference | 95% interval | Better |", "|---|---|---:|---:|---:|---:|"]
    verdicts = []
    for a, b in lock["comparisons"]:
        patients = rep.paired(scores[a], scores[b], settings)
        seeds = rep.across_runs(runs, a, b, primary)
        lines += [rep.row(f"{a} − {b} | patients", patients), rep.row(f"{a} − {b} | seeds", seeds)]
        verdicts.append(f"- {a} − {b}: **{rep.verdict(rep.widest(patients, seeds), margin)}**.")
    lines += ["", *verdicts, "", "| Arm and change | n | Mean difference | 95% interval | Patients better |", "|---|---:|---:|---:|---:|"]
    for arm in lock["arms"]:
        for name in runs[arm][lock["seeds"][0]]["cases"][0]["interventions"]:
            altered = rep.per_patient(runs, arm, lambda c: c["interventions"][name]["present_dice"])
            lines.append(rep.row(f"{arm}, {name}", rep.paired(altered, scores[arm], settings)))
    lines += ["", "| Volume change | n | Mean difference cm³ | 95% interval | Patients with larger error |", "|---|---:|---:|---:|---:|"]
    lines += [rep.row(f"{a} − {b}", rep.paired(rep.per_patient(runs, a, change), rep.per_patient(runs, b, change), settings), 2)
              for a, b in lock["comparisons"]]
    lines += ["", f"With {len(scores[lock['arms'][0]])} patients this test can confirm or contradict cross-validation but has less power. "
              f"{lock['if_results_disagree_with_cross_validation'].capitalize()}.", ""]
    Path("reports/day6_lockbox.md").write_text("\n".join(lines))
    print("reports/day6_lockbox.md")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", required=True, choices=("cache", "train", "report"))
    parser.add_argument("--config", type=Path, default=Path("configs/day6_cv.json"))
    args = parser.parse_args()
    config, lock = json.loads(args.config.read_text()), json.loads(LOCK_CONFIG.read_text())
    dev_pairs, lock_pairs = pairs_of()
    if args.stage == "cache":
        stage_cache(config, lock_pairs)
    elif args.stage == "train":
        stage_train(config, lock, dev_pairs, lock_pairs)
    else:
        stage_report(lock)


if __name__ == "__main__":
    main()
