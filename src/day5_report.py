"""Write the aggregate Day 5 report from finished runs. Contains no patient identifiers."""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from day5_run import CONFIG, PRIVATE, by_patient, mean

NAMES = {"1": "NETC", "2": "SNFH", "3": "ET", "4": "RC"}


def f(x, n=3):
    return "—" if x is None else f"{x:.{n}f}"


def spread(values, n=3):
    values = [v for v in values if v is not None]
    if not values:
        return "—"
    return f(statistics.mean(values), n)+(f" ± {statistics.stdev(values):.{n}f}" if len(values) > 1 else "")


def patient_mean(run, value):
    return mean(by_patient(run["cases"], value).values())


def class_mean(run):
    """Mean over the four classes of patient-mean Dice; each class counts once.

    macro_foreground_dice averages within a scan and skips classes absent from both
    masks, so one stray voxel of an absent class costs a full zero and a model that
    never predicts rare classes scores higher. This summary dilutes that reward.
    """
    if "class_dice" in run:
        return mean(run["class_dice"].values())
    return mean(patient_mean(run, lambda c: c["classes"][k]["dice"]) for k in NAMES)


def load(folder, names, seeds):
    out = {}
    for name in names:
        paths = [PRIVATE/folder/f"{name}_seed{s}.json" for s in seeds]
        out[name] = [json.loads(p.read_text()) for p in paths if p.exists()]
    return out


def check_section():
    path = PRIVATE/"check.json"
    if not path.exists():
        return ["Not run."]
    c = json.loads(path.read_text())
    g = c["geometry"]
    lines = [f"Fixed {g['height']} × {g['width']} native-pixel window (top {g['top']}, left {g['left']}), placed from training MRI support only. "
             f"Largest share of any training brain outside it: {100*c['max_brain_fraction_outside_crop']:.3f}%. "
             f"Voxels changed by a ground-truth round trip over {c['training_masks']} training masks: "
             f"{c['roundtrip_changed_voxels']['resize128']:,} (128 × 128 resize) vs {c['roundtrip_changed_voxels']['crop']:,} (crop).", "",
             "Best Dice a perfect model could reach after the round trip:", "",
             "| Class | 128 resize mean | 128 resize worst case | Crop mean | Crop worst case | Masks |", "|---|---:|---:|---:|---:|---:|"]
    a, b = c["roundtrip_dice_ceiling"]["resize128"], c["roundtrip_dice_ceiling"]["crop"]
    return lines+[f"| {NAMES[k]} | {f(a[k]['mean'])} | {f(a[k]['min'])} | {f(b[k]['mean'])} | {f(b[k]['min'])} | {a[k]['n']} |" for k in NAMES]


def diagnose_section(config):
    runs = load("diagnose", config["diagnosis"]["recipes"], config["seeds"])
    if not any(runs.values()):
        return ["Not run."]
    lines = ["Exact Day 4 B1 network. Trained on 13 and scored on 4 of the 17 training patients. Mean ± SD over seeds, final epoch.", "",
             "| Recipe | Seeds | Tumour-free steps | Macro Dice | Class-mean Dice | NETC | SNFH | ET | RC | Seeds with a class never predicted | FP voxels on tumour-free slices |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, rows in runs.items():
        if not rows:
            continue
        total = rows[0]["steps_per_epoch"]*len(rows[0]["train_loss"])
        lines.append(f"| {name} | {len(rows)} | {100*rows[0]['steps_without_tumour']/total:.0f}% | {spread([r['macro_dice'] for r in rows])} | {spread([class_mean(r) for r in rows])} | "
                     + " | ".join(spread([r["class_dice"][k] for r in rows]) for k in NAMES)
                     + f" | {sum(bool(r['classes_never_predicted']) for r in rows)}/{len(rows)} | "
                     + f"{statistics.mean(sum(c['false_positive_voxels_on_tumour_free_slices'] for c in r['cases']) for r in rows):,.0f} |")
    path = PRIVATE/"recipe.json"
    if path.exists():
        lines += ["", f"Recipe chosen by the rule fixed in the config: **{json.loads(path.read_text())['chosen']}**."]
    return lines


def temporal_section(config):
    runs = load("temporal", config["temporal"]["arms"], config["seeds"])
    if not any(runs.values()):
        return ["Not run."]
    lines = ["Final-epoch weights, so validation patients chose nothing here. Patient-balanced; mean ± SD over seeds. "
             "Independent change = both visits predicted by the model.", "",
             "| Arm | Seeds | Parameters | Macro Dice | Class-mean Dice | NETC Dice | SNFH Dice | RC Dice | ET Dice | Volume-change MAE, independent cm³ | Sum of compartment-change MAE cm³ |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    macro = lambda c: c["macro_foreground_dice"]
    change = lambda c: c["volume_change_mae_independent_cm3"]
    parts = lambda c: sum(v["absolute_error_cm3"] for v in c["independent_change"]["compartments"].values())
    for arm, rows in runs.items():
        if rows:
            lines.append(f"| {arm} | {len(rows)} | {rows[0]['parameters']:,} | {spread([patient_mean(r, macro) for r in rows])} | {spread([class_mean(r) for r in rows])} | "
                         + "".join(f"{spread([patient_mean(r, lambda c: c['classes'][k]['dice']) for r in rows])} | " for k in ("1", "2", "4"))+
                         f"{spread([patient_mean(r, lambda c: c['enhancing_tissue_dice']) for r in rows])} | "
                         f"{spread([patient_mean(r, change) for r in rows], 2)} | {spread([patient_mean(r, parts) for r in rows], 2)} |")
    lines += ["", "Macro Dice skips classes absent from both masks, so it rewards never predicting a rare class; read it beside class-mean Dice.", "",
              "The compartment sum cannot be flattered by errors that cancel, which is what made Day 4's B1 total look good.", "",
              "### Paired differences, same seed and same patients", "",
              "| Comparison | Question | Δ macro Dice per seed | Δ class-mean Dice per seed | Patients better (seed-averaged) | Δ change MAE per seed cm³ |", "|---|---|---|---|---:|---|"]
    questions = [("convgru", "current", "Does history help?"), ("early", "current", "Does early fusion help?"),
                 ("convgru_dt_input", "convgru", "Does knowing the gap help?"), ("dt_convgru", "convgru", "Does decay help?"),
                 ("dt_convgru", "convgru_dt_input", "Is decay better than a plain time input?")]
    for a, b, question in questions:
        pairs = [(x, y) for x in runs.get(a, []) for y in runs.get(b, []) if x["seed"] == y["seed"]]
        if not pairs:
            continue
        gains = {}
        for x, y in pairs:
            px, py = by_patient(x["cases"], macro), by_patient(y["cases"], macro)
            for k in px:
                gains.setdefault(k, []).append(px[k]-py[k])
        lines.append(f"| {a} − {b} | {question} | {', '.join(f'{patient_mean(x, macro)-patient_mean(y, macro):+.3f}' for x, y in pairs)} | "
                     f"{', '.join(f'{class_mean(x)-class_mean(y):+.3f}' for x, y in pairs)} | "
                     f"{sum(mean(v) > 0 for v in gains.values())}/{len(gains)} | "
                     f"{', '.join(f'{patient_mean(x, change)-patient_mean(y, change):+.2f}' for x, y in pairs)} |")
    lines += ["", "### Does the trained model use history and real gaps?", "",
              "Same weights, altered input at inference. No change means the input is being ignored.", "",
              "| Arm | Intervention | Macro Dice change, mean ± SD over seeds | Mean voxels changed per scan |", "|---|---|---:|---:|"]
    for arm, rows in runs.items():
        for test in (rows[0]["cases"][0]["interventions"] if rows else []):
            delta = [patient_mean(r, lambda c: c["interventions"][test]["macro_foreground_dice"])-patient_mean(r, macro) for r in rows]
            voxels = mean(c["interventions"][test]["voxels_changed"] for r in rows for c in r["cases"])
            lines.append(f"| {arm} | {test} | {spread(delta)} | {voxels:,.0f} |")
    kept = [r["memory_retention"] for r in runs.get("dt_convgru", [])]
    if kept:
        lines += ["", "Learned memory retention of dt_convgru (channel mean, averaged over seeds): "
                  + ", ".join(f"{d} d {statistics.mean(k[d]['mean'] for k in kept):.2f}" for d in kept[0])+"."]
    hours = sum(r["train_seconds"] for rows in runs.values() for r in rows)/3600
    return lines+["", f"Training time {hours:.2f} h on {', '.join(sorted({r['device'] for rows in runs.values() for r in rows}))}; "
                  f"peak process RSS {max(r['peak_process_rss_mib'] for rows in runs.values() for r in rows):,.0f} MiB."]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--output", type=Path, default=Path("reports/day5_temporal.md"))
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    text = ["# Day 5: B1 collapse diagnosis and matched temporal arms", "",
            "Generated by `src/day5_report.py` from completed runs only. Held-out test scans were not read. "
            "Four validation patients cannot rank models or support a significance test; read the tables as development evidence.", "",
            "## Resolution check (training patients only)", "", *check_section(), "",
            "## B1 collapse diagnosis (training patients only)", "",
            "Day 4 drew four tumour slices then four tumour-free slices per pair and batched them in that order at size 2, so half of its "
            "optimiser steps held no tumour, and it reused the same 272 slices every epoch. R1 mixes each batch, R2 also redraws slices "
            "each epoch, R3 also keeps native resolution. Each step adds one change.", "", *diagnose_section(config), "",
            "## Temporal arms", "", *temporal_section(config), ""]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(text))
    print(args.output)


if __name__ == "__main__":
    main()
