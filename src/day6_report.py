"""Aggregate Day 6 report: patient-level paired bootstrap on out-of-fold scores. No torch, no patient IDs."""
from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

import numpy as np

PRIVATE = Path("reports/day6_private")
NAMES = {"1": "NETC", "2": "SNFH", "3": "ET", "4": "RC"}


def mean(values):
    values = [v for v in values if v is not None]
    return statistics.mean(values) if values else None


def f(x, n=3, sign=False):
    return "—" if x is None else f"{x:{'+' if sign else ''}.{n}f}"


def load(config):
    """{arm: {seed: [cases]}} using only seeds whose folds are all finished, for every arm."""
    runs, complete = {a: {} for a in config["arms"]}, []
    for seed in config["seeds"]:
        paths = {a: [PRIVATE/"runs"/f"{a}_fold{k}_seed{seed}.json" for k in range(config["folds"])] for a in config["arms"]}
        if not all(p.exists() for ps in paths.values() for p in ps):
            continue
        complete.append(seed)
        for arm, ps in paths.items():
            rows = [json.loads(p.read_text()) for p in ps]
            cases = [c for r in rows for c in r["cases"]]
            if len({(c["patient"], c["pair_id"]) for c in cases}) != len(cases):
                raise ValueError("a pair was scored in two folds")
            runs[arm][seed] = {"cases": cases, "info": rows}
    return runs, complete


def per_patient(runs, arm, value, keep=lambda c: True):
    """Seed mean of patient means, so frequent scanners and lucky seeds carry no extra weight."""
    per_seed = []
    for data in runs[arm].values():
        groups = {}
        for c in data["cases"]:
            v = value(c) if keep(c) else None
            if v is not None:
                groups.setdefault(c["patient"], []).append(v)
        per_seed.append({p: statistics.mean(v) for p, v in groups.items()})
    if not per_seed:
        return {}
    return {p: statistics.mean(s[p] for s in per_seed) for p in per_seed[0] if all(p in s for s in per_seed)}


def bootstrap(differences, samples, seed):
    d = np.asarray(differences, float)
    if len(d) < 2:
        return None, None
    rng = np.random.default_rng(seed)
    draws = np.concatenate([d[rng.integers(0, len(d), (min(1000, samples-k), len(d)))].mean(1) for k in range(0, samples, 1000)])
    return tuple(float(x) for x in np.quantile(draws, (.025, .975)))


T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201,
       14: 2.145, 19: 2.093}


def across_runs(runs, a, b, value):
    """t interval over separately trained fold-by-seed models (approximate: folds share training patients)."""
    d = []
    for seed in runs[a]:
        for x, y in zip(runs[a][seed]["info"], runs[b][seed]["info"]):
            one = {k: {0: {"cases": r["cases"]}} for k, r in ((a, x), (b, y))}
            px, py = per_patient(one, a, value), per_patient(one, b, value)
            d.append(mean(px[p]-py[p] for p in px if p in py))
    if len(d) < 2:
        return {"n": len(d), "mean": mean(d), "low": None, "high": None, "better": sum(x > 0 for x in d)}
    df = len(d)-1
    t = T95[max(k for k in T95 if k <= df)]
    half = t*statistics.stdev(d)/math.sqrt(len(d))
    m = statistics.mean(d)
    return {"n": len(d), "mean": m, "low": m-half, "high": m+half, "better": sum(x > 0 for x in d)}


def widest(*results):
    """A verdict has to survive patient sampling and training randomness."""
    if any(r["low"] is None for r in results):
        return {"low": None, "high": None}
    return {"low": min(r["low"] for r in results), "high": max(r["high"] for r in results)}


def paired(a, b, config):
    common = sorted(set(a) & set(b))
    d = [a[p]-b[p] for p in common]
    low, high = bootstrap(d, config["analysis"]["bootstrap_samples"], config["analysis"]["bootstrap_seed"])
    return {"n": len(d), "mean": mean(d), "low": low, "high": high, "better": sum(x > 0 for x in d)}


def verdict(r, margin):
    if r["low"] is None:
        return "too few patients"
    if r["low"] > 0:
        return "helps"+(", but by less than the practical margin" if r["high"] < margin else "")
    if r["high"] < 0:
        return "hurts"
    return "no practical difference" if -margin < r["low"] and r["high"] < margin else "inconclusive"


def row(name, r, n=4):
    return f"| {name} | {r['n']} | {f(r['mean'], n, True)} | {f(r['low'], n, True)} to {f(r['high'], n, True)} | {r['better']}/{r['n']} |"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/day6_cv.json"))
    parser.add_argument("--output", type=Path, default=Path("reports/day6_cv.md"))
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    rule = config["analysis"]
    margin = rule["practical_margin"]
    cohort, plan = (json.loads((PRIVATE/n).read_text()) for n in ("cohort.json", "plan.json"))
    split = json.loads((PRIVATE/"split.json").read_text())
    runs, seeds = load(config)
    if not seeds:
        raise SystemExit("No seed has all folds and arms finished yet.")
    lockbox = set(split["lockbox"])
    if any(c["patient"] in lockbox for a in runs.values() for s in a.values() for c in s["cases"]):
        raise ValueError("a lockbox patient was scored")
    primary = lambda c: c["present_dice"]
    scores = {a: per_patient(runs, a, primary) for a in config["arms"]}
    first = runs[config["arms"][0]][seeds[0]]["cases"]
    lines = ["# Day 6: do earlier scans and real time gaps help?", "",
             f"Patient-grouped {config['folds']}-fold cross-validation, {len(seeds)} of {len(config['seeds'])} seeds complete. "
             f"{len({c['patient'] for c in first})} patients and {len(first)} timed scan pairs, each scored only by models that never saw that patient. "
             f"{cohort['lockbox_patients']} lockbox patients were not opened. Final-step weights; nothing was tuned on these scores.", "",
             f"Network width {plan['base_width']}, chosen by run time alone. {config['steps_per_run']:,} steps of {config['batch_size']} slices per run.", "",
             f"Primary metric: {rule['primary_metric']}. Practical margin ±{margin} Dice. Rules were fixed in the config before training.", "",
             "## Scores", "",
             "| Arm | Parameters | Present-class Dice | NETC | SNFH | ET | RC | ET HD95 mm | Volume-change MAE cm³ | Sum of compartment-change MAE cm³ |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    present = lambda k: (lambda c: c["classes"][k]["dice"] if c["classes"][k]["true_volume_cm3"] > 0 else None)
    change = lambda c: c["volume_change_mae_independent_cm3"]
    parts = lambda c: sum(v["absolute_error_cm3"] for v in c["independent_change"]["compartments"].values())
    avg = lambda arm, value: mean(per_patient(runs, arm, value).values())
    for arm in config["arms"]:
        lines.append(f"| {arm} | {runs[arm][seeds[0]]['info'][0]['parameters']:,} | {f(mean(scores[arm].values()))} | "
                     + " | ".join(f(avg(arm, present(k))) for k in NAMES)
                     + f" | {f(avg(arm, lambda c: c['classes']['3']['hd95_mm']), 1)} | {f(avg(arm, change), 2)} | {f(avg(arm, parts), 2)} |")
    lines += ["", "Class Dice counts only scans where the reference contains that class.", "", "## Primary comparisons", "",
              "Paired by patient, seed-averaged, 95% bootstrap interval over patients.", "",
              "| Comparison | Patients | Mean difference | 95% interval | Patients better |", "|---|---:|---:|---:|---:|"]
    found = {}
    for a, b in rule["comparisons"]:
        found[a, b] = paired(scores[a], scores[b], config)
        lines.append(row(f"{a} − {b}", found[a, b]))
    lines += ["", "The same differences across separately trained models (one per fold and seed), with a t interval:", "",
              "| Comparison | Models | Mean difference | 95% interval | Models better |", "|---|---:|---:|---:|---:|"]
    trained = {}
    for a, b in rule["comparisons"]:
        trained[a, b] = across_runs(runs, a, b, primary)
        lines.append(row(f"{a} − {b}", trained[a, b]))
        found[a, b] = widest(found[a, b], trained[a, b])
    lines += ["", "Verdicts use the wider of the two intervals at each end:", ""]
    lines += [f"- {a} − {b}: **{verdict(r, margin)}**." for (a, b), r in found.items()]
    lines += ["", "## Does the trained model use its inputs?", "", "Same weights, altered input. Below zero means the real input was useful.", "",
              "| Arm and change | Patients | Mean difference | 95% interval | Patients better |", "|---|---:|---:|---:|---:|"]
    tests = {}
    for arm in config["arms"]:
        for name in runs[arm][seeds[0]]["cases"][0]["interventions"]:
            altered = per_patient(runs, arm, lambda c: c["interventions"][name]["present_dice"])
            tests[arm, name] = paired(altered, scores[arm], config)
            lines.append(row(f"{arm}, {name}", tests[arm, name]))
    time_gain = found.get(("convgru_dt_input", "convgru"))
    swapped = tests.get(("convgru_dt_input", "gaps_shuffled"))
    if time_gain and swapped and swapped["high"] is not None:
        passed = (time_gain["low"] or 0) > 0 and swapped["high"] < 0
        lines += ["", f"Elapsed-time rule: **{'passed' if passed else 'not passed'}** ({rule['time_rule']})."]
    lines += ["", "## Volume change", "", "Negative means a smaller error than the comparison arm.", "",
              "| Comparison | Patients | Mean difference cm³ | 95% interval | Patients with larger error |", "|---|---:|---:|---:|---:|"]
    lines += [row(f"{a} − {b}", paired(per_patient(runs, a, change), per_patient(runs, b, change), config), 2) for a, b in rule["comparisons"]]
    gaps = statistics.median(c["elapsed_days"] for c in first)
    moves = statistics.median(abs(c["true_change_cm3"]) for c in first)
    used = set(split["used_before_day6"])
    groups = [("patients never used before Day 6", lambda c: c["patient"] not in used),
              (f"gap up to {gaps:.0f} days", lambda c: c["elapsed_days"] <= gaps), (f"gap over {gaps:.0f} days", lambda c: c["elapsed_days"] > gaps),
              (f"true change up to {moves:.1f} cm³", lambda c: abs(c["true_change_cm3"]) <= moves),
              (f"true change over {moves:.1f} cm³", lambda c: abs(c["true_change_cm3"]) > moves)]
    lines += ["", "## Subgroups (exploratory)", "", "Not corrected for multiple looks; use them for ideas, not claims.", "",
              "| Comparison and group | Patients | Mean difference | 95% interval | Patients better |", "|---|---:|---:|---:|---:|"]
    for a, b in rule["comparisons"]:
        lines += [row(f"{a} − {b}, {name}", paired(per_patient(runs, a, primary, keep), per_patient(runs, b, primary, keep), config))
                  for name, keep in groups]
    lines += ["", "## Seed spread", "", "| Comparison | "+" | ".join(f"Seed {s}" for s in seeds)+" |", "|---|"+"---:|"*len(seeds)]
    for a, b in rule["comparisons"]:
        values = []
        for s in seeds:
            one = {k: {s: runs[k][s]} for k in (a, b)}
            values.append(mean(per_patient(one, a, primary).values())-mean(per_patient(one, b, primary).values()))
        lines.append(f"| {a} − {b} | "+" | ".join(f(v, 4, True) for v in values)+" |")
    hours = sum(r["train_seconds"] for a in runs.values() for s in a.values() for r in s["info"])/3600
    lines += ["", "## Limits", "",
              f"One hospital's data. The Day 5 training recipe was chosen on {cohort['development_patients_used_before_day6']} of these patients, so the "
              "never-used subgroup is the cleaner check. Cross-validation folds share training patients, so the across-model interval is approximate. "
              "MRI is quantised to 8 bits for training; reference masks are not. Reference masks were produced automatically and then refined by hand.", "",
              f"Training time {hours:.1f} h on {plan['device']}.", ""]
    args.output.write_text("\n".join(lines))
    print(args.output)


if __name__ == "__main__":
    main()
