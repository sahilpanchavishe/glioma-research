"""Pre-planned conformal analysis of volume change (rules: configs/day7_conformal.json). No torch, no patient IDs in output."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

RULES = json.loads(Path("configs/day7_conformal.json").read_text())
PRIVATE = Path("reports/day6_private")
ARMS = ["current", "convgru", "convgru_dt_input"]
TARGETS = {"total": "Labels 1-3 (all tumour)", "3": "ET (active tumour)", "1": "NETC", "2": "SNFH (swelling)", "4": "Cavity"}


def values(case, target):
    """true change, predicted change, predicted current-visit volume (cm3)."""
    if target == "total":
        return case["true_change_cm3"], case["predicted_change_independent_cm3"], sum(case["classes"][k]["predicted_volume_cm3"] for k in "123")
    row = case["independent_change"]["compartments"][target]
    return row["true_cm3"], row["predicted_cm3"], case["classes"][target]["predicted_volume_cm3"]


def load_cv(arm):
    return [c for s in (11, 22) for k in range(5) for c in json.loads((PRIVATE/"runs"/f"{arm}_fold{k}_seed{s}.json").read_text())["cases"]]


def load_lock(arm):
    return {s: json.loads((PRIVATE/"lockbox"/f"{arm}_seed{s}.json").read_text())["cases"] for s in (11, 22, 33)}


def quantile(scores, alpha):
    scores = np.sort(np.asarray(scores))
    k = math.ceil((len(scores)+1)*(1-alpha))
    return float(scores[min(k, len(scores))-1])


def analyse(arm, target, level, scaled):
    scale = (lambda v: math.sqrt(max(v, 0)+5)) if scaled else (lambda v: 1.0)
    cal = [abs(p-t)/scale(v) for t, p, v in (values(c, target) for c in load_cv(arm))]
    q = quantile(cal, 1-level)
    lock = load_lock(arm)
    rows = {}  # (patient, pair) -> list over seeds of (covered, width, called, correct)
    truth = {}
    for cases in lock.values():
        for c in cases:
            t, p, v = values(c, target)
            half = q*scale(v)
            called = abs(p) > half
            rows.setdefault((c["patient"], c["pair_id"]), []).append((abs(p-t) <= half, 2*half, called, called and np.sign(p) == np.sign(t)))
            truth[(c["patient"], c["pair_id"])] = t
    keys = sorted(rows)
    cover = np.array([np.mean([r[0] for r in rows[k]]) for k in keys])
    width = float(np.mean([np.median([rows[k][i][1] for k in keys]) for i in range(3)]))
    called = np.array([np.mean([r[2] for r in rows[k]]) for k in keys])
    correct = sum(r[3] for k in keys for r in rows[k])/max(sum(r[2] for k in keys for r in rows[k]), 1)
    patients = sorted({k[0] for k in keys})
    by_patient = {p: [i for i, k in enumerate(keys) if k[0] == p] for p in patients}
    rng = np.random.default_rng(6)
    boot = []
    for _ in range(10000):
        pick = rng.integers(0, len(patients), len(patients))
        idx = [i for j in pick for i in by_patient[patients[j]]]
        boot.append(cover[idx].mean())
    low, high = np.quantile(boot, (.025, .975))
    typical = float(np.median(np.abs(list(truth.values()))))
    return {"coverage": float(cover.mean()), "low": float(low), "high": float(high), "width": width, "typical_change": typical,
            "ratio": width/typical if typical else None, "called": float(called.mean()), "correct": float(correct),
            "calibration_pairs": len(cal), "pairs": len(keys), "patients": len(patients)}


def verdicts(r, level):
    calibrated = (r["low"] <= level <= r["high"]) or r["low"] >= level-.05
    too_wide = r["width"] > 2*r["typical_change"]
    return calibrated, too_wide


def line(name, r, level):
    cal, wide = verdicts(r, level)
    return (f"| {name} | {100*r['coverage']:.1f}% ({100*r['low']:.1f}–{100*r['high']:.1f}) | {r['width']:.1f} | {r['typical_change']:.1f} | "
            f"{r['ratio']:.1f}× | {100*r['called']:.0f}% | {100*r['correct']:.0f}% | {'yes' if cal else 'no'} | {'yes' if wide else 'no'} |")


HEAD = ["| Setting | Coverage (95% CI) | Median width cm³ | Median real change cm³ | Width ÷ change | Direction called | Called correctly | Calibrated | Too wide |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]


def main():
    out = {}
    primary = analyse("current", "total", .90, False)
    lines = ["# Day 7: how sure can the AI be about tumour change?", "",
             "Pre-planned in `configs/day7_conformal.json` (committed before the locked-test results were read). "
             f"Calibrated on {primary['calibration_pairs']} cross-validation residuals; tested on {primary['pairs']} pairs from "
             f"{primary['patients']} lockbox patients, averaged over 3 final models.", "",
             "Width is the full width of the interval. *Direction called* = interval excludes zero, so the AI can say grew or shrank. "
             "*Too wide* = median width more than twice the median real change.", "", "## Primary: current-scan model, all tumour, 90%", "", *HEAD,
             line("current, labels 1-3, 90%", primary, .9), "", "## Coverage levels (current model, all tumour)", "", *HEAD]
    for level in RULES["levels"]["secondary"]:
        lines.append(line(f"{int(level*100)}%", analyse("current", "total", level, False), level))
    lines += ["", "## Every model and region (90%)", "", *HEAD]
    for target, name in TARGETS.items():
        for arm in ARMS:
            r = analyse(arm, target, .90, False)
            out[f"{arm}/{target}"] = r
            lines.append(line(f"{arm}, {name}", r, .9))
    lines += ["", "## Size-scaled intervals (secondary method, 90%)", "", *HEAD]
    for target in ("total", "3"):
        for arm in ARMS:
            lines.append(line(f"{arm}, {TARGETS[target]}", analyse(arm, target, .90, True), .9))
    lines += ["", f"Limits: {RULES['limits_to_state']}", ""]
    Path("reports/day7_conformal.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
