"""Descriptive validation-only failure analysis; deliberately no hypothesis tests."""
from __future__ import annotations

import json
import statistics
from pathlib import Path

PRIVATE=Path("reports/day4_private")


def mean(values):
    values=[v for v in values if v is not None]
    return statistics.mean(values) if values else None


def summarize(rows):
    return {"n_pairs":len(rows),"n_patients":len(set(x["patient"] for x in rows)),
            "b1_mean_dice":mean(x["b1_dice"] for x in rows),
            "b2_mean_dice":mean(x["b2_dice"] for x in rows),
            "b1_mean_et_dice":mean(x["b1_et_dice"] for x in rows),
            "b2_mean_et_dice":mean(x["b2_et_dice"] for x in rows),
            "b1_mean_gt_reference_change_error_cm3":mean(x["b1_gt_ref_error"] for x in rows),
            "b2_mean_gt_reference_change_error_cm3":mean(x["b2_gt_ref_error"] for x in rows)}


def main():
    cases=json.loads((PRIVATE/"final_cases.json").read_text())
    audit=json.loads((PRIVATE/"audit.json").read_text())
    qc={(x["patient"],x["previous_timepoint"],x["current_timepoint"]):x["registration"] for x in audit["validation_cases"]}
    rows=[]
    for one,two in zip(cases["b1"],cases["b2"]):
        key=(one["patient"],one["previous_timepoint"],one["current_timepoint"])
        if key!=(two["patient"],two["previous_timepoint"],two["current_timepoint"]): raise ValueError("B1/B2 case mismatch")
        q=qc[key]
        rows.append({"patient":key[0],"gap_days":one["elapsed_days"],
                     "brain_dice":q["brain_dice"],"t1n_ncc":q["t1n_ncc"],
                     "centroid_distance_mm":q["centroid_distance_mm"],
                     "et_volume_cm3":one["classes"]["3"]["true_volume_cm3"],
                     "cavity_volume_cm3":one["classes"]["4"]["true_volume_cm3"],
                     "true_change_cm3":one["true_change_cm3"],
                     "b1_dice":one["macro_foreground_dice"],"b2_dice":two["macro_foreground_dice"],
                     "b1_et_dice":one["enhancing_tissue_dice"],"b2_et_dice":two["enhancing_tissue_dice"],
                     "b1_gt_ref_error":one["volume_change_mae_previous_gt_reference_cm3"],
                     "b2_gt_ref_error":two["volume_change_mae_previous_gt_reference_cm3"]})
    gap_cut=statistics.median(x["gap_days"] for x in rows)
    ncc_cut=statistics.median(x["t1n_ncc"] for x in rows)
    burden_cut=statistics.median(abs(x["true_change_cm3"]) for x in rows)
    cavity_cut=statistics.median(x["cavity_volume_cm3"] for x in rows)
    subsets={"small_et_below_1_cm3": [x for x in rows if x["et_volume_cm3"]<1],
             "et_at_least_1_cm3":[x for x in rows if x["et_volume_cm3"]>=1],
             "gap_above_median":[x for x in rows if x["gap_days"]>gap_cut],
             "gap_at_or_below_median":[x for x in rows if x["gap_days"]<=gap_cut],
             "ncc_below_median":[x for x in rows if x["t1n_ncc"]<ncc_cut],
             "ncc_at_or_above_median":[x for x in rows if x["t1n_ncc"]>=ncc_cut],
             "absolute_change_above_median":[x for x in rows if abs(x["true_change_cm3"])>burden_cut],
             "cavity_above_median":[x for x in rows if x["cavity_volume_cm3"]>cavity_cut]}
    result={"n_pairs":len(rows),"n_patients":len(set(x["patient"] for x in rows)),
            "thresholds":{"gap_median_days":gap_cut,"ncc_median":ncc_cut,
                          "absolute_change_median_cm3":burden_cut,"cavity_median_cm3":cavity_cut},
            "subsets":{name:summarize(group) for name,group in subsets.items()},
            "rows":rows,"no_significance_tests":True}
    (PRIVATE/"failure_analysis.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps({k:v for k,v in result.items() if k!="rows"}))


if __name__=="__main__":main()
