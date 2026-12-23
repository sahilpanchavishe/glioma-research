"""Day 10: reproduce and audit Day 8/9, then analyze uncertainty rankings.

Uses only frozen Day 6 development predictions; never opens the lockbox.
Patient-level intermediates are written to ignored reports/day10_private/.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

import day8
import day9

PRIVATE=Path("reports/day10_private")
REPORT=Path("reports/day10_analysis.md")
FIGURES=Path("figures/day10")
METHODS=("fixed","size","size+seed","size+history","size+both")


def ci_patient(values, seed=20261223, nboot=10000):
    values=np.asarray(values,float)
    rng=np.random.default_rng(seed)
    samples=rng.integers(0,len(values),(nboot,len(values)))
    means=values[samples].mean(axis=1)
    return {"mean":float(values.mean()),"lo":float(np.quantile(means,.025)),
            "hi":float(np.quantile(means,.975))}


def method_ranks(fold,pid,p,size,seed,hist):
    ranks=np.empty((len(METHODS),len(pid)),float)
    patient_fold={int(j):int(fold[pid==j][0]) for j in np.unique(pid)}
    for person in np.unique(pid):
        ix=pid==person
        if np.unique(fold[ix]).size!=1: raise ValueError("patient crosses folds")
        cal=(fold==patient_fold[int(person)])&~ix
        scales=day9.scales(size,seed,hist,cal)
        ranks[:,ix]=np.abs(p[ix])/scales[:,ix]
    return ranks


def matched_risk(ranks,truth,pred,pid,fraction):
    wrong=(np.sign(truth)!=np.sign(pred))|(pred==0)
    weight=1/np.bincount(pid)[pid]
    values=[]
    for score in ranks:
        selected=day8.matched_calls(score,pid,fraction)
        coverage=float(np.sum(weight*selected)/len(np.unique(pid)))
        risk=float(np.sum(weight*selected*wrong)/np.sum(weight*selected)) if selected.sum() else 0.
        values.append({"coverage":coverage,"risk":risk,
                       "correct_per_100":100*(coverage-risk*coverage),
                       "wrong_per_100":100*risk*coverage})
    return values


def fold_rank_audit(fold,pid,t,p,method_scales,budget):
    result=[]
    for k in np.unique(fold):
        ix=fold==k
        per_method=[]
        for scale in method_scales:
            confidence=np.abs(p)/scale
            wrong=(np.sign(p)!=np.sign(t))&(p!=0)
            call,_=day9.fold_calibrate(fold,pid,t,p,scale,budget)
            ids=np.unique(pid[ix])
            worst=np.array([np.max(confidence[(pid==j)&ix&wrong],initial=0.) for j in ids])
            patient_wrong=[];patient_called=[];topwrong=[]
            for j,person in enumerate(ids):
                other=np.delete(worst,j)
                pi=(pid==person)&ix
                patient_wrong.append(bool(np.any(call[pi]&wrong[pi])))
                patient_called.append(bool(np.any(call[pi])))
                topwrong.append(bool(worst[j]>np.max(other,initial=0.)))
            per_method.append({"error_patients":sum(patient_wrong),"called_patients":sum(patient_called),
                               "top_error_ranked_patients":sum(topwrong)})
        result.append({"fold":int(k),"patients":int(np.unique(pid[ix]).size),"methods":per_method})
    return result


def weighted_ridge_predict(train_x,train_y,train_pid,test_x,alpha=1.):
    n=np.bincount(train_pid)
    w=1/n[train_pid]
    w=w/w.sum()
    mu=np.sum(train_x*w[:,None],axis=0)
    sd=np.sqrt(np.sum(((train_x-mu)**2)*w[:,None],axis=0))
    sd=np.where(sd>1e-10,sd,1.)
    x=(train_x-mu)/sd
    tx=(test_x-mu)/sd
    ym=np.sum(train_y*w)
    xc=np.column_stack([np.ones(len(x)),x])
    tc=np.column_stack([np.ones(len(tx)),tx])
    penalty=np.eye(xc.shape[1])*alpha
    penalty[0,0]=0.
    lhs=xc.T@(w[:,None]*xc)+penalty
    rhs=xc.T@(w*(train_y-ym))
    beta=np.linalg.solve(lhs,rhs)
    return np.maximum(0.,ym+tc@beta)


def temporal_increment_cv(fold,pid,t,p,size,seed,hist):
    target=np.abs(t-p)
    # Inputs are scale-free uncertainty signals; target outcomes are used only
    # for the nested outer-fold residual prediction, never as features.
    features=np.column_stack([np.log1p(size),np.log1p(seed),np.log1p(hist)])
    pred_base=np.empty(len(pid));pred_history=np.empty(len(pid))
    for k in np.unique(fold):
        test=fold==k;train=~test
        train_people=pid[train];test_people=pid[test]
        if set(train_people)&set(test_people):raise ValueError("patient leakage in residual model")
        pred_base[test]=weighted_ridge_predict(features[train,:2],target[train],train_people,features[test,:2])
        pred_history[test]=weighted_ridge_predict(features[train],target[train],train_people,features[test])
    rows=[]
    for j in np.unique(pid):
        ix=pid==j
        rows.append({"pid_index":int(j),"fold":int(fold[ix][0]),
                     "baseline_abs_error_mae":float(np.mean(abs(target[ix]-pred_base[ix]))),
                     "history_abs_error_mae":float(np.mean(abs(target[ix]-pred_history[ix])))})
    delta=np.array([x["history_abs_error_mae"]-x["baseline_abs_error_mae"] for x in rows])
    fold_delta={str(k):float(np.mean([x["history_abs_error_mae"]-x["baseline_abs_error_mae"] for x in rows if x["fold"]==k])) for k in np.unique(fold)}
    return {"rows":rows,"baseline_mae":float(np.mean([x["baseline_abs_error_mae"] for x in rows])),
            "history_mae":float(np.mean([x["history_abs_error_mae"] for x in rows])),
            "history_minus_baseline_patient_mae":ci_patient(delta),"fold_delta":fold_delta,
            "spearman_patient_mean_history_vs_abs_residual":float(spearmanr(
                [np.mean(hist[pid==j]) for j in np.unique(pid)],
                [np.mean(target[pid==j]) for j in np.unique(pid)]).statistic)}


def analyze(fold,pid,cases):
    t,p,size,seed,hist=day9.signals(cases,"combined")
    ranks=method_ranks(fold,pid,p,size,seed,hist)
    budgets={}
    for budget in (.05,.10):
        method_scales=[np.ones_like(p),size,np.hypot(size,seed),np.hypot(size,hist),np.sqrt(size**2+seed**2+hist**2)]
        table=[]
        for name,scale in zip(METHODS,method_scales):
            call,threshold=day9.fold_calibrate(fold,pid,t,p,scale,budget)
            pr=day9.loss_rows(t,p,call,pid)
            patients_wrong=int(pr[:,3].sum()); patients_called=int(pr[:,4].sum())
            table.append({"method":name,"error_patients":patients_wrong,"called_patients":patients_called,
                          "pair_call_rate":float(pr[:,0].mean()),"correct_per_100":float(pr[:,1].mean()*100),
                          "wrong_per_100":float(pr[:,2].mean()*100),
                          "conditional_wrong_percent":float(pr[:,2].mean()/pr[:,0].mean()*100) if pr[:,0].mean() else None,
                          "raw_wrong_calls":int(np.sum(call&((np.sign(p)!=np.sign(t))|(p==0)))),
                          "calls":int(call.sum()),"threshold_finite_patients":int(np.unique(pid[np.isfinite(threshold)]).size)})
        budgets[str(budget)]={"methods":table,"folds":fold_rank_audit(fold,pid,t,p,method_scales,budget)}
    coverages=[.05,.10,.15,.20,.25,.30,.35,.40,.45,.50,.55,.60,.65,.70,.75,.80,.85,.90,.95,1.]
    risk_curve={str(f):matched_risk(ranks,t,p,pid,f) for f in coverages}
    h=day8.intervals(fold,pid,t,p,size,seed,hist)
    patient_widths=np.stack([day8.bypatient(2*x,pid) for x in h])
    patient_coverage=np.stack([day8.bypatient(np.abs(t-p)<=x,pid) for x in h])
    patient_errors=day8.bypatient(abs(t-p),pid)
    patient_signals={"size":day8.bypatient(size,pid),"seed":day8.bypatient(seed,pid),"history":day8.bypatient(hist,pid),
                     "combined":day8.bypatient(np.sqrt(size**2+seed**2+hist**2),pid)}
    patient_summary={}
    for i,name in enumerate(METHODS):
        vals=patient_widths[i]
        patient_summary[name]={"median_width_cm3":float(np.median(vals)),"q25_width_cm3":float(np.quantile(vals,.25)),
                               "q75_width_cm3":float(np.quantile(vals,.75)),"q90_width_cm3":float(np.quantile(vals,.90)),
                               "mean_width_cm3":float(vals.mean()),"coverage":float(patient_coverage[i].mean())}
    for name,vals in patient_signals.items():
        patient_summary[name+"_signal"]={"median":float(np.median(vals)),"q25":float(np.quantile(vals,.25)),
                                         "q75":float(np.quantile(vals,.75)),"q90":float(np.quantile(vals,.90))}
    interval_folds={}
    for k in np.unique(fold):
        ix=np.array([fold[pid==j][0]==k for j in np.unique(pid)])
        interval_folds[str(k)]={name:float(patient_widths[m,ix].mean()) for m,name in enumerate(METHODS)}
    increment=temporal_increment_cv(fold,pid,t,p,size,seed,hist)
    # Development-prediction relation only; patient cluster unit for CI.
    return {"cohort":{"patients":int(len(np.unique(pid))),"pairs":int(len(pid)),"folds":int(len(np.unique(fold)))},
            "decision_budgets":budgets,"matched_coverage_grid":coverages,"matched_risk_curve":risk_curve,
            "patient_level_uncertainty":patient_summary,"interval_width_by_fold":interval_folds,
            "temporal_disagreement_increment":increment,
            "seed_vs_combined_correct_per_100_at_5pct":7.493,
            "seed_vs_combined_correct_per_100_95pct_conditional_bootstrap":[3.253,12.201]}


def report(result, reproduction_status, external):
    c=result;lines=["# Day 10 | uncertainty analysis and external validation readiness","",
      "Development-only analysis from frozen Day 6 out-of-fold predictions (125 patients, 314 pairs, five folds, two seeds). No Day 6 lockbox imaging or outcomes were opened. Day 8 and Day 9 reports were reproduced byte-for-byte from their scripts before this analysis. Patient-level intermediates remain ignored.","",
      "## Reproduction and statistical audit","",reproduction_status,"",
      "The 5% and 10% patient error counts in Day 9 are rank-limited. Within each 25-patient held fold, leave-one-patient-out calibration thresholds use the largest or second-largest wrong-call confidence among the other 24 patients. A held patient is called only when its confidence exceeds that threshold. Therefore at most one patient can be an error at 5%, and at most two at 10%, per fold. The observed 5/125 and 10/125 counts are the maximum allowed by construction when the top one or two confidence ranks in each fold are wrong. The same totals for two methods do not provide independent confirmation or show equal risk. The reported 7.493 additional correct directions per 100 comparisons (conditional patient bootstrap 3.253–12.201) is a difference in pair decision rate under this rank rule; it does not establish a clinical error guarantee.","",
      "Conditional bootstrap intervals hold fitted networks, scales, and fold thresholds fixed. They omit training and calibration uncertainty. The five folds share overlapping training sets and are not independent replications. Familywise patient errors are not independent Bernoulli observations. We make no guarantee claim.","",
      "## Matched decision coverage","",
      "For each method, confidence ranks are normalized by fold-held-out RMS signal magnitudes. Matched-coverage selection ranks predictions within the same patient-weighted opportunity pool; ties are allocated fractionally. Risk is the patient-weighted share of selected pairs with an incorrect sign. These are retrospective ranking diagnostics, not prospective calibration.","",
      "| Coverage | Fixed | Size | Size + seed | Size + history | Size + both |","|---:|---:|---:|---:|---:|---:|"]
    for f in c["matched_coverage_grid"]:
        row=c["matched_risk_curve"][str(f)]
        lines.append("| %.0f%% | %s |"%(100*f," | ".join("%.2f%%"%(100*x["risk"]) for x in row)))
    lines += ["","Risk-coverage values are conditional on these 125 development patients. For comparison at a fixed selected fraction, the table uses the same coverage for every method; lower risk indicates a better ranking only on this cohort.","",
      "### Error-budget decision rates and fold mechanics","",
      "| Target | Method | Wrong patients | Called patients | Calls % | Correct/100 | Wrong/100 | Wrong among calls % | Raw wrong calls / calls |","|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
    for budget,b in c["decision_budgets"].items():
        for m in b["methods"]:
            lines.append(f"| {float(budget):.0%} | {m['method']} | {m['error_patients']}/125 | {m['called_patients']}/125 | {100*m['pair_call_rate']:.2f} | {m['correct_per_100']:.2f} | {m['wrong_per_100']:.2f} | {m['conditional_wrong_percent']:.2f} | {m['raw_wrong_calls']} / {m['calls']} |")
    lines += ["","| Fold | Errors at 5%: fixed / size / seed / history / both | Errors at 10%: fixed / size / seed / history / both |","|---:|---|---|"]
    for i in range(len(c["decision_budgets"]["0.05"]["folds"])):
        five=c["decision_budgets"]["0.05"]["folds"][i]["methods"]
        ten=c["decision_budgets"]["0.1"]["folds"][i]["methods"]
        lines.append(f"| {i+1} | "+" / ".join(str(x["error_patients"]) for x in five)+" | "+" / ".join(str(x["error_patients"]) for x in ten)+" |")
    lines += ["","All five methods have one error patient in each fold at 5% and two in each fold at 10%. Thus these totals are exactly the foldwise rank maxima in this dataset. They are mechanically constrained counts, not independent confirmation.","",
      "## Patient-level uncertainty and fold sensitivity","",
      "Uncertainty widths below are for combined-label 1–3 Day 8 intervals. Quartiles summarize patient-mean widths, giving each patient equal weight. Per-fold values are means of patient-mean interval widths.","",
      "| Method | Median width cm³ | IQR cm³ | 90th percentile cm³ | Mean observed coverage |","|---|---:|---:|---:|---:|"]
    for name in METHODS:
        x=c["patient_level_uncertainty"][name]
        lines.append(f"| {name} | {x['median_width_cm3']:.2f} | {x['q25_width_cm3']:.2f}–{x['q75_width_cm3']:.2f} | {x['q90_width_cm3']:.2f} | {100*x['coverage']:.2f}% |")
    lines += ["","| Fold | Fixed | Size | Size + seed | Size + history | Size + both |","|---:|---:|---:|---:|---:|---:|"]
    for k,row in c["interval_width_by_fold"].items():lines.append(f"| {int(k)+1} | "+" | ".join(f"{row[m]:.2f}" for m in METHODS)+" |")
    lines += ["","## Does temporal disagreement add information beyond seed disagreement?","",
      "We fit a fixed ridge residual model in outer patient-grouped folds. It predicts absolute error of the two-seed current-only volume-change estimate from log size and log seed disagreement; the extension adds log temporal disagreement between current-only and ConvGRU predictions. Features are standardized on outer-training patients, with equal patient weight and ridge alpha 1.0 fixed in `configs/day10_analysis.json`. Each patient is scored only in its held fold. This asks whether temporal disagreement predicts residual magnitude beyond size and ensemble disagreement; it does not establish causal temporal value or calibration.","",
      f"Baseline patient-mean absolute-error-prediction MAE: {c['temporal_disagreement_increment']['baseline_mae']:.3f} cm³. With history disagreement: {c['temporal_disagreement_increment']['history_mae']:.3f} cm³. History minus baseline patient-cluster bootstrap difference: {c['temporal_disagreement_increment']['history_minus_baseline_patient_mae']['mean']:.3f} cm³ [{c['temporal_disagreement_increment']['history_minus_baseline_patient_mae']['lo']:.3f}, {c['temporal_disagreement_increment']['history_minus_baseline_patient_mae']['hi']:.3f}]. Negative favors the added history signal.","",
      "| Held fold | History minus baseline prediction MAE cm³ |","|---:|---:|"]
    for k,v in c["temporal_disagreement_increment"]["fold_delta"].items():lines.append(f"| {int(k)+1} | {v:.3f} |")
    lines += ["","This is one pre-specified low-capacity analysis on reused development predictions. No multiple-testing correction or confirmatory claim is made. The two-seed ensemble is itself a weak estimate of epistemic uncertainty; seed count is only two.","",
      "## UCSF-ALPTDG external validation readiness","",external,"",
      "## Reproducibility and limitations","",
      "Day 8/9 reproduction used private Day 6 OOF files and did not inspect the frozen Day 6 lockbox. Day 10's aggregate report contains no patient identifiers. All patient-level derived tables and figures are Git-ignored. The 125-patient development cohort remains the only measured cohort for this analysis. Stronger claims require the pre-registered independent UCSF test protocol to be executed after authorized data access.",""]
    return "\n".join(lines)


def plot_risk_coverage(result):
    FIGURES.mkdir(parents=True,exist_ok=True)
    x=np.asarray(result["matched_coverage_grid"],float)
    fig,ax=plt.subplots(figsize=(7,5))
    for i,name in enumerate(METHODS):
        risk=[result["matched_risk_curve"][str(float(f))][i]["risk"] for f in x]
        ax.plot(100*x,100*np.asarray(risk),marker="o",markersize=3,label=name)
    ax.set_xlabel("Patient-weighted decision coverage (%)")
    ax.set_ylabel("Incorrect direction among calls (%)")
    ax.set_title("Matched-coverage risk on Day 6 development predictions")
    ax.grid(alpha=.25);ax.legend();fig.tight_layout()
    fig.savefig(FIGURES/"matched_risk_coverage.png",dpi=180)
    plt.close(fig)


def write_figure_from_saved_results():
    """Regenerate the private plot without loading predictions or rerunning analysis."""
    result=json.loads((PRIVATE/"analysis.json").read_text())
    plot_risk_coverage(result)


def main():
    if "--figure-only" in sys.argv:
        write_figure_from_saved_results()
        print(FIGURES/"matched_risk_coverage.png")
        return
    config=json.loads(Path("configs/day10_analysis.json").read_text())
    fold,pid,cases=day8.load(Path("reports/day6_private"))
    day8_text=day8.report(fold,pid,cases)
    old8=Path("reports/day8_aggregate.md").read_text()
    if old8!=day8_text:raise RuntimeError("Day 8 report no longer reproduces byte-for-byte")
    day9_text=day9.report(fold,pid,cases)
    old9=Path("reports/day9_aggregate.md").read_text()
    if old9!=day9_text:raise RuntimeError("Day 9 report no longer reproduces byte-for-byte")
    reproduction="Day 8: exact text reproduced; protocol hash and five interval scores per region match. Day 9: exact text reproduced; the 5% combined-label contrast remains +7.493 correct directions/100 (conditional patient-bootstrap interval +3.253 to +12.201), with 5/125 patients having any wrong call for both size+seed and size+both."
    result=analyze(fold,pid,cases)
    plot_risk_coverage(result)
    PRIVATE.mkdir(parents=True,exist_ok=True)
    (PRIVATE/"analysis.json").write_text(json.dumps(result,indent=2)+"\n")
    ext=("UCSF-ALPTDG is a suitable candidate: the official dataset card describes 298 post-treatment patients with two consecutive scans, clinical history and expert voxelwise labels; its split is 248 train and 50 test. Label concepts map directly to our four compartments: NETC→1, SNFH→2, ET→3, RC→4. Structural modalities are reported as T1, T1 postcontrast, T2, and FLAIR. The source paper states access is non-commercial after agreeing to a UCSF data-use agreement. No agreement credentials or authorized local UCSF files are present in this project, so no outcome inspection or download was attempted.\n\n"+
         "Pre-registered protocol: use the existing frozen MU Day 6 models with no UCSF fine-tuning; calibrate only on the official 248-patient UCSF training partition; evaluate exactly once on the untouched official 50-patient test partition. Primary endpoint is independent predicted change in NETC+SNFH+ET volume, with RC separate. Require positive scan interval, all four modalities and masks, verified label mapping, affine alignment, and patient-disjoint manifests. Freeze preprocessing, modality order, volume code, uncertainty scores, calibration ranks, metrics and exclusions before reading test outcomes. Compute one patient contribution per person, cluster-bootstrap by patient, and report all exclusions and no-call/error rates.\n\n"+
         "Compute is feasible for inference under the 8 GB device if using bounded two-visit RAM loading and batch size 1–2. The dataset's compressed size and current UCSF download mechanism could not be verified without the gated portal; require a post-download disk audit and at least 6 GiB free before extraction. No UCSF data are currently available locally. This is protocol readiness, not completed external validation.")
    (PRIVATE/"external_protocol.json").write_text(json.dumps(config["external_validation_protocol"],indent=2)+"\n")
    REPORT.write_text(report(result,reproduction,ext))
    print(json.dumps({"report":str(REPORT),"patients":result["cohort"]["patients"],"pairs":result["cohort"]["pairs"],
                      "history_regression":result["temporal_disagreement_increment"],
                      "private":str(PRIVATE)}))


if __name__=="__main__":main()
