"""Reproducible private Day 4 plots from ignored measurement JSON."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import numpy as np

from day3_data import ROOT, VolumeCache, assert_storage, load_frozen_partitions, read_native_mask
from day4_evaluate import load_model, predict_visit

PRIVATE = Path("reports/day4_private")
FIGURES = Path("figures/day4")
LABEL_NAMES = ["background", "core", "FLAIR", "enhancing", "cavity"]
COLORS = ["black", "#f4c24b", "#4bc2e6", "#ef4b55", "#8b5cf6"]


def save(name):
    plt.tight_layout()
    plt.savefig(FIGURES/name, dpi=180, bbox_inches="tight")
    plt.close()


def line_plots(histories):
    for field, ylabel, filename in (("train_loss", "Dice + CE loss", "loss.png"),
                                    ("patient_metrics", "Patient mean foreground Dice", "foreground_dice.png")):
        plt.figure(figsize=(7,4))
        for mode, rows in histories.items():
            if field == "train_loss":
                plt.plot([x["epoch"] for x in rows], [x["train_loss"] for x in rows],label=f"{mode.upper()} train")
                plt.plot([x["epoch"] for x in rows], [x["validation_loss"] for x in rows],label=f"{mode.upper()} validation")
            else:
                plt.plot([x["epoch"] for x in rows], [x["patient_metrics"]["macro_foreground_dice"] for x in rows],label=mode.upper())
        plt.xlabel("Epoch"); plt.ylabel(ylabel); plt.legend(); plt.grid(alpha=.2); save(filename)
    fig, axes = plt.subplots(2,2,figsize=(9,6),sharex=True)
    for label,ax in zip(range(1,5),axes.flat):
        for mode,rows in histories.items():
            ax.plot([x["epoch"] for x in rows], [x["patient_metrics"]["class_dice"][str(label)] for x in rows],label=mode.upper())
        ax.set_title(LABEL_NAMES[label]); ax.set_ylabel("Patient mean Dice"); ax.grid(alpha=.2)
    axes[-1,-1].legend(); fig.supxlabel("Epoch"); save("per_class_dice.png")


def metric_plots(summary,cases,audits):
    day3 = {"b0":.19464,"b1":.19251,"b2":.18593}
    names = ["B0","B1","B2"]
    x = np.arange(3)
    plt.figure(figsize=(6,4)); plt.bar(x-.18,[day3[k] for k in ("b0","b1","b2")],.36,label="Day 3")
    plt.bar(x+.18,[summary[k]["patient_mean"]["macro_foreground_dice"] for k in ("b0","b1","b2")],.36,label="Day 4")
    plt.xticks(x,names); plt.ylabel("Patient mean foreground Dice"); plt.legend(); save("day3_day4_dice.png")
    fig,axes=plt.subplots(1,3,figsize=(13,4))
    for ax,mode in zip(axes,("b0","b1","b2")):
        cm=np.asarray(summary[mode]["confusion"],dtype=float)
        row=cm/np.maximum(cm.sum(axis=1,keepdims=True),1)
        im=ax.imshow(row,vmin=0,vmax=1,cmap="Blues")
        ax.set_title(mode.upper());ax.set_xticks(range(5),LABEL_NAMES,rotation=45,ha="right");ax.set_yticks(range(5),LABEL_NAMES)
        ax.set_xlabel("Predicted");ax.set_ylabel("Ground truth")
    fig.colorbar(im,ax=axes.tolist(),label="Row fraction",shrink=.7); fig.savefig(FIGURES/"confusion.png",dpi=180,bbox_inches="tight");plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(9,8))
    for label,ax in zip(range(1,5),axes.flat):
        for mode,color in (("b1","#2c7fb8"),("b2","#d95f0e")):
            gt=[x["classes"][str(label)]["true_volume_cm3"] for x in cases[mode]]
            pr=[x["classes"][str(label)]["predicted_volume_cm3"] for x in cases[mode]]
            ax.scatter(gt,pr,label=mode.upper(),color=color,alpha=.8)
        lim=max(ax.get_xlim()[1],ax.get_ylim()[1],1);ax.plot([0,lim],[0,lim],color="gray",ls="--",lw=1)
        ax.set_xlim(0,lim);ax.set_ylim(0,lim);ax.set_title(LABEL_NAMES[label]);ax.set_xlabel("True cm³");ax.set_ylabel("Predicted cm³")
    axes[0,0].legend();save("compartment_volumes.png")
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for mode,color in (("b1","#2c7fb8"),("b2","#d95f0e")):
        rows=[x["independent_change"]["total_labels_1_3"] for x in cases[mode] if x["independent_change"]]
        truth=np.array([r["true_cm3"] for r in rows]);pred=np.array([r["predicted_cm3"] for r in rows])
        axes[0].scatter(truth,pred,label=f"{mode.upper()} (n={len(rows)})",color=color)
        difference=pred-truth
        axes[1].scatter((truth+pred)/2,difference,label=mode.upper(),color=color)
        if len(difference)>1:
            bias=float(np.mean(difference));sd=float(np.std(difference,ddof=1))
            axes[1].axhline(bias,color=color,lw=1)
            axes[1].axhline(bias+1.96*sd,color=color,lw=.8,ls=":")
            axes[1].axhline(bias-1.96*sd,color=color,lw=.8,ls=":")
    axes[0].set_xlabel("True change cm³");axes[0].set_ylabel("Predicted change cm³")
    lower=min(axes[0].get_xlim()[0],axes[0].get_ylim()[0]);upper=max(axes[0].get_xlim()[1],axes[0].get_ylim()[1])
    axes[0].plot([lower,upper],[lower,upper],color="gray",ls="--",lw=1)
    axes[0].set_xlim(lower,upper);axes[0].set_ylim(lower,upper)
    axes[1].axhline(0,color="gray",ls="--");axes[1].set_xlabel("Mean change cm³");axes[1].set_ylabel("Predicted − true cm³")
    axes[1].set_title("Descriptive bias ± 1.96 SD; small n")
    for ax in axes:ax.legend();ax.grid(alpha=.2)
    save("independent_volume_change.png")


def overlay(ax,image,mask,title):
    ax.imshow(image.T,cmap="gray",origin="lower",vmin=-1,vmax=2)
    masked=np.ma.masked_where(mask.T==0,mask.T)
    ax.imshow(masked,cmap=ListedColormap(COLORS),origin="lower",vmin=0,vmax=4,alpha=.55,interpolation="nearest")
    ax.set_title(title);ax.set_axis_off()


def overlay_cases(cases,config,audits):
    _,selected=load_frozen_partitions();lookup={(p["patient"],p["previous_timepoint"],p["current_timepoint"]):p for p in selected["validation"]}
    bykey={(c["patient"],c["previous_timepoint"],c["current_timepoint"]):c for c in cases["b1"]}
    rows=list(bykey.values())
    choices={"best":max(rows,key=lambda x:x["macro_foreground_dice"]),
             "worst":min(rows,key=lambda x:x["macro_foreground_dice"]),
             "enhancing_miss":min(rows,key=lambda x:x["classes"]["3"]["dice"] or 0)}
    fp_case=max(audits["b1"],key=lambda x:x["tumor_free_predicted_foreground_voxels"])
    choices["false_positive"]=bykey[(fp_case["patient"],fp_case["previous_timepoint"],fp_case["current_timepoint"])]
    models={mode:load_model(mode,config)[0] for mode in ("b1","b2")}
    caches={mode:VolumeCache(ROOT) for mode in ("b1","b2")}
    for name,row in choices.items():
        key=(row["patient"],row["previous_timepoint"],row["current_timepoint"])
        pair=lookup[key]
        gt,_,_=read_native_mask(pair["patient"],pair["current_timepoint"])
        prev_gt,_,_=read_native_mask(pair["patient"],pair["previous_timepoint"])
        predictions={mode:predict_visit(models[mode],mode,pair["patient"],pair["current_timepoint"],pair["previous_timepoint"],caches[mode],config)[0] for mode in models}
        if name=="false_positive":
            free=np.count_nonzero(gt>0,axis=(0,1))==0
            fp_counts=np.count_nonzero((predictions["b1"]>0)&(gt==0),axis=(0,1))
            fp_counts[~free]=0
            z=int(np.argmax(fp_counts))
        else:
            z=int(np.argmax(np.count_nonzero(gt>0,axis=(0,1))))
        current=caches["b1"].get(pair["patient"],pair["current_timepoint"])["volumes"][0][:,:,z]
        previous=caches["b1"].get(pair["patient"],pair["previous_timepoint"])["volumes"][0][:,:,z]
        images=[previous,current,current,current,current]
        masks=[prev_gt[:,:,z],np.zeros_like(gt[:,:,z]),gt[:,:,z],prev_gt[:,:,z],predictions["b1"][:,:,z]]
        titles=["Previous MRI + GT","Current MRI","Current GT","B0 persistence","B1 prediction"]
        fig,axes=plt.subplots(2,3,figsize=(12,8))
        for ax,image,mask,title in zip(axes.flat,images,masks,titles):overlay(ax,image,mask,title)
        overlay(axes.flat[5],current,predictions["b2"][:,:,z],"B2 prediction")
        fig.suptitle(f"{name.replace('_',' ').title()} validation example • slice {z}")
        fig.legend(handles=[Patch(facecolor=COLORS[k],label=f"{k}: {LABEL_NAMES[k]}") for k in range(1,5)],
                   loc="lower center",ncol=4,bbox_to_anchor=(.5,-.015),frameon=False)
        save(f"overlay_{name}.png")


def main():
    assert_storage();FIGURES.mkdir(parents=True,exist_ok=True)
    histories={mode:json.loads((PRIVATE/f"{mode}_history.json").read_text()) for mode in ("b1","b2")}
    summary=json.loads((PRIVATE/"final_summary.json").read_text())
    cases=json.loads((PRIVATE/"final_cases.json").read_text())
    audits=json.loads((PRIVATE/"final_audits.json").read_text())
    config=json.loads(Path("configs/day4_baselines.json").read_text())
    line_plots(histories);metric_plots(summary,cases,audits);overlay_cases(cases,config,audits)
    print(json.dumps({"figures":[p.name for p in sorted(FIGURES.glob("*.png"))]}))


if __name__ == "__main__":main()
