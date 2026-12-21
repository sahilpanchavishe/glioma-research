"""Build longitudinal pairs, patient splits, image registration QC, and Day 2 figures."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

import nibabel as nib
import numpy as np

ROOT = Path("data/raw/MU-Glioma-Post")
PRIVATE = Path("reports/day2_private")
FIGURES = Path("figures/day2")


def make_pairs(observations):
    grouped = defaultdict(list)
    for obs in observations:
        grouped[obs["patient"]].append(obs)
    pairs = []
    for patient, visits in sorted(grouped.items()):
        visits.sort(key=lambda x: x["timepoint"])
        for previous, current in zip(visits, visits[1:]):
            a, b = previous["day_from_diagnosis"], current["day_from_diagnosis"]
            delta_days = b - a if a is not None and b is not None else None
            eligible = delta_days is not None and delta_days > 0
            entry = {"patient": patient, "previous_timepoint": previous["timepoint"],
                     "current_timepoint": current["timepoint"],
                     "previous_day_from_diagnosis": a, "current_day_from_diagnosis": b,
                     "elapsed_days": delta_days, "time_eligible": eligible,
                     "exclusion_reason": None if eligible else ("missing_scan_day" if delta_days is None else "nonpositive_interval"),
                     "previous_modalities": previous["modalities"], "current_modalities": current["modalities"]}
            for label in range(1, 5):
                va = previous["label_volume_ml"].get(str(label), 0.0)
                vb = current["label_volume_ml"].get(str(label), 0.0)
                entry[f"label_{label}_previous_ml"] = va
                entry[f"label_{label}_current_ml"] = vb
                entry[f"label_{label}_change_ml"] = round(vb - va, 6)
            for suffix, obs in (("previous", previous), ("current", current)):
                entry[f"{suffix}_total_labels_1_3_ml"] = obs["labels_1_3_ml"]
            entry["total_labels_1_3_change_ml"] = round(current["labels_1_3_ml"] - previous["labels_1_3_ml"], 6)
            pairs.append(entry)
    return pairs


def grouped_splits(observations, seed=20261221):
    patients = sorted({o["patient"] for o in observations})
    patients.sort(key=lambda p: hashlib.sha256(f"{seed}:{p}".encode()).hexdigest())
    n = len(patients)
    n_train, n_val = round(0.68 * n), round(0.16 * n)
    return {"seed": seed, "train": patients[:n_train], "validation": patients[n_train:n_train+n_val],
            "test": patients[n_train+n_val:]}


def ncc(a, b, valid):
    if valid.sum() < 100:
        return float("nan")
    x, y = a[valid].astype(np.float64), b[valid].astype(np.float64)
    x -= x.mean(); y -= y.mean()
    den = math.sqrt(float(np.dot(x, x) * np.dot(y, y)))
    return float(np.dot(x, y) / den) if den else float("nan")


def alignment_metrics(a, b, spacing=4.0):
    brain_a = np.isfinite(a) & (a > 0)
    brain_b = np.isfinite(b) & (b > 0)
    intersection = brain_a & brain_b
    dice = 2 * intersection.sum() / (brain_a.sum() + brain_b.sum())
    ca = np.argwhere(brain_a).mean(axis=0)
    cb = np.argwhere(brain_b).mean(axis=0)
    return {"brain_dice": float(dice), "centroid_distance_mm": float(np.linalg.norm((ca-cb)*spacing)),
            "t1n_ncc": ncc(a, b, intersection)}


def registration_qc(pairs):
    scans = {}
    affines = {}
    qc = []
    for pair in pairs:
        patient = pair["patient"]
        for t in (pair["previous_timepoint"], pair["current_timepoint"]):
            key = (patient, t)
            if key not in scans:
                p = ROOT / patient / f"Timepoint_{t}" / f"{patient}_Timepoint_{t}_brain_t1n.nii.gz"
                image = nib.load(str(p))
                scans[key] = np.asarray(image.dataobj[::4, ::4, ::4], dtype=np.float32)
                affines[key] = image.affine
        a, b = (patient, pair["previous_timepoint"]), (patient, pair["current_timepoint"])
        metrics = alignment_metrics(scans[a], scans[b])
        corners = np.array([[0, 0, 0, 1], [239, 239, 154, 1]], dtype=np.float64).T
        world_a, world_b = affines[a] @ corners, affines[b] @ corners
        metrics["max_corner_displacement_mm"] = float(np.max(np.linalg.norm(world_a[:3] - world_b[:3], axis=0)))
        qc.append({"patient": patient, "previous_timepoint": a[1], "current_timepoint": b[1], **metrics})
    return qc


def save_figures(observations, pairs, qc):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIGURES.mkdir(parents=True, exist_ok=True)
    tumor = [o["labels_1_3_ml"] for o in observations]
    gaps = [p["elapsed_days"] for p in pairs if p["time_eligible"]]
    changes = [p["total_labels_1_3_change_ml"] for p in pairs]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), constrained_layout=True)
    for ax, values, title, xlabel in zip(axes, (tumor, gaps, changes),
                                        ("Tumor labels 1–3", "Elapsed scan gap", "Volume change"),
                                        ("mL", "days", "mL (current − previous)")):
        ax.hist(values, bins=12, edgecolor="black", color="#4c78a8")
        ax.set_title(title); ax.set_xlabel(xlabel); ax.set_ylabel("Count")
    fig.savefig(FIGURES / "cohort_distributions.png", dpi=130)
    plt.close(fig)

    grouped = defaultdict(list)
    for obs in observations:
        grouped[obs["patient"]].append(obs)
    selected = sorted(grouped, key=lambda p: (-len(grouped[p]), p))[:4]
    fig, ax = plt.subplots(figsize=(7, 4), constrained_layout=True)
    for patient in selected:
        visits = sorted(grouped[patient], key=lambda x: x["timepoint"])
        x = [v["day_from_diagnosis"] for v in visits if v["day_from_diagnosis"] is not None]
        y = [v["labels_1_3_ml"] for v in visits if v["day_from_diagnosis"] is not None]
        ax.plot(x, y, marker="o", label=patient)
    ax.set(xlabel="Days from diagnosis", ylabel="Labels 1–3 volume (mL)", title="Example patient trajectories")
    ax.legend(fontsize=8)
    fig.savefig(FIGURES / "patient_trajectories.png", dpi=130)
    plt.close(fig)

    ordered = sorted(qc, key=lambda q: q["brain_dice"])
    examples = [ordered[0], ordered[len(ordered)//2]]
    fig, axes = plt.subplots(2, 3, figsize=(11, 7), constrained_layout=True)
    for row, q in enumerate(examples):
        patient, prev, curr = q["patient"], q["previous_timepoint"], q["current_timepoint"]
        images = []
        for t in (prev, curr):
            p = ROOT / patient / f"Timepoint_{t}" / f"{patient}_Timepoint_{t}_brain_t2f.nii.gz"
            images.append(nib.load(str(p)))
        mask_path = ROOT / patient / f"Timepoint_{curr}" / f"{patient}_Timepoint_{curr}_tumorMask.nii.gz"
        mask_image = nib.load(str(mask_path))
        mask = np.asarray(mask_image.dataobj)
        z = int(np.argmax(np.count_nonzero(mask, axis=(0, 1))))
        a, b = [np.rot90(np.asarray(im.dataobj[:, :, z], dtype=np.float32)) for im in images]
        m = np.rot90(mask[:, :, z])
        lo, hi = np.percentile(b[b > 0], (1, 99))
        for j, plane in enumerate((a, b)):
            axes[row, j].imshow(plane, cmap="gray", vmin=lo, vmax=hi)
            axes[row, j].set_title(f"{patient} TP{prev if j == 0 else curr} T2 FLAIR")
            axes[row, j].axis("off")
        axes[row, 2].imshow(a, cmap="Reds", alpha=0.5, vmin=lo, vmax=hi)
        axes[row, 2].imshow(b, cmap="Blues", alpha=0.5, vmin=lo, vmax=hi)
        axes[row, 2].contour(m > 0, levels=[0.5], colors="yellow", linewidths=0.6)
        axes[row, 2].set_title(f"Overlay; brain Dice {q['brain_dice']:.3f}")
        axes[row, 2].axis("off")
    fig.savefig(FIGURES / "longitudinal_registration_overlays.png", dpi=130)
    plt.close(fig)

    obs = observations[0]
    patient, t = obs["patient"], obs["timepoint"]
    p = ROOT / patient / f"Timepoint_{t}" / f"{patient}_Timepoint_{t}_brain_t2f.nii.gz"
    scan = np.asarray(nib.load(str(p)).dataobj, dtype=np.float32)
    z = scan.shape[2]//2
    valid = np.isfinite(scan) & (scan != 0)
    mean, std = float(scan[valid].mean()), float(scan[valid].std())
    before = np.rot90(scan[:, :, z]); after = np.rot90(np.where(scan[:, :, z] != 0, (scan[:, :, z]-mean)/max(std, 1e-6), 0))
    fig, axes = plt.subplots(1, 2, figsize=(7, 4), constrained_layout=True)
    for ax, plane, title in zip(axes, (before, after), ("Raw T2 FLAIR", "Nonzero-region Z-score")):
        ax.imshow(plane, cmap="gray"); ax.set_title(title); ax.axis("off")
    fig.savefig(FIGURES / "before_after_normalization.png", dpi=130)
    plt.close(fig)


def write_report(observations, pairs, qc, splits):
    eligible = [p for p in pairs if p["time_eligible"]]
    dice = [q["brain_dice"] for q in qc]
    corr = [q["t1n_ncc"] for q in qc]
    centroid = [q["centroid_distance_mm"] for q in qc]
    changes = [p["total_labels_1_3_change_ml"] for p in eligible]
    report = f"""# Day 2 preprocessing and temporal pilot

## Official mask definitions

The [TCIA MU-Glioma-Post collection](https://www.cancerimagingarchive.net/collection/mu-glioma-post/) and the [dataset paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC12635165/) define label 1 as nonenhancing tumor core (NETC), 2 as surrounding nonenhancing FLAIR hyperintensity (SNFH; infiltrative tumor **and** vasogenic edema), 3 as enhancing tissue (ET), and 4 as resection cavity (RC). Background is 0. These agree with the local workbook in broad terms, but label 2 is not a pure tumor compartment. The source segmentations were produced by an automated pipeline and refined; local labels must not be treated as independent clinical ground truth. The manifest records every compartment separately and the sum of labels 1–3 only as a descriptive mask-derived measure.

## Temporal manifest and splits

- {len(observations)} visits from {len(splits['train'])+len(splits['validation'])+len(splits['test'])} downloaded patients yield {len(pairs)} adjacent **observed** visit pairs. Missing intervening nominal timepoints are not synthesized.
- {len(eligible)} pairs have positive elapsed days and are eligible for time-aware experiments. {len(pairs)-len(eligible)} are excluded because a clinical scan day is missing; see the Git-ignored `reports/day2_private/exclusions.csv`. Untimed pairs remain in the descriptive manifest.
- Pilot patient split (seed {splits['seed']}): train {len(splits['train'])}, validation {len(splits['validation'])}, test {len(splits['test'])} patients. All visits and pairs for a patient stay in one partition. Use `filter_partition` before constructing a loader. These are development splits only; with 25 patients they cannot support a publication-grade test estimate.
- Each pair stores visit identifiers, days from diagnosis, elapsed days, individual label 1–4 volumes and changes, and labels 1–3 total change in `reports/day2_private/pairs.csv` and `.json`.

## Longitudinal registration quality

All pairwise T1-native affines map the two grid corners to the same world coordinates (maximum displacement {max(q['max_corner_displacement_mm'] for q in qc):.3f} mm). This confirms a common coordinate grid but does not prove anatomical registration. On T1-native images downsampled every fourth voxel, nonzero-brain Dice is median {statistics.median(dice):.3f} (range {min(dice):.3f}–{max(dice):.3f}); brain centroid separation is median {statistics.median(centroid):.2f} mm (maximum {max(centroid):.2f}); and within-overlap intensity normalized cross-correlation is median {statistics.median(corr):.3f} (minimum {min(corr):.3f}). These metrics are sensitive to changing brain extraction, anatomy, treatment effects, and intensity; they are QC signals, not registration error bounds. The ignored registration overlay shows the lowest-Dice and median-Dice pairs for review. No new registration transform was estimated or applied.

## Preprocessing and loader

`src/preprocessing.py` lazily opens compressed NIfTI proxies, computes per-visit/per-modality nonzero-region Z-score statistics, extracts three adjacent axial slices from each of four modalities (12 channels), converts the local LPS storage to RAS display orientation, and resizes masks with nearest-neighbour interpolation. It retains scalar statistics, not full MRI arrays. Single-visit and eligible-pair PyTorch datasets use `num_workers=0` to avoid duplicate volume reads and memory pressure. The pilot output is 128 × 128 pixels. Original data stay untouched; no persistent preprocessed volume cache is written.

## Exploratory figures

Git-ignored `figures/day2/` contains cohort volume, temporal gap and change distributions; example patient trajectories; longitudinal image/segmentation overlays; and a raw-versus-normalized comparison. These are descriptive views of the downloaded subset.

## MPS pilot and capacity estimate

The measured benchmark and estimates are written below by `src/benchmark_mps.py` after execution.

## Limitations and next decision

The sample has only 25 patients and includes missing dates, absent visits, changing post-treatment tissue, and possible residual longitudinal misregistration. Use patient-grouped evaluation, keep label 2 and cavity 4 separate, and treat temporal QC as an input reliability signal. The next modeling step should start with the small 2.5D U-Net configuration and on-demand slices, then validate paired-input registration and calibration on a larger, fully downloaded cohort before publication claims.
"""
    Path("reports/day2_preprocessing.md").write_text(report)


def main():
    audit = json.loads(Path("reports/day1_private/audit.json").read_text())
    observations = audit["observations"]
    pairs = make_pairs(observations)
    splits = grouped_splits(observations)
    qc = registration_qc(pairs)
    PRIVATE.mkdir(parents=True, exist_ok=True)
    (PRIVATE / "pairs.json").write_text(json.dumps(pairs, indent=2) + "\n")
    (PRIVATE / "splits.json").write_text(json.dumps(splits, indent=2) + "\n")
    (PRIVATE / "registration_qc.json").write_text(json.dumps(qc, indent=2) + "\n")
    for name, rows in (("pairs.csv", pairs), ("exclusions.csv", [p for p in pairs if not p["time_eligible"]])):
        with (PRIVATE / name).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(pairs[0]))
            writer.writeheader(); writer.writerows(rows)
    save_figures(observations, pairs, qc)
    write_report(observations, pairs, qc, splits)
    print(json.dumps({"pairs": len(pairs), "eligible": sum(p["time_eligible"] for p in pairs),
                      "qc_pairs": len(qc), "split_patients": {k: len(v) for k, v in splits.items() if isinstance(v, list)}}))


if __name__ == "__main__":
    main()
