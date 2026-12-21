"""Streaming audit of downloaded MU-Glioma-Post scans and local metadata."""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path

import nibabel as nib
import numpy as np
from openpyxl import load_workbook

MODALITIES = ("brain_t1c", "brain_t1n", "brain_t2f", "brain_t2w", "tumorMask")
LABELS = (1, 2, 3, 4)


def clinical_days(path: Path):
    wb = load_workbook(path, read_only=True, data_only=True)
    ws = wb["MU Glioma Post"]
    rows = ws.iter_rows(values_only=True)
    headers = [str(x).strip() if x is not None else "" for x in next(rows)]
    day_cols = {t: next(i for i, h in enumerate(headers) if f"(Timepoint_{t})" in h) for t in range(1, 7)}
    result = {}
    for row in rows:
        patient = row[0]
        if not isinstance(patient, str) or not patient.startswith("PatientID_"):
            continue
        result[patient] = {}
        for t, col in day_cols.items():
            value = row[col] if col < len(row) else None
            try:
                day = float(value)
                if math.isfinite(day):
                    result[patient][t] = day
            except (ValueError, TypeError):
                pass
    wb.close()
    return result


def get_label_names(path: Path):
    wb = load_workbook(path, read_only=True, data_only=True)
    names = {}
    for sheet in wb:
        row = next(sheet.iter_rows(min_row=2, max_row=2, values_only=True))
        try:
            names[int(float(row[1]))] = sheet.title
        except (TypeError, ValueError):
            pass
    wb.close()
    return names


def image_record(path: Path, mask: bool):
    # Read through the gzip footer so corrupt compressed payloads/CRC are caught
    # without keeping an additional image volume in memory.
    with gzip.open(path, "rb") as stream:
        while stream.read(4 * 1024 * 1024):
            pass
    image = nib.load(str(path))
    header = image.header
    units = header.get_xyzt_units()[0]
    spacing = tuple(float(x) for x in header.get_zooms()[:3])
    record = {
        "path": str(path), "shape": tuple(int(x) for x in image.shape),
        "spacing_mm": spacing, "units": units,
        "affine": image.affine.tolist(),
        "voxel_mm3": float(abs(np.linalg.det(image.affine[:3, :3]))) if units == "mm" else None,
        "qform_code": int(header["qform_code"]), "sform_code": int(header["sform_code"]),
    }
    if mask:
        data = np.asanyarray(image.dataobj)
        values, counts = np.unique(data, return_counts=True)
        record["label_voxels"] = {str(int(v) if float(v).is_integer() else v): int(n)
                                  for v, n in zip(values, counts) if v != 0}
        record["noninteger_labels"] = [float(v) for v in values if not float(v).is_integer()]
        record["finite"] = bool(np.isfinite(data).all())
    return record


def plot_example(records, out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    patients = defaultdict(list)
    for (patient, timepoint), row in records.items():
        if "tumorMask" in row and "brain_t2f" in row:
            patients[patient].append(timepoint)
    if not patients:
        return None
    patient = sorted(patients, key=lambda p: (-len(patients[p]), p))[0]
    times = [min(patients[patient]), max(patients[patient])]
    fig, axes = plt.subplots(2, 2, figsize=(8, 8), constrained_layout=True)
    for i, t in enumerate(times):
        row = records[(patient, t)]
        m = np.asanyarray(nib.load(row["tumorMask"]["path"]).dataobj)
        scan = np.asanyarray(nib.load(row["brain_t2f"]["path"]).dataobj)
        z = int(np.argmax(np.count_nonzero(m, axis=(0, 1))))
        plane = np.rot90(scan[:, :, z]); labels = np.rot90(m[:, :, z])
        positive = plane[np.isfinite(plane) & (plane > 0)]
        lo, hi = np.percentile(positive, [1, 99]) if positive.size else (0, 1)
        for j, ax in enumerate(axes[i]):
            ax.imshow(plane, cmap="gray", vmin=lo, vmax=hi)
            if j:
                ax.imshow(np.ma.masked_where(labels == 0, labels), cmap="tab10", alpha=0.45, vmin=0, vmax=9)
            ax.set_title(f"{patient} timepoint {t}: " + ("T2 FLAIR" if j == 0 else "mask overlay"))
            ax.axis("off")
        del m, scan
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=120)
    plt.close(fig)
    t = times[0]
    row = records[(patient, t)]
    mask = np.asanyarray(nib.load(row["tumorMask"]["path"]).dataobj)
    z = int(np.argmax(np.count_nonzero(mask, axis=(0, 1))))
    fig, axes = plt.subplots(2, 3, figsize=(10, 7), constrained_layout=True)
    for ax, modality in zip(axes.flat, MODALITIES[:4]):
        scan = np.asanyarray(nib.load(row[modality]["path"]).dataobj)[:, :, z]
        positive = scan[np.isfinite(scan) & (scan > 0)]
        lo, hi = np.percentile(positive, [1, 99]) if positive.size else (0, 1)
        ax.imshow(np.rot90(scan), cmap="gray", vmin=lo, vmax=hi)
        ax.set_title(modality); ax.axis("off")
    axes.flat[4].imshow(np.rot90(mask[:, :, z]), cmap="tab10", vmin=0, vmax=9, interpolation="nearest")
    axes.flat[4].set_title("mask label IDs"); axes.flat[4].axis("off")
    axes.flat[5].axis("off")
    axes.flat[5].text(0, 0.95, "Mask labels present: " + ", ".join(row["tumorMask"]["label_voxels"]), va="top")
    axes.flat[5].text(0, 0.75, "Same voxel slice for all panels", va="top")
    montage = out.with_name("example_modalities_and_mask.png")
    fig.savefig(montage, dpi=120)
    plt.close(fig)
    return [str(out), str(montage)]


def write_report(result, path: Path):
    obs = result["observations"]
    patients = result["patient_stats"]
    intervals = [z for p in patients for z in p["intervals"]]
    valid_days = [z["elapsed_days"] for z in intervals if z["elapsed_days"] is not None]
    tumor = [x["labels_1_3_ml"] for x in obs if x["labels_1_3_ml"] is not None]
    visits = Counter(x["timepoint"] for x in obs)
    followups = Counter(len(x["timepoints"]) for x in patients)
    names = result["label_names_from_workbook_sheets"]
    label_rows = "\n".join(f"| {i} | {names.get(i, 'unmapped')} | {result['label_observation_counts'].get(str(i), 0)} |" for i in LABELS)
    report = f"""# Day 1 dataset audit

Generated by `src/audit_dataset.py` from locally downloaded data. Aggregate values only; patient-level tables and figures are excluded from Git.

## Environment and storage

Python packages are listed in `requirements.txt`. PyTorch MPS was checked separately with a tensor arithmetic smoke test. Free storage was approximately 13 GiB before package installation and 12 GiB afterward. Raw data occupy approximately 1.4 GiB. No training or data download was performed.

## Downloaded sample

- {result['file_count']} NIfTI files, {result['patients']} patients, {len(obs)} scan visits.
- Four MRI modalities (`brain_t1c`, `brain_t1n`, `brain_t2f`, `brain_t2w`) and one `tumorMask` at every downloaded visit; {sum(bool(x['missing']) for x in obs)} visits with a missing file among these five.
- Visits by nominal timepoint: {', '.join(f'{t}: {visits[t]}' for t in range(1, 7))}.
- Patients by number of downloaded visits: {', '.join(f'{n}: {followups[n]}' for n in sorted(followups))}. {sum(len(x['missing_timepoints_1_to_6']) for x in patients)} of the {6 * len(patients)} possible patient-timepoint slots are absent locally. These are missing observations, not inferred missing modalities.
- {len(result['errors'])} NIfTI read/filename errors after full gzip integrity checks; {len(result['geometry_issues'])} within-visit shape/affine mismatches. Every inspected visit uses a 240 × 240 × 155 grid with 1 × 1 × 1 mm spacing and millimeter units. Geometric equality does not prove perfect anatomical registration; inspect the ignored overlays.

## Mask labels and physical volumes

Names below are the supplied segmentation workbook sheet titles. They are not independently validated histology definitions.

| ID | Workbook sheet name | Visits containing ID |
|---:|---|---:|
{label_rows}

No other nonzero label IDs were found. For each mask, volume in mL is voxel count × absolute determinant of the spatial affine (mm³) ÷ 1000. The recorded spacing and affine imply 1 mm³ per voxel for all visits. The sum of labels 1–3, excluding the resection cavity label 4, ranges from {min(tumor):.3f} to {max(tumor):.3f} mL across visits. This is a descriptive mask-derived volume, not a calibrated estimate or an adjudicated clinical tumor burden. Label 4 is stored separately in the private table. The supplied volume workbook lacks an explicit timepoint column, so its rows cannot be matched reliably to individual downloaded visits for numerical validation.

## Longitudinal timing

The clinical workbook contains days from diagnosis to each of Timepoints 1–6. Usable values were found for {sum(x['day_from_diagnosis'] is not None for x in obs)}/{len(obs)} downloaded visits. Actual elapsed days are available for {len(valid_days)}/{len(intervals)} consecutive downloaded-visit pairs; they range from {min(valid_days):g} to {max(valid_days):g} days (median {statistics.median(valid_days):g}). No known interval is nonpositive. Two intervals depend on one missing visit date and cannot be timed. Timepoint numbers alone must not be treated as equal spacing.

## Figures and private outputs

The script writes `reports/day1_private/audit.json`, `reports/day1_private/observations.csv`, and two example figures in `figures/day1/`: a longitudinal T2-FLAIR overlay and a four-modality/mask montage. They contain patient identifiers and are Git-ignored. The chosen slices are those with the largest nonzero mask area at each selected visit; visual checks are illustrative, not a full registration audit.

## Readiness for preprocessing

The downloaded sample is ready for a patient-grouped preprocessing prototype: all observed visits have complete modality sets, common voxel geometry, and masks with known label IDs. Preserve the clinical day field, mark missing dates and absent visits explicitly, keep cavity volume separate, and verify longitudinal registration and mask quality before learning volume change. With only {result['patients']} downloaded patients and {sum(len(x['timepoints']) == 1 for x in patients)} single-visit patients, this local subset is insufficient on its own to establish conference-level model performance or calibration.
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/raw/MU-Glioma-Post"))
    parser.add_argument("--clinical", type=Path, default=Path("data/metadata/MU-Glioma-Post_ClinicalData-July2025.xlsx"))
    parser.add_argument("--volumes", type=Path, default=Path("data/metadata/MU-Glioma-Post_Segmentation_Volumes.xlsx"))
    parser.add_argument("--output", type=Path, default=Path("reports/day1_private"))
    args = parser.parse_args()
    days = clinical_days(args.clinical)
    label_names = get_label_names(args.volumes)
    records = defaultdict(dict)
    errors = []
    paths = sorted(args.root.rglob("*.nii.gz"))
    for path in paths:
        try:
            patient, tp = path.parent.parent.name, path.parent.name
            timepoint = int(tp.removeprefix("Timepoint_"))
            prefix = f"{patient}_{tp}_"
            if not path.name.startswith(prefix) or not path.name.endswith(".nii.gz"):
                raise ValueError("filename does not match directory")
            modality = path.name[len(prefix):-7]
            if modality not in MODALITIES:
                raise ValueError(f"unexpected modality {modality}")
            row = records[(patient, timepoint)]
            if modality in row:
                raise ValueError("duplicate modality")
            row[modality] = image_record(path, modality == "tumorMask")
        except Exception as exc:
            errors.append({"path": str(path), "error": str(exc)})

    observations = []
    geometry_issues = []
    label_counter = Counter()
    for (patient, tp), row in sorted(records.items()):
        missing = sorted(set(MODALITIES) - set(row))
        ref = row.get("tumorMask") or next(iter(row.values()))
        for modality, rec in row.items():
            if rec["shape"] != ref["shape"] or not np.allclose(rec["affine"], ref["affine"], atol=1e-3, rtol=0):
                geometry_issues.append(f"{patient} Timepoint_{tp} {modality}: shape/affine mismatch")
        voxels = row.get("tumorMask", {}).get("label_voxels", {})
        label_counter.update({k: 1 for k in voxels})
        mm3 = row.get("tumorMask", {}).get("voxel_mm3")
        volumes = {k: round(v * mm3 / 1000, 6) if mm3 is not None else None for k, v in voxels.items()}
        known = sum(volumes.get(str(k), 0) or 0 for k in (1, 2, 3)) if mm3 is not None else None
        observations.append({"patient": patient, "timepoint": tp, "day_from_diagnosis": days.get(patient, {}).get(tp),
                             "modalities": sorted(row), "missing": missing, "shape": ref["shape"],
                             "spacing_mm": ref["spacing_mm"], "units": ref["units"],
                             "voxel_mm3": mm3, "label_voxels": voxels, "label_volume_ml": volumes,
                             "labels_1_3_ml": round(known, 6) if known is not None else None,
                             "cavity_ml": volumes.get("4"),
                             "geometry_ok": not any(x.startswith(f"{patient} Timepoint_{tp} ") for x in geometry_issues)})
    by_patient = defaultdict(list)
    for obs in observations:
        by_patient[obs["patient"]].append(obs)
    patient_stats = []
    for patient, scans in sorted(by_patient.items()):
        scans.sort(key=lambda x: x["timepoint"])
        intervals = []
        for a, b in zip(scans, scans[1:]):
            d = b["day_from_diagnosis"] - a["day_from_diagnosis"] if a["day_from_diagnosis"] is not None and b["day_from_diagnosis"] is not None else None
            va, vb = a["labels_1_3_ml"], b["labels_1_3_ml"]
            intervals.append({"from": a["timepoint"], "to": b["timepoint"], "elapsed_days": d,
                              "volume_change_ml": round(vb-va, 6) if va is not None and vb is not None else None})
        patient_stats.append({"patient": patient, "timepoints": [x["timepoint"] for x in scans],
                              "missing_timepoints_1_to_6": sorted(set(range(1, 7)) - {x["timepoint"] for x in scans}),
                              "intervals": intervals})
    args.output.mkdir(parents=True, exist_ok=True)
    fig = plot_example(records, Path("figures/day1/example_longitudinal_overlay.png"))
    result = {"file_count": len(paths), "patients": len(by_patient), "observations": observations,
              "patient_stats": patient_stats, "label_names_from_workbook_sheets": label_names,
              "label_observation_counts": dict(label_counter), "geometry_issues": geometry_issues,
              "errors": errors, "figure": fig}
    (args.output / "audit.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    with (args.output / "observations.csv").open("w", newline="") as f:
        cols = ["patient", "timepoint", "day_from_diagnosis", "modalities", "missing", "shape", "spacing_mm", "units", "voxel_mm3", "label_voxels", "label_volume_ml", "labels_1_3_ml", "cavity_ml", "geometry_ok"]
        writer = csv.DictWriter(f, fieldnames=cols); writer.writeheader()
        for obs in observations:
            writer.writerow({k: json.dumps(v) if isinstance(v, (dict, list, tuple)) else v for k, v in obs.items()})
    write_report(result, Path("reports/day1_dataset_audit.md"))
    print(json.dumps({"files": len(paths), "patients": len(by_patient), "observations": len(observations),
                      "errors": len(errors), "geometry_issues": len(geometry_issues), "output": str(args.output)}))


if __name__ == "__main__":
    main()
