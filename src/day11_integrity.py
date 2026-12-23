"""Exact-file integrity audit and leakage-resistant grouped folds for Day 11.

The public CLI writes patient-level match details and fold membership only under
the Git-ignored reports/day11_private directory. Its stdout is aggregate only.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import random
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path

NAME = re.compile(r"^(PatientID_\d+)_Timepoint_(\d+)_(brain_t1c|brain_t1n|brain_t2f|brain_t2w|tumorMask)\.nii\.gz$")


def parse_nifti_name(name: str) -> dict:
    match = NAME.match(name)
    if not match:
        raise ValueError(f"not a recognized MU-Glioma-Post NIfTI filename: {name}")
    patient, timepoint, modality = match.groups()
    return {"patient": patient, "timepoint": int(timepoint), "modality": modality}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def exact_duplicate_groups(root: Path) -> list[list[Path]]:
    """Find byte-identical, non-empty NIfTI files without decoding images."""
    by_size: dict[int, list[Path]] = defaultdict(list)
    for path in Path(root).rglob("*.nii.gz"):
        if path.is_file() and path.stat().st_size > 0:
            by_size[path.stat().st_size].append(path)
    by_hash: dict[tuple[int, str], list[Path]] = defaultdict(list)
    for size, paths in by_size.items():
        if len(paths) < 2:
            continue
        for path in paths:
            by_hash[(size, sha256_file(path))].append(path)
    return [sorted(paths) for paths in by_hash.values() if len(paths) > 1]


def records_for_groups(groups: list[list[Path]]) -> list[dict]:
    records = []
    for group in groups:
        for a, b in itertools.combinations(group, 2):
            ra, rb = parse_nifti_name(a.name), parse_nifti_name(b.name)
            records.append({"a": ra, "b": rb, "size_bytes": a.stat().st_size,
                            "sha256": sha256_file(a)})
    return records


def patient_components(patient_ids, duplicate_records) -> list[set[str]]:
    """Connected components induced by exact files shared across patient IDs."""
    parent = {p: p for p in patient_ids}

    def find(x):
        parent.setdefault(x, x)
        if parent[x] != x:
            parent[x] = find(parent[x])
        return parent[x]

    def union(a, b):
        a, b = find(a), find(b)
        if a != b:
            # Stable roots make generated grouping independent of filesystem order.
            lo, hi = sorted((a, b))
            parent[hi] = lo

    for row in duplicate_records:
        a, b = row["a"]["patient"], row["b"]["patient"]
        if a != b:
            union(a, b)
    groups: dict[str, set[str]] = defaultdict(set)
    for patient in list(parent):
        groups[find(patient)].add(patient)
    return sorted((g for g in groups.values() if len(g) > 1), key=lambda g: tuple(sorted(g)))


def partition_violations(partitions: dict[str, set[str]], components: list[set[str]]) -> list[dict]:
    """Return linked patient groups assigned to more than one partition."""
    label = {patient: name for name, patients in partitions.items() for patient in patients}
    return [{"patients": sorted(group & label.keys()),
             "partitions": sorted({label[p] for p in group if p in label})}
            for group in components if len({label[p] for p in group if p in label}) > 1]


def grouped_folds(pairs, components, historical_lockbox, *, n_folds=5, seed=20261223,
                  excluded_visits=()):
    """Protect old lockbox patients and their aliases; assign remaining groups to CV folds.

    `pairs` uses the Day 6 schema. Linked members never cross quarantine/fold or
    fold/fold boundaries. Excluded visits are (patient, timepoint) tuples.
    """
    excluded_visits = set(excluded_visits)
    usable_pairs = [p for p in pairs if p.get("time_eligible") and
                    (p["patient"], p["previous_timepoint"]) not in excluded_visits and
                    (p["patient"], p["current_timepoint"]) not in excluded_visits]
    pair_counts = Counter(p["patient"] for p in usable_pairs)
    active = set(pair_counts)
    quarantine = active & set(historical_lockbox)
    for group in components:
        if group & quarantine:
            quarantine |= group & active
    development = active - quarantine

    units, assigned = [], set()
    for group in components:
        unit = group & development
        if unit:
            units.append(unit)
            assigned |= unit
    units.extend({p} for p in sorted(development - assigned))
    rng = random.Random(seed)
    rng.shuffle(units)
    units.sort(key=lambda unit: -sum(pair_counts[p] for p in unit))
    folds = [set() for _ in range(n_folds)]
    loads = [0] * n_folds
    for unit in units:
        index = min(range(n_folds), key=lambda i: (loads[i], len(folds[i]), i))
        folds[index] |= unit
        loads[index] += sum(pair_counts[p] for p in unit)

    partitions = {"historical_test_quarantine": quarantine}
    partitions.update({f"fold_{i}": fold for i, fold in enumerate(folds)})
    violations = partition_violations(partitions, components)
    if violations:
        raise AssertionError("duplicate-linked patients cross partitions")
    excluded_pair_count = sum(bool(p.get("time_eligible")) and
        ((p["patient"], p["previous_timepoint"]) in excluded_visits or
         (p["patient"], p["current_timepoint"]) in excluded_visits) for p in pairs)
    return {"seed": seed, "folds": [sorted(f) for f in folds],
            "historical_test_quarantine": sorted(quarantine),
            "excluded_suspect_pairs": excluded_pair_count,
            "eligible_pairs_after_visit_exclusion": len(usable_pairs),
            "eligible_patients_after_visit_exclusion": len(active),
            "development_pairs": sum(pair_counts[p] for p in development),
            "development_patients": len(development),
            "development_identity_groups": len(units),
            "historical_quarantine_pairs": sum(pair_counts[p] for p in quarantine),
            "historical_quarantine_patients": len(quarantine),
            "fold_pair_counts": [sum(pair_counts[p] for p in f) for f in folds],
            "fold_patient_counts": [len(f) for f in folds],
            "folds_are_cv_not_independent_test": True}


def classify_records(records, partitions):
    """Return aggregate file-match counts by old partition, without IDs."""
    counts = Counter()
    visits = defaultdict(set)
    patient_links = defaultdict(set)
    for row in records:
        a, b = row["a"], row["b"]
        if a["patient"] == b["patient"]:
            counts["same_patient_cross_modality" if a["modality"] != b["modality"] else "same_patient_same_modality"] += 1
            continue
        pa = partitions.get(a["patient"], "outside")
        pb = partitions.get(b["patient"], "outside")
        key = "/".join(sorted((pa, pb)))
        counts[f"file_matches:{key}"] += 1
        visits[key].add(tuple(sorted(((a["patient"], a["timepoint"]), (b["patient"], b["timepoint"])))) )
        patient_links[key].add(tuple(sorted((a["patient"], b["patient"]))))
    return {"file_matches_by_partition": dict(counts),
            "visit_links_by_partition": {k: len(v) for k, v in visits.items()},
            "patient_links_by_partition": {k: len(v) for k, v in patient_links.items()}}


def clinical_metadata_summary(records, workbook_path):
    """Compare available de-identified workbook fields for linked patient IDs."""
    from openpyxl import load_workbook
    workbook = load_workbook(workbook_path, read_only=True, data_only=True)
    sheet = workbook["MU Glioma Post"]
    rows = sheet.iter_rows(values_only=True)
    headers = [str(x or "").strip() for x in next(rows)]
    patient_rows = {str(row[0]): row for row in rows
                    if row and isinstance(row[0], str) and row[0].startswith("PatientID_")}
    workbook.close()
    demographic_fields = ("Sex at Birth", "Race", "Age at diagnosis",
                          "Primary Diagnosis", "Grade of Primary Brain Tumor")
    field_idx = {name: headers.index(name) for name in demographic_fields if name in headers}
    same, different, missing = Counter(), Counter(), Counter()
    pairs = {}
    for match in records:
        a, b = match["a"], match["b"]
        pa, pb = a["patient"], b["patient"]
        if pa == pb:
            continue
        pair = tuple(sorted((pa, pb)))
        pairs[pair] = pair
    for pa, pb in pairs:
        for name, index in field_idx.items():
            va, vb = patient_rows.get(pa, ()), patient_rows.get(pb, ())
            va = va[index] if index < len(va) else None
            vb = vb[index] if index < len(vb) else None
            if va is None or vb is None or va == "" or vb == "":
                missing[name] += 1
            elif va == vb:
                same[name] += 1
            else:
                different[name] += 1
    days_same = days_different = days_missing = 0
    timepoint_same = timepoint_different = 0
    for match in records:
        a, b = match["a"], match["b"]
        if a["patient"] == b["patient"]:
            continue
        if a["timepoint"] == b["timepoint"]:
            timepoint_same += 1
        else:
            timepoint_different += 1
        day_cols = []
        for tp in (a["timepoint"], b["timepoint"]):
            candidates = [i for i, h in enumerate(headers) if f"(Timepoint_{tp})" in h]
            day_cols.append(candidates[0] if candidates else None)
        ra, rb = patient_rows.get(a["patient"], ()), patient_rows.get(b["patient"], ())
        da = ra[day_cols[0]] if day_cols[0] is not None and day_cols[0] < len(ra) else None
        db = rb[day_cols[1]] if day_cols[1] is not None and day_cols[1] < len(rb) else None
        if da is None or db is None or da == "" or db == "":
            days_missing += 1
        elif da == db:
            days_same += 1
        else:
            days_different += 1
    return {"linked_patient_pairs": len(pairs),
            "clinical_patient_rows": len(patient_rows),
            "demographic_fields_compared": {"same": dict(same), "different": dict(different),
                                             "missing": dict(missing)},
            "matched_file_clinical_day": {"same": days_same, "different": days_different,
                                          "missing": days_missing},
            "matched_file_timepoint_index": {"same": timepoint_same, "different": timepoint_different}}


def nifti_header_summary(groups):
    """Compare NIfTI headers only; do not materialize image volumes."""
    import nibabel as nib
    matched_pairs = geometry_disagreements = 0
    extension_records = nonempty_description = 0
    for group in groups:
        headers = []
        for path in group:
            image = nib.load(str(path), mmap=False)
            h = image.header
            headers.append((tuple(image.shape), tuple(h.get_zooms()), h.get_xyzt_units(),
                            int(h["qform_code"]), int(h["sform_code"]),
                            image.affine.copy()))
            extension_records += len(h.extensions)
            nonempty_description += bool(bytes(h["descrip"]).strip(b"\x00 "))
        for left, right in itertools.combinations(headers, 2):
            matched_pairs += 1
            if left[:5] != right[:5] or not (left[5] == right[5]).all():
                geometry_disagreements += 1
    return {"duplicate_file_pairs_header_checked": matched_pairs,
            "geometry_disagreements": geometry_disagreements,
            "nifti_extension_records": extension_records,
            "nonempty_description_headers": nonempty_description}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/raw/MU-Glioma-Post"))
    parser.add_argument("--pairs", type=Path, default=Path("reports/day6_private/pairs.json"))
    parser.add_argument("--split", type=Path, default=Path("reports/day6_private/split.json"))
    parser.add_argument("--clinical", type=Path,
                        default=Path("data/metadata/MU-Glioma-Post_ClinicalData-July2025.xlsx"))
    parser.add_argument("--output-dir", type=Path, default=Path("reports/day11_private"))
    parser.add_argument("--config", type=Path, default=Path("configs/day11_integrity.json"))
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    free = shutil.disk_usage(args.root).free / 2**30
    min_free = float(config["minimum_free_gib"])
    if free < min_free:
        raise SystemExit(f"need {min_free:.1f} GiB free; found {free:.2f} GiB")
    pairs = json.loads(args.pairs.read_text())
    old = json.loads(args.split.read_text())
    groups = exact_duplicate_groups(args.root)
    records = records_for_groups(groups)
    from audit_dataset import clinical_days
    from day6_data import build_pairs, complete_visits
    visit_map, incomplete = complete_visits(args.root)
    all_pairs = build_pairs(visit_map, clinical_days(args.clinical))
    timed_pairs = [p for p in all_pairs if p["time_eligible"]]
    patients = {p["patient"] for p in pairs}
    components = patient_components(patients, records)
    fold_of = {p: f"fold_{i}" for i, fold in enumerate(old["folds"]) for p in fold}
    fold_of.update({p: "historical_lockbox" for p in old["lockbox"]})
    old2 = json.loads(Path("reports/day2_private/splits.json").read_text())
    pilot_of = {p: "pilot_train" for p in old2["train"]}
    pilot_of.update({p: "pilot_validation" for p in old2["validation"]})
    pilot_of.update({p: "pilot_test" for p in old2["test"]})
    summary = {"raw_nifti_files": sum(1 for p in args.root.rglob("*.nii.gz") if p.is_file()),
               "complete_patient_ids": len(visit_map),
               "complete_visits": sum(map(len, visit_map.values())),
               "incomplete_visits": len(incomplete), "observed_adjacent_pairs": len(all_pairs),
               "timed_adjacent_pairs": len(timed_pairs),
               "patients_with_timed_pairs": len({p["patient"] for p in timed_pairs}),
               "duplicate_file_groups": len(groups), "file_match_pairs": len(records),
               "nifti_headers": nifti_header_summary(groups),
               "linked_patient_components": len(components),
               "linked_patient_ids": sum(map(len, components)),
               "identity_group_reduction": sum(len(g)-1 for g in components),
               "clinical_metadata": clinical_metadata_summary(records, args.clinical),
               "day2_pilot_partition_matches": classify_records(records, pilot_of),
               **classify_records(records, fold_of)}
    # The detailed file links and patient-level fold are deliberately private.
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir/"file_matches.json").write_text(json.dumps(records, indent=2)+"\n")
    plan = grouped_folds(pairs, components, old["lockbox"],
                         n_folds=int(config["folds"]), seed=int(config["seed"]),
                         excluded_visits=[(r["a"]["patient"], r["a"]["timepoint"])
                                          for r in records if r["a"]["patient"] == r["b"]["patient"]
                                          and r["a"]["modality"] != r["b"]["modality"]])
    plan["components"] = [sorted(x) for x in components]
    (args.output_dir/"grouped_split.json").write_text(json.dumps(plan, indent=2)+"\n")
    (args.output_dir/"integrity_summary.json").write_text(json.dumps(summary, indent=2)+"\n")
    print(json.dumps({"summary": summary,
                      "grouped_split_counts": {k:v for k,v in plan.items()
                                               if k not in {"folds", "components", "historical_test_quarantine"}},
                      "fold_patient_counts": plan["fold_patient_counts"],
                      "fold_pair_counts": plan["fold_pair_counts"]}, indent=2))


if __name__ == "__main__":
    main()
