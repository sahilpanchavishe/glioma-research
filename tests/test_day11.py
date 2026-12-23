"""Synthetic integrity and split tests; no patient data are read."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))

from day11_integrity import (exact_duplicate_groups, grouped_folds,
    parse_nifti_name, partition_violations, patient_components, records_for_groups)


class Day11IntegrityTests(unittest.TestCase):
    def test_filename_parsing_is_explicit(self):
        self.assertEqual(parse_nifti_name("PatientID_0001_Timepoint_2_brain_t2f.nii.gz"),
                         {"patient":"PatientID_0001", "timepoint":2, "modality":"brain_t2f"})
        with self.assertRaises(ValueError):
            parse_nifti_name("PatientID_0001_Timepoint_2_scan.nii.gz")

    def test_exact_duplicates_link_patient_groups_but_not_modalities(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            a = root/"PatientID_0001"/"Timepoint_1"/"PatientID_0001_Timepoint_1_brain_t1c.nii.gz"
            b = root/"PatientID_0002"/"Timepoint_2"/"PatientID_0002_Timepoint_2_brain_t1c.nii.gz"
            c = root/"PatientID_0001"/"Timepoint_1"/"PatientID_0001_Timepoint_1_brain_t1n.nii.gz"
            for p in (a,b,c):
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(b"same synthetic bytes")
            groups = exact_duplicate_groups(root)
            records = records_for_groups(groups)
            comps = patient_components(["PatientID_0001", "PatientID_0002", "PatientID_0003"], records)
            self.assertEqual(len(groups), 1)
            self.assertEqual(comps, [{"PatientID_0001", "PatientID_0002"}])

    def test_linked_patients_never_cross_fold_or_quarantine(self):
        pairs = []
        for patient in "ABCDEF":
            pairs.extend([{"patient":patient,"previous_timepoint":1,"current_timepoint":2,"time_eligible":True}]*2)
        components = [{"A", "B"}, {"C", "D"}]
        plan = grouped_folds(pairs, components, {"F"}, n_folds=3, seed=4)
        self.assertEqual(plan, grouped_folds(pairs, components, {"F"}, n_folds=3, seed=4))
        partitions = {"historical":set(plan["historical_test_quarantine"])}
        partitions.update({f"fold_{i}":set(x) for i,x in enumerate(plan["folds"])})
        self.assertEqual(partition_violations(partitions, components), [])
        self.assertEqual(plan["development_identity_groups"], 3)
        self.assertEqual(plan["historical_quarantine_patients"], 1)

    def test_prior_lockbox_partner_is_quarantined_as_one_group(self):
        pairs = [{"patient":p,"previous_timepoint":1,"current_timepoint":2,"time_eligible":True}
                 for p in ("A", "B", "C", "D")]
        plan = grouped_folds(pairs, [{"A", "B"}], {"A"}, n_folds=2)
        self.assertEqual(set(plan["historical_test_quarantine"]), {"A", "B"})
        self.assertNotIn("A", set.union(*(set(x) for x in plan["folds"])))
        self.assertNotIn("B", set.union(*(set(x) for x in plan["folds"])))

    def test_suspect_visits_remove_adjacent_pairs(self):
        pairs = [
            {"patient":"A","previous_timepoint":1,"current_timepoint":2,"time_eligible":True},
            {"patient":"A","previous_timepoint":2,"current_timepoint":3,"time_eligible":True},
            {"patient":"B","previous_timepoint":1,"current_timepoint":2,"time_eligible":True},
        ]
        plan = grouped_folds(pairs, [], set(), excluded_visits={("A",2)}, n_folds=2)
        self.assertEqual(plan["eligible_pairs_after_visit_exclusion"], 1)
        self.assertEqual(plan["excluded_suspect_pairs"], 2)


if __name__ == "__main__":
    unittest.main()
