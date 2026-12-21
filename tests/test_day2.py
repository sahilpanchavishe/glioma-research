"""Small synthetic tests for Day 2 geometry, pairing, and leakage rules."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import nibabel as nib
import numpy as np

from day2_analysis import grouped_splits, make_pairs
from preprocessing import PairDataset, SliceExtractor, VisitDataset, filter_partition, resize_plane, zscore_nonzero


class Day2Tests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.patient = "PatientID_TEST"
        affine = np.array([[-2, 0, 0, 6], [0, -2, 0, 6], [0, 0, 2, 0], [0, 0, 0, 1]], dtype=float)
        for t in (1, 2):
            folder = self.root / self.patient / f"Timepoint_{t}"
            folder.mkdir(parents=True)
            for modality in ("brain_t1c", "brain_t1n", "brain_t2f", "brain_t2w"):
                data = np.zeros((4, 4, 3), dtype=np.float32)
                data[1:3, 1:3, :] = np.arange(1, 4, dtype=np.float32)[None, None, :] + t
                nib.save(nib.Nifti1Image(data, affine), folder / f"{self.patient}_Timepoint_{t}_{modality}.nii.gz")
            mask = np.zeros((4, 4, 3), dtype=np.uint8)
            mask[0, 0, 1] = t
            nib.save(nib.Nifti1Image(mask, affine), folder / f"{self.patient}_Timepoint_{t}_tumorMask.nii.gz")

    def tearDown(self):
        self.tmp.cleanup()

    def test_nonzero_zscore_and_nearest_mask(self):
        out = zscore_nonzero(np.array([[0, 2], [4, 6]], dtype=np.float32))
        self.assertEqual(out[0, 0], 0)
        self.assertAlmostEqual(float(out[out != 0].mean()), 0, places=6)
        labels = resize_plane(np.array([[0, 1], [3, 4]], dtype=np.uint8), (7, 7), mask=True)
        self.assertTrue(set(np.unique(labels)) <= {0, 1, 3, 4})

    def test_orientation_adjacent_slices_and_loaders(self):
        extractor = SliceExtractor(self.root, (4, 4))
        image, mask = extractor.extract(self.patient, 1, 1)
        self.assertEqual(image.shape, (12, 4, 4))
        self.assertEqual(mask.shape, (4, 4))
        self.assertEqual(mask[3, 3], 1)  # LPS native voxel (0,0) becomes RAS corner.
        self.assertTrue(np.all(image[:, 0, 0] == 0))
        self.assertLessEqual(len(extractor.stats), 4)
        obs = [{"patient": self.patient, "timepoint": 1}]
        self.assertEqual(VisitDataset(obs, self.root, size=(4, 4), slices=(1,))[0]["image"].shape, (12, 4, 4))
        pair = {"patient": self.patient, "previous_timepoint": 1, "current_timepoint": 2,
                "time_eligible": True, "elapsed_days": 10, "total_labels_1_3_change_ml": 0.008}
        item = PairDataset([pair], self.root, size=(4, 4), slices=(1,))[0]
        self.assertEqual(item["previous_mask"][3, 3], 1)
        self.assertEqual(item["current_mask"][3, 3], 2)

    def test_volume_changes_and_temporal_exclusion(self):
        a = {"patient": "A", "timepoint": 1, "day_from_diagnosis": 10, "modalities": [],
             "label_volume_ml": {"1": 1.0, "2": 2.0, "3": 3.0}, "labels_1_3_ml": 6.0}
        b = {"patient": "A", "timepoint": 3, "day_from_diagnosis": 25, "modalities": [],
             "label_volume_ml": {"1": 0.5, "2": 3.0, "3": 4.0, "4": 1.0}, "labels_1_3_ml": 7.5}
        c = {"patient": "A", "timepoint": 4, "day_from_diagnosis": None, "modalities": [],
             "label_volume_ml": {"2": 3.0}, "labels_1_3_ml": 3.0}
        pairs = make_pairs([c, a, b])
        self.assertEqual(len(pairs), 2)
        self.assertEqual(pairs[0]["elapsed_days"], 15)
        self.assertEqual(pairs[0]["label_1_change_ml"], -0.5)
        self.assertEqual(pairs[0]["label_4_previous_ml"], 0)
        self.assertEqual(pairs[0]["total_labels_1_3_change_ml"], 1.5)
        self.assertFalse(pairs[1]["time_eligible"])
        self.assertEqual(pairs[1]["exclusion_reason"], "missing_scan_day")

    def test_patient_groups_do_not_leak(self):
        observations = [{"patient": f"P{i:02d}", "timepoint": t} for i in range(25) for t in (1, 2)]
        splits = grouped_splits(observations)
        sets = [set(splits[k]) for k in ("train", "validation", "test")]
        self.assertEqual([len(x) for x in sets], [17, 4, 4])
        self.assertTrue(all(not sets[i] & sets[j] for i in range(3) for j in range(i+1, 3)))
        self.assertEqual(len(set.union(*sets)), 25)
        self.assertEqual(splits, grouped_splits(list(reversed(observations))))
        selected = [filter_partition(observations, splits, part) for part in ("train", "validation", "test")]
        self.assertEqual([len(x) for x in selected], [34, 8, 8])
        self.assertTrue(all({x["patient"] for x in selected[i]}.isdisjoint({x["patient"] for x in selected[j]})
                            for i in range(3) for j in range(i+1, 3)))
        with self.assertRaises(ValueError):
            filter_partition(observations, splits, "invalid")


if __name__ == "__main__":
    unittest.main()
