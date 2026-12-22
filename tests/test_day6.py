"""Synthetic tests for the Day 6 split, cache, sampling, metric and statistics."""
from __future__ import annotations

import itertools
import json
import sys
import tempfile
import unittest
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))

import numpy as np
import torch

import day6_report as report
from day5_data import history_of
from day6_data import TABLE, SliceStore, batches, build_pairs, collate, development_pairs, make_split, quantise, visit_name, write_json
from day6_run import decode, loader, matched_model, present_dice

CONFIG = json.loads((ROOT/"configs/day6_cv.json").read_text())


def cohort(n=60):
    visits = {f"PatientID_{i:04d}": list(range(1, 2+i % 4)) for i in range(n)}
    days = {p: {t: 50.*t for t in v} for p, v in visits.items()}
    names = sorted(visits)
    return visits, days, {"train": names[1:12], "validation": names[13:16], "test": names[17:20]}


class Day6Tests(unittest.TestCase):
    def test_split_is_disjoint_balanced_and_repeatable(self):
        visits, days, old = cohort()
        pairs = build_pairs(visits, days)
        config = {**CONFIG, "lockbox_patients": 12}
        split = make_split(pairs, old, config)
        self.assertEqual(split, make_split(pairs, old, config))
        fold_patients = [p for f in split["folds"] for p in f]
        self.assertEqual(len(fold_patients), len(set(fold_patients)))
        self.assertFalse(set(fold_patients) & set(split["lockbox"]))
        self.assertTrue(set(old["test"]) <= set(split["lockbox"]))
        self.assertFalse((set(old["train"]) | set(old["validation"])) & set(split["lockbox"]))
        self.assertEqual(len(split["lockbox"]), 12)
        load = [sum(p["patient"] in f for p in development_pairs(split, pairs)) for f in split["folds"]]
        self.assertLessEqual(max(load)-min(load), 3)
        with self.assertRaises(ValueError):
            development_pairs({**split, "lockbox": split["folds"][0][:1]}, pairs)

    def test_pairs_need_dates_and_positive_gaps(self):
        pairs = build_pairs({"A": [1, 2, 4], "B": [1, 2]}, {"A": {1: 0., 4: 90.}, "B": {1: 30., 2: 30.}})
        self.assertEqual([p["time_eligible"] for p in pairs], [False, False, False])
        self.assertEqual(build_pairs({"A": [2, 4]}, {"A": {2: 5., 4: 90.}})[0]["elapsed_days"], 85.)

    def make_store(self, folder):
        rng, h, w = np.random.default_rng(0), 16, 12
        pairs = [{"patient": p, "previous_timepoint": 1, "current_timepoint": 2, "elapsed_days": g, "time_eligible": True} for p, g in (("A", 30.), ("B", 90.))]
        images = {}
        for key in (("A", 1), ("A", 2), ("B", 1), ("B", 2)):
            image = rng.integers(0, 256, (155, 4, h, w), np.uint8)
            mask = np.zeros((155, h, w), np.uint8)
            mask[70:72 if key[0] == "B" else 90, 3:6, 3:6] = 2
            blob = [zlib.compress(s.tobytes(), 1) for s in image]
            base = Path(folder)/visit_name(key)
            Path(f"{base}.img").write_bytes(b"".join(blob))
            Path(f"{base}.msk").write_bytes(zlib.compress(mask.tobytes()))
            inside = np.zeros((155, h, w), bool); inside[9:140, 1:] = True
            Path(f"{base}.sup").write_bytes(zlib.compress(np.packbits(inside).tobytes()))
            write_json(Path(f"{base}.json"), {"offsets": [0]+np.cumsum([len(b) for b in blob]).tolist(),
                       "tumor_slices": np.flatnonzero(mask.any((1, 2))).tolist(), "brain_slices": list(range(20, 140)),
                       "class_slices": {str(c): np.flatnonzero((mask == c).any((1, 2))).tolist() for c in range(1, 5)}})
            images[key] = (image, mask, inside)
        return SliceStore(list(images), {"height": h, "width": w}, folder), pairs, images

    def test_cache_reader_returns_exact_slices(self):
        with tempfile.TemporaryDirectory() as folder:
            store, _, images = self.make_store(folder)
            image, mask, inside = images["A", 2]
            for z in (0, 77, 154):
                planes = [max(z-1, 0), z, min(z+1, 154)]
                self.assertTrue(np.array_equal(store.slab(("A", 2), z), np.stack([image[planes, m] for m in range(4)]).reshape(12, 16, 12)))
            self.assertTrue(np.array_equal(store.mask(("A", 2)), mask))
            self.assertTrue(np.array_equal(store.support(("A", 2)), inside))

    def test_batches_mix_tumour_and_background_and_keep_small_lesions(self):
        with tempfile.TemporaryDirectory() as folder:
            store, pairs, images = self.make_store(folder)
            chosen = list(itertools.islice(batches(store, pairs, CONFIG, 1), 12))
            for batch in chosen:
                tumour = [images[pairs[i]["patient"], 2][1][z].any() for i, z in batch]
                self.assertEqual(tumour, [True, True, False, False])
            self.assertIn(1, {i for b in chosen for i, _ in b[:2]})  # patient B has two tumour slices only

    def test_threaded_loader_is_deterministic(self):
        with tempfile.TemporaryDirectory() as folder:
            store, pairs, _ = self.make_store(folder)
            def take():
                feed = loader(store, pairs, CONFIG, 5, 2, .25)
                out = list(itertools.islice(feed, 10)); feed.close(); return out
            for a, b in zip(take(), take()):
                self.assertTrue(all(np.array_equal(x, y) for x, y in zip(a, b)))
            histories = [history_of(p["patient"], 2, pairs, 2) for p in pairs]
            images, days, present, _ = collate(store, pairs, [(1, 70)], histories, 2, [False])
            self.assertEqual((days.tolist(), present.tolist()), ([[0., 90.]], [[0., 1.]]))
            self.assertEqual(int(images[0, 0].sum()), 0)

    def test_quantisation_error_and_background(self):
        z = np.linspace(-5, 10, 5000, dtype=np.float32)
        back = decode(quantise(z, np.ones(5000, bool)), "cpu").numpy()
        self.assertLess(np.abs(back-z).max(), .0296)
        self.assertEqual(quantise(np.array([3.]), np.array([False]))[0], 0)
        self.assertEqual(TABLE[0], 0.)

    def test_primary_metric_does_not_reward_never_predicting(self):
        gt = np.zeros((10, 10), int); gt[:5] = 2; gt[5, :4] = 1
        full = gt.copy(); full[9, 9] = 4  # one stray voxel of an absent class
        lazy = np.where(gt == 2, 2, 0)
        self.assertAlmostEqual(present_dice(full, gt), 1.)
        self.assertAlmostEqual(present_dice(lazy, gt), .5)
        self.assertIsNone(present_dice(full, np.zeros_like(gt)))

    def test_arms_start_as_the_same_function(self):
        x, d, p = torch.randn(2, 3, 12, 16, 16), torch.full((2, 2), 90.), torch.ones(2, 2)
        models = {a: matched_model(a, 8, CONFIG, 4).eval() for a in CONFIG["arms"]}
        self.assertTrue(torch.allclose(models["convgru"](x, d, p), models["convgru_dt_input"](x, d, p), atol=1e-6))
        self.assertTrue(torch.allclose(models["current"](x, d, p), models["convgru"](x, d, 0*p), atol=1e-6))
        models["convgru_dt_input"](x, d, p).square().mean().backward()
        self.assertGreater(float(models["convgru_dt_input"].cell.gates.weight.grad[:, -1].abs().sum()), 0.)

    def test_one_lucky_model_cannot_carry_a_verdict(self):
        case = lambda p, v: {"patient": p, "present_dice": v}
        gain = [.06, 0., 0., 0., 0.]
        runs = {k: {1: {"info": [{"cases": [case(f"{f}-{i}", .5+(gain[f] if k == "a" else 0)) for i in range(20)]} for f in range(5)]}} for k in "ab"}
        for k in runs:
            runs[k][1]["cases"] = [c for r in runs[k][1]["info"] for c in r["cases"]]
        config = {"analysis": {"bootstrap_samples": 2000, "bootstrap_seed": 1}}
        value = lambda c: c["present_dice"]
        patients = report.paired(report.per_patient(runs, "a", value), report.per_patient(runs, "b", value), config)
        both = report.widest(patients, report.across_runs(runs, "a", "b", value))
        self.assertGreater(patients["low"], 0)
        self.assertEqual(report.verdict(both, .01), "inconclusive")

    def test_bootstrap_and_verdicts(self):
        config = {"analysis": {"bootstrap_samples": 2000, "bootstrap_seed": 1}}
        rng = np.random.default_rng(0)
        base = {i: .5 for i in range(120)}
        shifted = lambda m, s: {i: .5+m+s*rng.standard_normal() for i in base}
        check = lambda m, s: report.verdict(report.paired(shifted(m, s), base, config), .01)
        self.assertEqual(check(.03, .02), "helps")
        self.assertEqual(check(-.03, .02), "hurts")
        self.assertEqual(check(0., .01), "no practical difference")
        self.assertEqual(report.verdict({"low": -.03, "high": .02}, .01), "inconclusive")
        self.assertIn("less than", report.verdict({"low": .001, "high": .005}, .01))


if __name__ == "__main__":
    unittest.main()
