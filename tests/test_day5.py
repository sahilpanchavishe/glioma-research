"""Synthetic tests for Day 5 sampling, histories, geometry and temporal arms."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))

import numpy as np
import torch

from day5_data import (Geometry, augment_visits, collate, crop_window, epoch_batches, history_of,
                       inner_split, shuffled_gaps, slab)
from day5_models import ARMS, build
from day5_run import predict

CONFIG = json.loads((Path(__file__).resolve().parents[1]/"configs/day5_temporal.json").read_text())
AUG = CONFIG["augmentation"]


def pair(patient, a, b, days):
    return {"patient": patient, "previous_timepoint": a, "current_timepoint": b, "elapsed_days": days, "time_eligible": days is not None}


class FakeBank(dict):
    geometry = Geometry("crop", 16, 12)


def fake_item(value=1.0):
    mask = np.zeros((155, 16, 12), np.uint8)
    mask[60:80, 4:8, 4:8] = 2
    mask[65:75, 5:7, 5:7] = 3
    image = np.full((155, 4, 16, 12), value, np.float16)*np.arange(1, 156, dtype=np.float16)[:, None, None, None]
    return {"image": image, "mask": mask, "class_slices": {c: np.flatnonzero((mask == c).any((1, 2))) for c in range(1, 5)},
            "class_peaks": [65, 60], "tumor_slices": (mask > 0).any((1, 2)), "brain_slices": np.arange(155) > 9,
            "support": np.ones((240, 240, 155), bool)}


PAIRS = [pair("A", 1, 2, 30.), pair("A", 2, 4, 90.), pair("B", 1, 2, 15.), pair("B", 2, 3, None), pair("C", 3, 5, 200.)]


class Day5Tests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.pairs = [p for p in PAIRS if p["time_eligible"]]
        self.bank = FakeBank({(p["patient"], p[k]): fake_item() for p in PAIRS for k in ("previous_timepoint", "current_timepoint")})

    def test_mixed_batches_always_hold_tumour_and_grouped_reproduces_day4(self):
        def tumour(batch): return [bool(self.bank[(self.pairs[i]["patient"], self.pairs[i]["current_timepoint"])]["tumor_slices"][z]) for i, z in batch]
        recipes = CONFIG["diagnosis"]["recipes"]
        for name, r in recipes.items():
            batches = epoch_batches(self.bank, self.pairs, r, CONFIG, 1, 0)
            self.assertEqual(len(batches), 4*len(self.pairs))
            empty = sum(not any(tumour(b)) for b in batches)
            self.assertEqual(empty, len(batches)//2 if name == "R0_day4" else 0)
        flat = lambda r, e: sorted(x for b in epoch_batches(self.bank, self.pairs, r, CONFIG, 1, e) for x in b)
        self.assertEqual(flat(recipes["R0_day4"], 0), flat(recipes["R1_mixed"], 7))
        self.assertNotEqual(flat(recipes["R2_resampled"], 0), flat(recipes["R2_resampled"], 1))

    def test_history_is_earlier_only_and_stops_at_missing_dates(self):
        self.assertEqual(history_of("A", 4, PAIRS, 2), [(1, 30.), (2, 90.)])
        self.assertEqual(history_of("A", 4, PAIRS, 1), [(2, 90.)])
        self.assertEqual(history_of("A", 1, PAIRS, 2), [])
        self.assertEqual(history_of("B", 3, PAIRS, 2), [])
        with self.assertRaises(ValueError):
            predict(None, {}, None, 2, [(2, 5.)], 2, "cpu")

    def test_inner_split_and_shuffled_gaps_are_by_patient(self):
        fit, held = inner_split(self.pairs, 1, 3)
        self.assertFalse({p["patient"] for p in fit} & {p["patient"] for p in held})
        self.assertEqual(len(fit)+len(held), len(self.pairs))
        own = {p["patient"]: {q["elapsed_days"] for q in self.pairs if q["patient"] == p["patient"]} for p in self.pairs}
        for (patient, _), gap in shuffled_gaps(self.pairs).items():
            self.assertNotIn(gap, own[patient])

    def test_crop_is_lossless_and_channel_order_matches_day2(self):
        rng = np.random.default_rng(0)
        support = np.zeros((240, 240), bool); support[30:210, 50:190] = True
        top, left = crop_window(support, 192, 160)
        g = Geometry("crop", 192, 160, top, left)
        ras = np.zeros((240, 240), np.uint8); ras[30:210, 50:190] = rng.integers(0, 5, (180, 140))
        native = Geometry("crop", 240, 240).restore(ras)
        self.assertTrue(np.array_equal(g.restore(g.plane(native, mask=True)), native))
        s = slab(fake_item(), 10)
        self.assertEqual(s[:3, 0, 0].tolist(), [10., 11., 12.])
        self.assertEqual(slab(fake_item(), 0)[:3, 0, 0].tolist(), [1., 1., 2.])

    def test_augmentation_is_shared_and_rigid_on_a_nonsquare_crop(self):
        y = torch.zeros((1, 192, 160), dtype=torch.long); y[:, 60:120, 50:110] = 3
        x = y[:, None, None].float().repeat(1, 3, 12, 1, 1)
        out, target = augment_visits(x, y, [5], {**AUG, "gaussian_noise_std": 0., "intensity_scale_min": 1., "intensity_scale_max": 1.})
        self.assertTrue(torch.equal(out[0, 0], out[0, 2]))
        self.assertLess(float(((out[0, 0, 0] > 1.5) != (target[0] == 3)).float().mean()), .002)
        turned = {**AUG, "rotation_degrees": 0., "translation_pixels": 0., "left_right_flip_probability": 0., "gaussian_noise_std": 0.}
        _, same = augment_visits(x, y, [5], turned)
        self.assertTrue(torch.equal(same, y))
        self.assertAlmostEqual(int((target == 3).sum())/3600, 1., delta=.02)

    def test_padding_and_missing_history(self):
        chains = [history_of(p["patient"], p["current_timepoint"], self.pairs, 2) for p in self.pairs]
        images, days, present, _ = collate(self.bank, self.pairs, [(1, 70), (0, 70)], chains, 2, [False, True])
        self.assertEqual(present.tolist(), [[1., 1.], [0., 0.]])
        self.assertEqual(days[0].tolist(), [30., 90.])
        self.assertEqual(float(images[1, :2].abs().sum()), 0.)
        for arm in ("convgru", "convgru_dt_input", "dt_convgru"):
            model = build(arm, CONFIG).eval()
            alone = model(images[1:, -1:], days[1:, :0], present[1:, :0])
            self.assertTrue(torch.allclose(model(images[1:], days[1:], present[1:]), alone, atol=1e-5), arm)

    def test_only_time_arms_react_to_the_gap(self):
        x, p = torch.randn(2, 3, 12, 16, 16), torch.ones(2, 2)
        for arm in ARMS:
            model = build(arm, CONFIG).eval()
            change = float((model(x, torch.full((2, 2), 5.), p)-model(x, torch.full((2, 2), 300.), p)).abs().max().detach())
            (self.assertGreater if arm in ("convgru_dt_input", "dt_convgru") else self.assertEqual)(change, 0.)
        count = lambda a: sum(v.numel() for v in build(a, CONFIG).parameters())
        self.assertEqual(count("current"), count("convgru"))
        self.assertEqual(count("dt_convgru")-count("convgru"), 32)

    def test_decay_is_bounded_monotone_and_trainable(self):
        model = build("dt_convgru", CONFIG)
        keep = model.decay(torch.tensor([0., 7., 30., 365.]))
        self.assertTrue(torch.allclose(keep[0], torch.ones(32)))
        self.assertTrue(bool((keep[1:] < keep[:-1]).all() and (keep > 0).all()))
        model(torch.randn(1, 3, 12, 16, 16), torch.tensor([[30., 60.]]), torch.ones(1, 2)).square().mean().backward()
        self.assertGreater(float(model.raw_rate.grad.abs().sum()), 0.)

    def test_positive_control_gap_dependent_target_needs_a_time_arm(self):
        """Target equals the old lesion after a short gap and nothing after a long one."""
        def batch(rng):
            x = torch.zeros(4, 2, 12, 16, 16); y = torch.zeros(4, 16, 16, dtype=torch.long)
            days = torch.tensor([[5.], [5.], [300.], [300.]])
            for b in range(4):
                r, c = rng.integers(0, 8, 2)
                x[b, 0, :, r:r+8, c:c+8] = 2.
                if b < 2: y[b, r:r+8, c:c+8] = 1
            return x, days, torch.ones(4, 1), y
        error = {}
        for arm in ("convgru", "convgru_dt_input", "dt_convgru"):
            torch.manual_seed(1); rng = np.random.default_rng(1)
            model = build(arm, CONFIG); opt = torch.optim.AdamW(model.parameters(), lr=5e-3)
            for _ in range(250):
                x, d, p, y = batch(rng); opt.zero_grad()
                torch.nn.functional.cross_entropy(model(x, d, p), y).backward(); opt.step()
            model.eval()
            with torch.no_grad():
                x, d, p, y = batch(rng); error[arm] = float((model(x, d, p).argmax(1) != y).float().mean())
        print("positive control error rates (synthetic)", error)
        self.assertLess(error["convgru_dt_input"], .05)
        self.assertLess(error["dt_convgru"], .05)
        self.assertGreater(error["convgru"], .08)


if __name__ == "__main__":
    unittest.main()
