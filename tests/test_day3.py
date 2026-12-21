"""Day 3 baseline and metric tests on synthetic arrays, without held-out images."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import torch

from day3_data import PairSliceDataset, native_to_ras, reconstruct_native
from day3_evaluation import compartment_volumes, dice_binary, evaluate_case, hd95_mm, summarize_cases
from day3_train import atomic_checkpoint, dice_ce_loss, load_checkpoint
from preprocessing import TinyUNet


class FakeCache:
    def __init__(self):
        self.calls = []

    def get(self, patient, timepoint, need_mask=False):
        self.calls.append((patient, timepoint, need_mask))
        if timepoint == 1 and need_mask:
            raise AssertionError("previous mask was accessed")
        value = float(timepoint)
        return {"volumes": [np.full((4, 4, 3), value, dtype=np.float32) for _ in range(4)],
                "mask": np.ones((4, 4, 3), dtype=np.uint8) if need_mask else None}


class Day3Tests(unittest.TestCase):
    def test_temporal_order_dimensions_and_no_future_information(self):
        pair = {"patient": "TRAIN", "previous_timepoint": 1, "current_timepoint": 2,
                "time_eligible": True}
        b1 = PairSliceDataset([pair], [(0, 1)], "b1")
        b1.cache = FakeCache()
        image1, target1, _, _ = b1[0]
        self.assertEqual(image1.shape, (12, 128, 128))
        self.assertEqual(b1.cache.calls, [("TRAIN", 2, True)])
        b2 = PairSliceDataset([pair], [(0, 1)], "b2")
        b2.cache = FakeCache()
        image2, target2, _, _ = b2[0]
        self.assertEqual(image2.shape, (24, 128, 128))
        self.assertEqual(b2.cache.calls, [("TRAIN", 2, True), ("TRAIN", 1, False)])
        self.assertTrue(torch.all(image2[:12] == 1))
        self.assertTrue(torch.all(image2[12:] == 2))
        self.assertTrue(torch.equal(target1, target2))
        for mode, image in (("b1", image1), ("b2", image2)):
            model = TinyUNet(input_channels=12 if mode == "b1" else 24)
            output = model(image.unsqueeze(0))
            self.assertEqual(output.shape, (1, 5, 128, 128))
            loss = dice_ce_loss(output, target1.unsqueeze(0))
            self.assertTrue(torch.isfinite(loss))

    def test_physical_volumes_dice_hd95_empty_and_b0(self):
        affine = np.diag([2., 3., 4., 1.])
        previous = np.zeros((5, 5, 5), dtype=np.uint8)
        previous[1, 1, 1] = 3
        current = np.zeros_like(previous)
        current[2, 1, 1] = 3
        self.assertAlmostEqual(compartment_volumes(previous, affine)[3], 0.024)
        self.assertEqual(dice_binary(previous == 3, current == 3), (0.0, "present"))
        self.assertAlmostEqual(hd95_mm(previous == 3, current == 3, (2, 3, 4)), 2.0)
        self.assertEqual(dice_binary(previous == 1, current == 1), (None, "both_absent"))
        self.assertEqual(dice_binary(previous == 3, np.zeros_like(current, dtype=bool)), (0.0, "false_positive"))
        self.assertIsNone(hd95_mm(previous == 3, previous == 1, (2, 3, 4)))
        case = evaluate_case(previous.copy(), current, previous, affine, "TRAIN", "1->2", 0.01, 0)
        self.assertEqual(case["predicted_change_previous_gt_reference_cm3"], 0)
        self.assertEqual(case["volume_change_mae_previous_gt_reference_cm3"], 0)
        self.assertEqual(case["classes"]["3"]["dice"], 0)
        summary = summarize_cases([case])
        self.assertEqual(summary["pairs"], 1)
        self.assertEqual(summary["patients"], 1)
        self.assertEqual(summary["pair_mean"]["classes"]["1"]["both_absent_cases"], 1)

    def test_reconstruction_and_checkpoint(self):
        native = np.arange(16, dtype=np.uint8).reshape(4, 4)
        self.assertTrue(np.array_equal(reconstruct_native(native_to_ras(native), (4, 4)), native))
        model = TinyUNet()
        optimizer = torch.optim.AdamW(model.parameters())
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"checkpoint.pt"
            atomic_checkpoint(path, {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                                     "config_signature": "test", "epoch": 2, "next_batch": 4,
                                     "running_loss": 1.5, "history": [], "best_dice": 0.2,
                                     "torch_cpu_rng": torch.get_rng_state()})
            new_model = TinyUNet()
            new_optimizer = torch.optim.AdamW(new_model.parameters())
            state = load_checkpoint(path, new_model, new_optimizer, "test", device="cpu")
            self.assertEqual(state["epoch"], 2)
            self.assertEqual(state["next_batch"], 4)
            self.assertTrue(all(torch.equal(a, b) for a, b in zip(model.parameters(), new_model.parameters())))
            with self.assertRaises(ValueError):
                load_checkpoint(path, new_model, new_optimizer, "wrong", device="cpu")
            if torch.backends.mps.is_available():
                mps_model = TinyUNet().to("mps")
                mps_optimizer = torch.optim.AdamW(mps_model.parameters())
                mps_state = load_checkpoint(path, mps_model, mps_optimizer, "test", device="mps")
                torch.set_rng_state(mps_state["torch_cpu_rng"].cpu())


if __name__ == "__main__":
    unittest.main()
