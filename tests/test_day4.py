"""Synthetic tests for Day 4 transforms, temporal integrity, metrics and resume."""
from __future__ import annotations

import random
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))

import numpy as np
import torch

from day3_data import native_to_ras, reconstruct_native
from day3_evaluation import compartment_volumes, voxel_cm3
from day4_audit import roundtrip_mask
from day4_data import augment_batch, mri_brain_support, select_slices_from_arrays
from day4_evaluate import change_metrics, change_summary, preceding_context, predict_visit
from day4_loss import dice_ce_loss
from day4_train import atomic_save, checkpoint_state, is_better_checkpoint, patient_metrics, restore
from preprocessing import TinyUNet, resize_plane


class Day4Tests(unittest.TestCase):
    def test_ground_truth_roundtrip_and_physical_volume(self):
        mask = np.zeros((240,240,2), dtype=np.uint8)
        mask[70:170,80:180,0] = 3
        restored = roundtrip_mask(mask)
        self.assertEqual(restored.shape, mask.shape)
        self.assertTrue(set(np.unique(restored)).issubset({0,3}))
        self.assertLess(np.count_nonzero(restored != mask)/np.count_nonzero(mask), .05)
        affine = np.diag([2.,3.,4.,1.])
        self.assertAlmostEqual(voxel_cm3(affine), .024)
        self.assertAlmostEqual(compartment_volumes(mask, affine)[3], 240.)
        small = resize_plane(native_to_ras(mask[:,:,0]), (128,128), mask=True)
        self.assertTrue(np.array_equal(reconstruct_native(small), restored[:,:,0]))

    def test_independent_change_per_compartment_and_oracle_reference(self):
        affine = np.eye(4)
        gp = np.array([1,1,2,3,4,0],dtype=np.uint8).reshape(1,2,3)
        gc = np.array([1,2,2,3,3,4],dtype=np.uint8).reshape(1,2,3)
        pp = np.array([1,2,2,3,4,0],dtype=np.uint8).reshape(1,2,3)
        pc = np.array([1,1,2,2,3,4],dtype=np.uint8).reshape(1,2,3)
        result = change_metrics(pc,pp,gc,gp,affine)
        self.assertAlmostEqual(result["compartments"]["1"]["true_cm3"],-.001)
        self.assertAlmostEqual(result["compartments"]["1"]["predicted_cm3"],.001)
        self.assertAlmostEqual(result["compartments"]["1"]["absolute_error_cm3"],.002)
        self.assertAlmostEqual(result["total_labels_1_3"]["error_cm3"], 0.)
        summary=change_summary([{"patient":"A","independent_change":result}],"independent_change")
        self.assertAlmostEqual(summary["mae_cm3"],0.)
        self.assertAlmostEqual(summary["compartments"]["1"]["mae_cm3"],.002)

    def test_temporal_context_missing_history_and_no_future(self):
        pairs = [{"patient":"A","previous_timepoint":1,"current_timepoint":2},
                 {"patient":"A","previous_timepoint":2,"current_timepoint":3},
                 {"patient":"B","previous_timepoint":4,"current_timepoint":5}]
        self.assertIsNone(preceding_context(pairs[0],pairs))
        self.assertEqual(preceding_context(pairs[1],pairs),1)
        self.assertIsNone(preceding_context(pairs[2],pairs))
        # An unrelated later visit cannot become context for an earlier target.
        self.assertIsNone(preceding_context(pairs[0],pairs+[{"patient":"A","previous_timepoint":3,"current_timepoint":4}]))
        with self.assertRaises(ValueError): predict_visit(None,"b2","A",2,2,None,{})
        with self.assertRaises(ValueError): predict_visit(None,"b2","A",2,None,None,{})

    def test_balanced_sampler_and_bounded_class_weights(self):
        mask = np.zeros((20,20,12),dtype=np.uint8)
        for label,z in enumerate((2,3,4,5),1): mask[4:10,4:10,z] = label
        chosen = select_slices_from_arrays(mask, np.ones(12,dtype=bool), random.Random(1))
        self.assertEqual(len(chosen),8)
        self.assertEqual(sum(np.any(mask[:,:,z]) for z in chosen),4)
        self.assertEqual(sum(not np.any(mask[:,:,z]) for z in chosen),4)
        logits = torch.randn((1,5,16,16),requires_grad=True)
        target = torch.zeros((1,16,16),dtype=torch.long)
        loss = dice_ce_loss(logits,target)
        self.assertTrue(torch.isfinite(loss)); loss.backward()
        self.assertIsNotNone(logits.grad)
        with self.assertRaises(ValueError): dice_ce_loss(logits,target,(.01,1,1,1,1))

    def test_mri_only_support(self):
        volumes=[np.zeros((5,5,5),dtype=np.float32) for _ in range(4)]
        volumes[0][2,2,2]=1
        raw=mri_brain_support(volumes,0)
        dilated=mri_brain_support(volumes,1)
        self.assertEqual(int(raw.sum()),1)
        self.assertGreater(int(dilated.sum()),1)
        self.assertFalse(raw[0,0,0])

    def test_paired_augmentation_consistency(self):
        config = {"seed":123,"augmentation":{"rotation_degrees":0.,"translation_pixels":0.,
                  "left_right_flip_probability":1.,"intensity_scale_min":1.,
                  "intensity_scale_max":1.,"gaussian_noise_std":0.}}
        mask = torch.zeros((1,16,16),dtype=torch.long); mask[:,2:7,3:8]=3
        image = mask[:,None].float().repeat(1,24,1,1)
        out,target = augment_batch(image,mask,torch.tensor([0]),torch.tensor([4]),0,config,intensity=False,noise=False)
        self.assertTrue(torch.equal(out[:,0].round().long(),target))
        self.assertTrue(torch.equal(out[:,0],out[:,12]))

    def test_checkpoint_selection_and_resumption(self):
        self.assertTrue(is_better_checkpoint(.21,.20))
        self.assertFalse(is_better_checkpoint(.20,.20))
        self.assertFalse(is_better_checkpoint(float("nan"),.20))
        model = TinyUNet(input_channels=12,classes=5,base=8)
        opt = torch.optim.AdamW(model.parameters(),lr=.001)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=25)
        model(torch.randn((1,12,16,16))).square().mean().backward()
        opt.step(); scheduler.step()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"state.pt"
            state = checkpoint_state(model,opt,scheduler,"locked",3,17,6.5,[{"epoch":1}],.23)
            atomic_save(path,state)
            new_model = TinyUNet(input_channels=12,classes=5,base=8)
            new_opt = torch.optim.AdamW(new_model.parameters(),lr=.001)
            new_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(new_opt,T_max=25)
            restored = restore(path,new_model,new_opt,new_scheduler,"locked",device="cpu")
            self.assertEqual((restored["epoch"],restored["next_batch"]),(3,17))
            self.assertEqual(restored["running_loss"],6.5)
            self.assertEqual(restored["history"],[{"epoch":1}])
            self.assertTrue(all(torch.equal(a,b) for a,b in zip(model.parameters(),new_model.parameters())))
            self.assertEqual(new_scheduler.last_epoch,scheduler.last_epoch)
            self.assertEqual(new_opt.param_groups[0]["lr"],opt.param_groups[0]["lr"])
            self.assertTrue(bool(new_opt.state))
            with self.assertRaises(ValueError): restore(path,new_model,new_opt,new_scheduler,"changed",device="cpu")

    def test_patient_mean_not_pair_weighted(self):
        rows=[{"patient":"A","macro_dice":1.,"class_dice":{str(k):1. for k in range(1,5)}},
              {"patient":"A","macro_dice":1.,"class_dice":{str(k):1. for k in range(1,5)}},
              {"patient":"B","macro_dice":0.,"class_dice":{str(k):0. for k in range(1,5)}}]
        result=patient_metrics(rows)
        self.assertAlmostEqual(result["macro_foreground_dice"],.5)
        self.assertEqual((result["pairs"],result["patients"]),(3,2))


if __name__ == "__main__": unittest.main()
