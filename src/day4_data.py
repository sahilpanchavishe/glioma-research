"""Locked Day 4 slice balance and synchronized MPS augmentation."""
from __future__ import annotations

import hashlib
import json
import math
import random
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage
import torch
import torch.nn.functional as F

from day3_data import ROOT, SHAPE, read_native_mask
from preprocessing import visit_path


def balanced_slices(pairs: list[dict], seed=20261221, root: Path = ROOT):
    rng = random.Random(seed)
    result = []
    for index, pair in enumerate(pairs):
        patient, current = pair["patient"], pair["current_timepoint"]
        mask, _, _ = read_native_mask(patient, current, root)
        image = nib.load(str(visit_path(root, patient, current, "brain_t1n")))
        brain = np.asarray(image.dataobj)
        brain_slices = np.count_nonzero(np.isfinite(brain) & (brain != 0), axis=(0, 1)) > 1000
        result.extend((index, z) for z in select_slices_from_arrays(mask, brain_slices, rng))
    return result


def select_slices_from_arrays(mask: np.ndarray, brain_slices: np.ndarray, rng: random.Random):
    tumor_counts = np.count_nonzero(mask > 0, axis=(0, 1))
    chosen_fg = []
    for label in (1, 2, 3, 4):
        counts = np.count_nonzero(mask == label, axis=(0, 1))
        if counts.max() > 0:
            z = int(np.argmax(counts))
            if z not in chosen_fg:
                chosen_fg.append(z)
    more_fg = [int(z) for z in np.flatnonzero((tumor_counts > 0) & brain_slices) if z not in chosen_fg]
    rng.shuffle(more_fg)
    chosen_fg.extend(more_fg[:4-len(chosen_fg)])
    backgrounds = [int(z) for z in np.flatnonzero((tumor_counts == 0) & brain_slices)]
    rng.shuffle(backgrounds)
    chosen_bg = backgrounds[:4]
    if len(chosen_fg) != 4 or len(chosen_bg) != 4:
        raise ValueError("unable to sample four foreground and four background slices")
    return chosen_fg + chosen_bg


def augment_batch(images: torch.Tensor, targets: torch.Tensor, pair_indices: torch.Tensor,
                  slices: torch.Tensor, epoch: int, config: dict, *, intensity=True, noise=True):
    """One affine grid for all MRI channels and target of each sample."""
    batch, channels, height, width = images.shape
    if targets.shape != (batch, height, width):
        raise ValueError("target dimensions mismatch")
    aug = config["augmentation"]
    theta = []
    scales = []
    noise_seeds = []
    for pair_index, z in zip(pair_indices.tolist(), slices.tolist()):
        key = f"{config['seed']}:{epoch}:{pair_index}:{z}"
        seed = int(hashlib.sha256(key.encode()).hexdigest()[:12], 16)
        rng = random.Random(seed)
        angle = math.radians(rng.uniform(-aug["rotation_degrees"], aug["rotation_degrees"]))
        tx = rng.uniform(-aug["translation_pixels"], aug["translation_pixels"]) * 2 / width
        ty = rng.uniform(-aug["translation_pixels"], aug["translation_pixels"]) * 2 / height
        flip = -1 if rng.random() < aug["left_right_flip_probability"] else 1
        c, s = math.cos(angle), math.sin(angle)
        theta.append([[flip*c, -s, tx], [flip*s, c, ty]])
        scales.append(rng.uniform(aug["intensity_scale_min"], aug["intensity_scale_max"]))
        noise_seeds.append(seed % (2**31))
    matrix = torch.tensor(theta, dtype=images.dtype, device=images.device)
    grid = F.affine_grid(matrix, images.shape, align_corners=False)
    transformed = F.grid_sample(images, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    mask_float = targets[:, None].to(dtype=images.dtype)
    mask_grid = F.grid_sample(mask_float, grid, mode="nearest", padding_mode="zeros", align_corners=False)
    target = mask_grid[:, 0].round().long()
    if intensity:
        factors = torch.tensor(scales, dtype=images.dtype, device=images.device)[:, None, None, None]
        transformed = transformed * factors
    if noise and aug["gaussian_noise_std"] > 0:
        white = []
        for seed in noise_seeds:
            generator = torch.Generator(device="cpu").manual_seed(seed)
            white.append(torch.randn((channels, height, width), generator=generator))
        noise_tensor = torch.stack(white).to(images.device, dtype=images.dtype)
        transformed = transformed + aug["gaussian_noise_std"] * noise_tensor * (transformed != 0)
    return transformed, target


def mri_brain_support(normalized_volumes: list[np.ndarray], dilation_voxels=1):
    if not normalized_volumes:
        raise ValueError("no MRI volumes")
    brain = np.zeros(normalized_volumes[0].shape, dtype=bool)
    for volume in normalized_volumes:
        if volume.shape != brain.shape:
            raise ValueError("MRI geometry mismatch")
        brain |= np.isfinite(volume) & (volume != 0)
    if dilation_voxels:
        brain = ndimage.binary_dilation(brain, iterations=dilation_voxels)
    return brain
