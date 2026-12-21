"""Day 5 bounded RAM slice bank, visit histories and batch schedules.

Nothing is written to disk. Visits are stored once, in RAM, as float16 at the
model's in-plane geometry. Only train/validation records reach this module.
"""
from __future__ import annotations

import hashlib
import math
import random
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F

from day3_data import ROOT, SHAPE, VolumeCache, native_to_ras, ras_to_native, reconstruct_native
from day4_data import mri_brain_support
from preprocessing import resize_plane


class Geometry:
    """`resize128` is the Day 4 transform. `crop` keeps native 1 mm pixels."""

    def __init__(self, kind: str, height=128, width=128, top=0, left=0):
        if kind not in ("resize128", "crop"):
            raise ValueError(kind)
        self.kind, self.top, self.left = kind, top, left
        self.height, self.width = (128, 128) if kind == "resize128" else (height, width)
        if self.height % 4 or self.width % 4:
            raise ValueError("network needs in-plane sizes divisible by 4")

    def plane(self, native: np.ndarray, mask=False) -> np.ndarray:
        ras = native_to_ras(native)
        if self.kind == "resize128":
            return resize_plane(ras, (128, 128), mask=mask)
        return ras[self.top:self.top+self.height, self.left:self.left+self.width]

    def restore(self, small: np.ndarray) -> np.ndarray:
        if self.kind == "resize128":
            return reconstruct_native(small.astype(np.uint8), SHAPE[:2])
        full = np.zeros((SHAPE[1], SHAPE[0]), dtype=np.uint8)
        full[self.top:self.top+self.height, self.left:self.left+self.width] = small
        return ras_to_native(full)

    def describe(self):
        return {"kind": self.kind, "height": self.height, "width": self.width, "top": self.top, "left": self.left}


def crop_window(union_ras: np.ndarray, height: int, width: int):
    """Centre one fixed atlas window on the training MRI support (no masks used)."""
    rows, cols = np.flatnonzero(union_ras.any(1)), np.flatnonzero(union_ras.any(0))
    top = int(round((rows[0]+rows[-1]+1)/2 - height/2))
    left = int(round((cols[0]+cols[-1]+1)/2 - width/2))
    return min(max(top, 0), union_ras.shape[0]-height), min(max(left, 0), union_ras.shape[1]-width)


def visit_keys(pairs):
    return sorted({(p["patient"], p[k]) for p in pairs for k in ("previous_timepoint", "current_timepoint")})


def load_visit(patient, timepoint, geometry: Geometry, root=ROOT, need_mask=True, support_dilation=None):
    item = VolumeCache(root, max_visits=1).get(patient, timepoint, need_mask=need_mask)
    volumes, depth = item["volumes"], SHAPE[2]
    image = np.zeros((depth, 4, geometry.height, geometry.width), dtype=np.float16)
    for m, volume in enumerate(volumes):
        for z in range(depth):
            image[z, m] = geometry.plane(volume[:, :, z])
    out = {"image": image, "brain_slices": np.count_nonzero(volumes[1], axis=(0, 1)) > 1000}
    if need_mask:
        mask = item["mask"]
        out["mask"] = np.stack([geometry.plane(mask[:, :, z], mask=True) for z in range(depth)]).astype(np.uint8)
        # Slice labels come from the NATIVE mask so both geometries draw the same slices.
        out["class_slices"] = {c: np.flatnonzero(np.any(mask == c, axis=(0, 1))) for c in range(1, 5)}
        out["class_peaks"] = [int(np.argmax(n)) for n in (np.count_nonzero(mask == c, axis=(0, 1)) for c in range(1, 5)) if n.max()]
        out["tumor_slices"] = np.any(mask > 0, axis=(0, 1))
    if support_dilation is not None:
        out["support"] = mri_brain_support(volumes, support_dilation)
    return out


class Bank:
    def __init__(self, keys, geometry, limit_mib, root=ROOT, progress=None):
        self.geometry, self.items, self.nbytes = geometry, {}, 0
        for n, key in enumerate(keys):
            item = load_visit(*key, geometry, root)
            self.nbytes += item["image"].nbytes + item["mask"].nbytes
            if self.nbytes > limit_mib*2**20:
                raise MemoryError(f"slice bank exceeds {limit_mib} MiB after {n+1} visits")
            self.items[key] = item
            if progress:
                progress(n+1, len(keys))

    def __getitem__(self, key):
        return self.items[key]


def slab(item, z):
    """12 channels in the Day 2 order: modality, then z-1, z, z+1."""
    index = [min(max(z+d, 0), SHAPE[2]-1) for d in (-1, 0, 1)]
    return item["image"][index].transpose(1, 0, 2, 3).reshape(12, *item["image"].shape[-2:]).astype(np.float32)


def history_of(patient, target, pairs, max_history):
    """Strictly earlier visits, oldest first, as (timepoint, days to the next visit used).

    Follows consecutive time-eligible pairs backwards, so a missing scan day ends
    the chain and a later visit can never be used.
    """
    before = {p["current_timepoint"]: p for p in pairs if p["patient"] == patient and p["time_eligible"]}
    chain, cursor = [], target
    while len(chain) < max_history and cursor in before:
        pair = before[cursor]
        if pair["previous_timepoint"] >= cursor or not pair["elapsed_days"] > 0:
            raise ValueError("history must be strictly earlier with positive elapsed days")
        chain.append((pair["previous_timepoint"], float(pair["elapsed_days"])))
        cursor = pair["previous_timepoint"]
    return chain[::-1]


def _rng(*parts):
    return random.Random(int(hashlib.sha256(":".join(map(str, parts)).encode()).hexdigest()[:16], 16))


def draw_slices(item, rng, n_fg, n_bg, peaks):
    """peaks=True is the Day 4 rule (largest slice of each class first).

    Otherwise a random slice of each present class comes first. Both then fill up
    with random tumour slices, followed by tumour-free brain slices.
    """
    fg = []
    if peaks:
        fg = list(dict.fromkeys(item["class_peaks"]))[:n_fg]
    else:
        for c in rng.sample((1, 2, 3, 4), 4):
            options = [int(z) for z in item["class_slices"][c] if z not in fg]
            if options and len(fg) < n_fg:
                fg.append(rng.choice(options))
    rest = [int(z) for z in np.flatnonzero(item["tumor_slices"]) if z not in fg]
    rng.shuffle(rest)
    fg += rest[:n_fg-len(fg)]
    bg = [int(z) for z in np.flatnonzero(~item["tumor_slices"] & item["brain_slices"])]
    rng.shuffle(bg)
    bg = bg[:n_bg]
    if len(fg) != n_fg or len(bg) != n_bg:
        raise ValueError("unable to sample enough slices")
    return fg, bg


def epoch_batches(bank, pairs, recipe, config, seed, epoch):
    """Every recipe gives the same number of slices and optimiser steps per epoch."""
    n_fg, n_bg, size = config["foreground_slices_per_pair"], config["background_slices_per_pair"], config["batch_size"]
    if size != 2 or n_fg != n_bg:
        raise ValueError("mixed batches are defined for batch size 2 and equal slice counts")
    draw_epoch = 0 if recipe["slices"] == "fixed" else epoch
    drawn = []
    for i, p in enumerate(pairs):
        drawn.append(draw_slices(bank[(p["patient"], p["current_timepoint"])], _rng("draw", seed, draw_epoch, i), n_fg, n_bg,
                                 peaks=recipe["slices"] == "fixed"))
    rng = _rng("order", seed, epoch)
    if recipe["batches"] == "grouped":  # Day 4 order: tumour slices, then tumour-free slices.
        order = list(range(len(pairs)))
        rng.shuffle(order)
        flat = [(i, z) for i in order for z in drawn[i][0]+drawn[i][1]]
        return [flat[k:k+2] for k in range(0, len(flat), 2)]
    fg = [(i, z) for i, (a, _) in enumerate(drawn) for z in a]
    bg = [(i, z) for i, (_, b) in enumerate(drawn) for z in b]
    rng.shuffle(fg)
    rng.shuffle(bg)
    return [[a, b] for a, b in zip(fg, bg)]


def collate(bank, pairs, batch, histories, max_history, drop=None):
    """Left-pad histories: images (B, max_history+1, 12, H, W), days and present (B, max_history)."""
    g = bank.geometry
    images = np.zeros((len(batch), max_history+1, 12, g.height, g.width), dtype=np.float32)
    days = np.zeros((len(batch), max_history), dtype=np.float32)
    present = np.zeros((len(batch), max_history), dtype=np.float32)
    targets = np.zeros((len(batch), g.height, g.width), dtype=np.int64)
    for b, (i, z) in enumerate(batch):
        patient, current = pairs[i]["patient"], pairs[i]["current_timepoint"]
        images[b, -1] = slab(bank[(patient, current)], z)
        targets[b] = bank[(patient, current)]["mask"][z]
        chain = [] if (drop is not None and drop[b]) else (histories[i] if max_history else [])
        for k, (timepoint, gap) in enumerate(chain):
            slot = max_history-len(chain)+k
            images[b, slot] = slab(bank[(patient, timepoint)], z)
            days[b, slot], present[b, slot] = gap, 1.0
    return tuple(torch.from_numpy(x) for x in (images, days, present, targets))


def augment_visits(images, targets, seeds, aug):
    """One rigid-plus-flip transform per sample, shared by all visits, channels and the mask."""
    b, t, c, h, w = images.shape
    theta, scale, noise = [], [], []
    for seed in seeds:
        rng = random.Random(seed)
        a = math.radians(rng.uniform(-aug["rotation_degrees"], aug["rotation_degrees"]))
        tx = rng.uniform(-aug["translation_pixels"], aug["translation_pixels"])*2/w
        ty = rng.uniform(-aug["translation_pixels"], aug["translation_pixels"])*2/h
        flip = -1 if rng.random() < aug["left_right_flip_probability"] else 1
        # h/w terms keep this a true rotation on non-square crops.
        theta.append([[flip*math.cos(a), -math.sin(a)*h/w, tx], [flip*math.sin(a)*w/h, math.cos(a), ty]])
        scale.append(rng.uniform(aug["intensity_scale_min"], aug["intensity_scale_max"]))
        generator = torch.Generator().manual_seed(seed % 2**31)
        noise.append(torch.randn((t*c, h, w), generator=generator))
    flat = images.reshape(b, t*c, h, w)
    grid = F.affine_grid(torch.tensor(theta, dtype=flat.dtype, device=flat.device), flat.shape, align_corners=False)
    out = F.grid_sample(flat, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    mask = F.grid_sample(targets[:, None].to(flat.dtype), grid, mode="nearest", padding_mode="zeros", align_corners=False)
    out = out*torch.tensor(scale, dtype=flat.dtype, device=flat.device)[:, None, None, None]
    out = out+aug["gaussian_noise_std"]*torch.stack(noise).to(flat.device, flat.dtype)*(out != 0)
    return out.reshape(b, t, c, h, w), mask[:, 0].round().long()


def inner_split(pairs, n_validation, seed):
    """Patient-level split INSIDE the 17 training patients."""
    patients = sorted({p["patient"] for p in pairs})
    held = set(random.Random(seed).sample(patients, n_validation))
    return [p for p in pairs if p["patient"] not in held], [p for p in pairs if p["patient"] in held]


def shuffled_gaps(pairs):
    """Swap each gap for one from a DIFFERENT patient, so timing is realistic but wrong."""
    by_patient = defaultdict(list)
    for p in pairs:
        by_patient[p["patient"]].append(float(p["elapsed_days"]))
    names, rng, out = sorted(by_patient), random.Random(77), {}
    for p in pairs:
        pool = [g for n in names if n != p["patient"] for g in by_patient[n]]
        out[(p["patient"], p["current_timepoint"])] = rng.choice(pool)
    return out
