"""Bounded RAM MRI cache and matched B1/B2 pair-slice datasets."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import resource
import shutil
import subprocess
import time
from collections import OrderedDict
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from preprocessing import MODALITIES, resize_plane, visit_path

ROOT = Path("data/raw/MU-Glioma-Post")
SHAPE = (240, 240, 155)


def load_frozen_partitions():
    splits = json.loads(Path("reports/day2_private/splits.json").read_text())
    pairs = json.loads(Path("reports/day2_private/pairs.json").read_text())
    assert splits["seed"] == 20261221
    groups = {name: set(splits[name]) for name in ("train", "validation", "test")}
    assert [len(groups[k]) for k in ("train", "validation", "test")] == [17, 4, 4]
    assert not (groups["train"] & groups["validation"] or groups["train"] & groups["test"] or groups["validation"] & groups["test"])
    assert len(pairs) == 47 and sum(p["time_eligible"] for p in pairs) == 45
    # Test records are filtered before any imaging path is constructed.
    selected = {name: [p for p in pairs if p["time_eligible"] and p["patient"] in groups[name]]
                for name in ("train", "validation")}
    assert len(selected["train"]) == 34 and len(selected["validation"]) == 6
    return splits, selected


def bytes_free():
    return shutil.disk_usage(".").free


def assert_storage():
    if bytes_free() < 6 * 2**30:
        raise RuntimeError("free disk below 6 GiB reserve")


def read_native_mask(patient: str, timepoint: int, root: Path = ROOT) -> tuple[np.ndarray, tuple[float, float, float], np.ndarray]:
    image = nib.load(str(visit_path(root, patient, timepoint, "tumorMask")))
    if image.shape != SHAPE or nib.aff2axcodes(image.affine) != ("L", "P", "S"):
        raise ValueError("unexpected mask grid or orientation")
    data = np.asarray(image.dataobj, dtype=np.uint8)
    if np.any(data > 4):
        raise ValueError("unexpected mask label")
    return data, tuple(float(x) for x in nib.affines.voxel_sizes(image.affine)), image.affine


def choose_training_slices(pairs: list[dict], root: Path = ROOT, per_pair=8, seed=20261221):
    """Use training masks only; include class peaks and tumor-free brain slices."""
    rng = random.Random(seed)
    result = []
    for index, pair in enumerate(pairs):
        patient, current = pair["patient"], pair["current_timepoint"]
        mask, _, _ = read_native_mask(patient, current, root)
        brain_image = nib.load(str(visit_path(root, patient, current, "brain_t1n")))
        brain = np.asarray(brain_image.dataobj, dtype=np.float32)
        if brain.shape != mask.shape or not np.allclose(brain_image.affine, nib.load(str(visit_path(root, patient, current, "tumorMask"))).affine):
            raise ValueError("MRI/mask misalignment")
        chosen = []
        for label in (1, 2, 3, 4):
            counts = np.count_nonzero(mask == label, axis=(0, 1))
            if counts.max() > 0:
                z = int(np.argmax(counts))
                if z not in chosen:
                    chosen.append(z)
        tumor = np.count_nonzero(mask > 0, axis=(0, 1))
        brain_counts = np.count_nonzero(np.isfinite(brain) & (brain != 0), axis=(0, 1))
        background = [int(z) for z in np.flatnonzero((tumor == 0) & (brain_counts > 1000))]
        rng.shuffle(background)
        chosen.extend(background[:min(2, max(0, per_pair-len(chosen)))])
        foreground = [int(z) for z in np.flatnonzero(tumor > 0) if z not in chosen]
        rng.shuffle(foreground)
        chosen.extend(foreground[:max(0, per_pair-len(chosen))])
        if len(chosen) < per_pair:
            other = [int(z) for z in np.flatnonzero(brain_counts > 1000) if z not in chosen]
            rng.shuffle(other)
            chosen.extend(other[:per_pair-len(chosen)])
        if len(chosen) != per_pair:
            raise ValueError("unable to sample enough slices")
        result.extend((index, z) for z in chosen)
        del mask, brain
    return result


def verify_data_assumptions(selected: dict[str, list[dict]], root: Path = ROOT):
    """Inspect only train/validation visits; abort if grid, labels, or files drift."""
    seen = set()
    reference_affine = None
    for partition in ("train", "validation"):
        for pair in selected[partition]:
            for timepoint in (pair["previous_timepoint"], pair["current_timepoint"]):
                key = (pair["patient"], timepoint)
                if key in seen:
                    continue
                seen.add(key)
                mask_path = visit_path(root, key[0], key[1], "tumorMask")
                mask_image = nib.load(str(mask_path))
                if mask_image.shape != SHAPE or nib.aff2axcodes(mask_image.affine) != ("L", "P", "S"):
                    raise ValueError("mask grid or orientation changed")
                if reference_affine is None:
                    reference_affine = mask_image.affine
                elif not np.allclose(mask_image.affine, reference_affine, atol=1e-3, rtol=0):
                    raise ValueError("longitudinal atlas grid mismatch")
                mask = np.asarray(mask_image.dataobj)
                if not np.isfinite(mask).all() or not set(np.unique(mask)).issubset({0, 1, 2, 3, 4}):
                    raise ValueError("nonfinite or unexpected mask labels")
                for modality in MODALITIES:
                    image = nib.load(str(visit_path(root, key[0], key[1], modality)))
                    if image.shape != SHAPE or not np.allclose(image.affine, mask_image.affine, atol=1e-3, rtol=0):
                        raise ValueError(f"{modality} and mask are not on one grid")
    result = {"inspected_train_validation_visits": len(seen), "modalities_in_order": list(MODALITIES),
              "mask_labels": [0, 1, 2, 3, 4], "shape": list(SHAPE),
              "orientation": list(nib.aff2axcodes(reference_affine)),
              "spacing_mm": [float(x) for x in nib.affines.voxel_sizes(reference_affine)],
              "within_and_between_visit_affines_match": True,
              "held_out_test_images_accessed": False}
    return result


def volume_stats(volume: np.ndarray) -> tuple[float, float]:
    valid = np.isfinite(volume) & (volume != 0)
    if not np.any(valid):
        return 0.0, 1.0
    values = volume[valid]
    return float(values.mean()), max(float(values.std()), 1e-6)


class VolumeCache:
    """At most two visits in RAM; no persistent full-volume cache."""

    def __init__(self, root: Path = ROOT, max_visits=2, max_bytes=384*2**20):
        self.root = Path(root)
        self.max_visits = max_visits
        self.max_bytes = max_bytes
        self.items: OrderedDict[tuple[str, int], dict] = OrderedDict()
        self.nbytes = 0
        self.peak_bytes = 0
        self.load_count = 0

    def get(self, patient: str, timepoint: int, need_mask=False):
        key = (patient, timepoint)
        if key in self.items:
            self.items.move_to_end(key)
            item = self.items[key]
            if need_mask and item["mask"] is None:
                item["mask"] = read_native_mask(patient, timepoint, self.root)[0]
                self.nbytes += item["mask"].nbytes
            return item
        volumes = []
        for modality in MODALITIES:
            image = nib.load(str(visit_path(self.root, patient, timepoint, modality)))
            if image.shape != SHAPE or nib.aff2axcodes(image.affine) != ("L", "P", "S"):
                raise ValueError("unexpected MRI grid or orientation")
            volume = np.asarray(image.dataobj, dtype=np.float32)
            mean, std = volume_stats(volume)
            valid = np.isfinite(volume) & (volume != 0)
            volume[valid] = (volume[valid] - mean) / std
            volume[~valid] = 0
            volumes.append(volume)
        item = {"volumes": volumes, "mask": read_native_mask(patient, timepoint, self.root)[0] if need_mask else None}
        size = sum(v.nbytes for v in volumes) + (item["mask"].nbytes if item["mask"] is not None else 0)
        if size > self.max_bytes:
            raise MemoryError("one visit exceeds cache budget")
        while self.items and (len(self.items) >= self.max_visits or self.nbytes + size > self.max_bytes):
            _, old = self.items.popitem(last=False)
            self.nbytes -= sum(v.nbytes for v in old["volumes"]) + (old["mask"].nbytes if old["mask"] is not None else 0)
        self.items[key] = item
        self.nbytes += size
        self.peak_bytes = max(self.peak_bytes, self.nbytes)
        self.load_count += 1
        return item


def native_to_ras(plane: np.ndarray):
    return np.ascontiguousarray(np.flip(np.flip(plane, axis=0), axis=1).T)


def ras_to_native(plane: np.ndarray):
    return np.ascontiguousarray(np.flip(np.flip(plane.T, axis=0), axis=1))


def reconstruct_native(prediction_128: np.ndarray, original_shape=(240, 240)) -> np.ndarray:
    return ras_to_native(resize_plane(prediction_128, (original_shape[1], original_shape[0]), mask=True))


def extract_cached(item: dict, z: int, size=(128, 128), include_mask=True):
    channels = []
    for volume in item["volumes"]:
        for offset in (-1, 0, 1):
            index = min(max(z + offset, 0), volume.shape[2]-1)
            channels.append(resize_plane(native_to_ras(volume[:, :, index]), size))
    image = np.stack(channels).astype(np.float32, copy=False)
    if not include_mask:
        return image, None
    if item["mask"] is None:
        raise ValueError("target mask was not loaded")
    mask = resize_plane(native_to_ras(item["mask"][:, :, z]), size, mask=True).astype(np.int64)
    return image, mask


def augment_same(image: np.ndarray, mask: np.ndarray, seed: int):
    rng = random.Random(seed)
    turns = rng.randrange(4)
    flip = rng.randrange(2)
    image = np.rot90(image, turns, axes=(-2, -1))
    mask = np.rot90(mask, turns)
    if flip:
        image = np.flip(image, axis=-1)
        mask = np.flip(mask, axis=-1)
    return np.ascontiguousarray(image), np.ascontiguousarray(mask)


class PairSliceDataset(Dataset):
    def __init__(self, pairs: list[dict], samples: list[tuple[int, int]], mode: str,
                 root: Path = ROOT, cache_visits=2, epoch=0, augment=False):
        if mode not in ("b1", "b2"):
            raise ValueError(mode)
        if any(not p["time_eligible"] for p in pairs):
            raise ValueError("untimed pair")
        self.pairs, self.samples, self.mode = pairs, samples, mode
        self.cache = VolumeCache(root, max_visits=cache_visits)
        self.epoch, self.augment = epoch, augment

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        pair_index, z = self.samples[index]
        pair = self.pairs[pair_index]
        patient = pair["patient"]
        current = self.cache.get(patient, pair["current_timepoint"], need_mask=True)
        curr, target = extract_cached(current, z)
        if self.mode == "b1":
            image = curr
        else:
            previous = self.cache.get(patient, pair["previous_timepoint"], need_mask=False)
            prev, _ = extract_cached(previous, z, include_mask=False)
            image = np.concatenate((prev, curr), axis=0)
        if self.augment:
            seed_text = f"20261221:{self.epoch}:{pair_index}:{z}"
            seed = int(hashlib.sha256(seed_text.encode()).hexdigest()[:8], 16)
            image, target = augment_same(image, target, seed)
        return torch.from_numpy(image), torch.from_numpy(target), pair_index, z


def grouped_samples(samples: list[tuple[int, int]], seed: int, epoch: int):
    groups = OrderedDict()
    for pair_index, z in samples:
        groups.setdefault(pair_index, []).append((pair_index, z))
    keys = list(groups)
    random.Random(seed + epoch).shuffle(keys)
    return [sample for key in keys for sample in groups[key]]


def process_rss_mib(pids: list[int]):
    total = 0.0
    for pid in pids:
        try:
            text = subprocess.check_output(["ps", "-o", "rss=", "-p", str(pid)], text=True, stderr=subprocess.DEVNULL)
            total += float(text.strip()) / 1024
        except (subprocess.SubprocessError, ValueError):
            pass
    return total


def benchmark_loaders(train_pairs: list[dict], samples: list[tuple[int, int]], output: Path):
    """Measure cold/warm traversal; worker processes are explicitly shut down."""
    assert_storage()
    probe = samples[:16]
    results = []
    for mode in ("b1", "b2"):
        for workers in (0, 1, 2):
            dataset = PairSliceDataset(train_pairs, probe, mode)
            loader = DataLoader(dataset, batch_size=2, shuffle=False, num_workers=workers,
                                persistent_workers=bool(workers), pin_memory=False)
            record = {"mode": mode, "num_workers": workers, "samples": len(probe)}
            try:
                for phase in ("cold", "warm"):
                    start = time.perf_counter()
                    iterator = iter(loader)
                    pids = [os.getpid()] + [w.pid for w in getattr(iterator, "_workers", [])]
                    peak_rss = 0.0
                    count = 0
                    for images, masks, _, _ in iterator:
                        count += images.shape[0]
                        peak_rss = max(peak_rss, process_rss_mib(pids))
                        assert images.shape[1] == (12 if mode == "b1" else 24)
                        assert masks.shape[-2:] == (128, 128)
                    seconds = time.perf_counter() - start
                    record[f"{phase}_seconds"] = seconds
                    record[f"{phase}_samples_per_s"] = count/seconds
                    record[f"{phase}_combined_rss_mib"] = peak_rss
                record["success"] = True
            except Exception as exc:
                record["success"] = False
                record["error"] = f"{type(exc).__name__}: {exc}"
            finally:
                if workers and getattr(loader, "_iterator", None) is not None:
                    loader._iterator._shutdown_workers()
                del loader, dataset
            record["disk_free_gib"] = bytes_free()/2**30
            results.append(record)
            print(json.dumps(record), flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, indent=2) + "\n")
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    _, selected = load_frozen_partitions()
    preflight = verify_data_assumptions(selected)
    path = Path("reports/day3_private")
    path.mkdir(parents=True, exist_ok=True)
    (path / "preflight.json").write_text(json.dumps(preflight, indent=2) + "\n")
    print(json.dumps({"event": "preflight", **preflight}), flush=True)
    if args.verify_only:
        return
    train_pairs = selected["train"]
    samples = choose_training_slices(train_pairs)
    (path / "training_slices.json").write_text(json.dumps(samples) + "\n")
    benchmark_loaders(train_pairs, samples, path / "loader_benchmark.json")


if __name__ == "__main__":
    main()
