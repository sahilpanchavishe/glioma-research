"""Day 6 cohort, lockbox, folds and a compressed on-disk slice cache.

No torch import, so manifest and cache code can be checked anywhere. Lockbox
patients are removed before any imaging path is built.

The cache holds MRI z-scores quantised to 8 bits (0 = background, step 0.059 SD,
clipped to -5..10 SD) inside the Day 5 crop, zlib-compressed one slice at a time.
Reference masks used for scoring are read from the original files, not the cache.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import zlib
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from audit_dataset import clinical_days

ROOT = Path("data/raw/MU-Glioma-Post")
CLINICAL = Path("data/metadata/MU-Glioma-Post_ClinicalData-July2025.xlsx")
CACHE = Path("data/processed/day6_cache")
PRIVATE = Path("reports/day6_private")
FILES = ("brain_t1c", "brain_t1n", "brain_t2f", "brain_t2w", "tumorMask")
LOW, HIGH = -5.0, 10.0


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix+".tmp")
    temp.write_text(json.dumps(value, indent=1)+"\n")
    os.replace(temp, path)


# ---------------------------------------------------------------- cohort
def complete_visits(root=ROOT):
    """Visits with four MRI files and a mask, found by file name only."""
    visits, incomplete = defaultdict(list), []
    for folder in sorted(Path(root).glob("PatientID_*/Timepoint_*")):
        patient, timepoint = folder.parent.name, int(folder.name.split("_")[1])
        if all((folder/f"{patient}_Timepoint_{timepoint}_{m}.nii.gz").exists() for m in FILES):
            visits[patient].append(timepoint)
        else:
            incomplete.append((patient, timepoint))
    return {p: sorted(t) for p, t in visits.items()}, incomplete


def build_pairs(visits, days):
    """Adjacent observed visits, the Day 2 rule. Untimed pairs are kept but flagged."""
    pairs = []
    for patient in sorted(visits):
        for a, b in zip(visits[patient], visits[patient][1:]):
            known = days.get(patient, {})
            gap = known[b]-known[a] if a in known and b in known else None
            timed = gap is not None and gap > 0
            pairs.append({"patient": patient, "previous_timepoint": a, "current_timepoint": b,
                          "elapsed_days": gap if timed else None, "time_eligible": timed})
    return pairs


def make_split(pairs, old, config):
    """Lockbox = the 4 untouched Day 2 test patients plus patients never used before."""
    counts = defaultdict(int)
    for p in pairs:
        counts[p["patient"]] += p["time_eligible"]
    usable = sorted(p for p, n in counts.items() if n)
    seen = set(old["train"]) | set(old["validation"])
    rng = random.Random(config["split_seed"])
    lockbox = sorted(set(old["test"]))
    fresh = [p for p in usable if p not in seen and p not in lockbox]
    lockbox += rng.sample(fresh, config["lockbox_patients"]-len(lockbox))
    development = [p for p in usable if p not in lockbox]
    rng.shuffle(development)
    development.sort(key=lambda p: -counts[p])  # stable: random order within equal pair counts
    folds = [[] for _ in range(config["folds"])]
    load = [0]*len(folds)
    for p in development:  # most pairs first, into the lightest fold
        k = min(range(len(folds)), key=lambda i: (load[i], len(folds[i])))
        folds[k].append(p)
        load[k] += counts[p]
    return {"seed": config["split_seed"], "lockbox": sorted(lockbox), "folds": [sorted(f) for f in folds],
            "used_before_day6": sorted(seen & set(development))}


def prepare(config, root=ROOT, clinical=CLINICAL):
    """Create the frozen split once; later calls verify it instead of remaking it."""
    old = json.loads(Path("reports/day2_private/splits.json").read_text())
    old_pairs = json.loads(Path("reports/day2_private/pairs.json").read_text())
    visits, incomplete = complete_visits(root)
    pairs = build_pairs(visits, clinical_days(clinical))
    key = lambda p: (p["patient"], p["previous_timepoint"], p["current_timepoint"], p["time_eligible"], p["elapsed_days"] if p["time_eligible"] else None)
    ours = {key(p) for p in pairs}
    lost = [p for p in old_pairs if key(p) not in ours]
    if lost:
        raise ValueError(f"{len(lost)} Day 2 pairs are not reproduced by the full manifest")
    split = make_split(pairs, old, config)
    for path, value in ((PRIVATE/"split.json", split), (PRIVATE/"pairs.json", pairs)):
        if path.exists() and json.loads(path.read_text()) != json.loads(json.dumps(value)):
            raise ValueError(f"{path} would change; the Day 6 split is frozen")
        if not path.exists():
            write_json(path, value)
    summary = {"patients_with_scans": len(visits), "complete_visits": sum(map(len, visits.values())),
               "incomplete_visits": len(incomplete), "pairs": len(pairs), "timed_pairs": sum(p["time_eligible"] for p in pairs),
               "lockbox_patients": len(split["lockbox"]), "development_patients": sum(map(len, split["folds"])),
               "development_pairs": len(development_pairs(split, pairs)), "patients_per_fold": [len(f) for f in split["folds"]],
               "pairs_per_fold": [len([p for p in pairs if p["time_eligible"] and p["patient"] in f]) for f in split["folds"]],
               "development_patients_used_before_day6": len(split["used_before_day6"])}
    write_json(PRIVATE/"cohort.json", summary)
    return summary


def development_pairs(split, pairs):
    allowed = {p for fold in split["folds"] for p in fold}
    if allowed & set(split["lockbox"]):
        raise ValueError("lockbox overlaps development")
    return [p for p in pairs if p["time_eligible"] and p["patient"] in allowed]


def load_development():
    split = json.loads((PRIVATE/"split.json").read_text())
    return split, development_pairs(split, json.loads((PRIVATE/"pairs.json").read_text()))


def visit_keys(pairs):
    return sorted({(p["patient"], p[k]) for p in pairs for k in ("previous_timepoint", "current_timepoint")})


# ----------------------------------------------------------------- cache
def quantise(z, valid):
    out = np.zeros(z.shape, np.uint8)
    out[valid] = np.clip(np.rint((z[valid]-LOW)*254/(HIGH-LOW)), 0, 254).astype(np.uint8)+1
    return out


TABLE = np.concatenate(([0.0], np.arange(255)*(HIGH-LOW)/254+LOW)).astype(np.float32)


def visit_name(key):
    return f"{key[0]}_T{key[1]}"


def cache_visit(job):
    key, crop, dilation, root, out = job
    index_path = Path(out)/f"{visit_name(key)}.json"
    if index_path.exists():
        return json.loads(index_path.read_text())
    from day3_data import SHAPE, VolumeCache, native_to_ras  # heavy imports stay in the worker
    from day4_data import mri_brain_support
    item = VolumeCache(Path(root), max_visits=1, max_bytes=2**30).get(*key, need_mask=True)
    top, left, h, w = crop["top"], crop["left"], crop["height"], crop["width"]
    cut = lambda plane: native_to_ras(plane)[top:top+h, left:left+w]
    support = mri_brain_support(item["volumes"], dilation)
    brain = np.any([v != 0 for v in item["volumes"]], axis=0)
    mask = item["mask"]
    images = [quantise(v, v != 0) for v in item["volumes"]]
    blob, offsets = [], [0]
    for z in range(SHAPE[2]):
        blob.append(zlib.compress(np.stack([cut(v[:, :, z]) for v in images]).tobytes(), 1))
        offsets.append(offsets[-1]+len(blob[-1]))
    small = np.stack([cut(mask[:, :, z]) for z in range(SHAPE[2])])
    inside = np.stack([cut(support[:, :, z]) for z in range(SHAPE[2])])
    brain_cut = np.stack([cut(brain[:, :, z]) for z in range(SHAPE[2])])
    record = {"offsets": offsets, "tumor_slices": np.flatnonzero((small > 0).any((1, 2))).tolist(),
              "class_slices": {str(c): np.flatnonzero((small == c).any((1, 2))).tolist() for c in range(1, 5)},
              "brain_slices": np.flatnonzero(brain_cut.sum((1, 2)) > 1000).tolist(),
              "support_slices": np.flatnonzero(inside.any((1, 2))).tolist(),
              "brain_fraction_outside_crop": float(1-brain_cut.sum()/max(int(brain.sum()), 1)),
              "tumour_voxels_outside_crop": int(np.count_nonzero(mask)-np.count_nonzero(small)),
              "tumour_voxels": int(np.count_nonzero(mask))}
    base = Path(out)/visit_name(key)
    for suffix, data in ((".img", b"".join(blob)), (".msk", zlib.compress(small.astype(np.uint8).tobytes(), 1)),
                         (".sup", zlib.compress(np.packbits(inside).tobytes(), 1))):
        temp = Path(str(base)+suffix+".tmp")
        temp.write_bytes(data)
        os.replace(temp, str(base)+suffix)
    write_json(index_path, record)  # written last: its presence means the visit is complete
    return record


def build_cache(keys, config, workers=4, root=ROOT, out=CACHE, progress=None):
    Path(out).mkdir(parents=True, exist_ok=True)
    jobs = [(k, config["crop"], config["inference_brain_support_dilation_voxels"], str(root), str(out)) for k in keys]
    records = {}
    with ProcessPoolExecutor(workers) as pool:
        for n, (key, record) in enumerate(zip(keys, pool.map(cache_visit, jobs))):
            records[key] = record
            if progress:
                progress(n+1, len(keys))
    return records


class SliceStore:
    """Reads single slices from the cache. Safe to share between threads."""

    def __init__(self, keys, crop, out=CACHE):
        self.h, self.w, self.out, self.index = crop["height"], crop["width"], str(out), {}
        for key in keys:
            path = Path(out)/f"{visit_name(key)}.json"
            if not path.exists():
                raise FileNotFoundError(f"visit missing from cache: run --stage cache ({path.name})")
            self.index[key] = json.loads(path.read_text())
        self.masks = {}

    def slab(self, key, z):
        """12 channels in the Day 2 order: modality, then z-1, z, z+1, with clamped ends."""
        offsets = self.index[key]["offsets"]
        depth = len(offsets)-1
        planes = [min(max(z+d, 0), depth-1) for d in (-1, 0, 1)]
        low, high = planes[0], planes[-1]
        with open(f"{self.out}/{visit_name(key)}.img", "rb") as handle:
            handle.seek(offsets[low])
            data = handle.read(offsets[high+1]-offsets[low])
        read = {k: np.frombuffer(zlib.decompress(data[offsets[k]-offsets[low]:offsets[k+1]-offsets[low]]), np.uint8).reshape(4, self.h, self.w)
                for k in range(low, high+1)}
        return np.stack([read[k] for k in planes], 1).reshape(12, self.h, self.w)

    def mask(self, key):
        """Whole cropped mask, kept compressed in RAM."""
        if key not in self.masks:
            self.masks[key] = Path(f"{self.out}/{visit_name(key)}.msk").read_bytes()
        return np.frombuffer(zlib.decompress(self.masks[key]), np.uint8).reshape(-1, self.h, self.w)

    def support(self, key):
        raw = np.frombuffer(zlib.decompress(Path(f"{self.out}/{visit_name(key)}.sup").read_bytes()), np.uint8)
        depth = len(self.index[key]["offsets"])-1
        return np.unpackbits(raw, count=depth*self.h*self.w).reshape(depth, self.h, self.w).astype(bool)


# -------------------------------------------------------------- sampling
def rng_for(*parts):
    return random.Random(int(hashlib.sha256(":".join(map(str, parts)).encode()).hexdigest()[:16], 16))


def draw(record, rng, n_fg, n_bg):
    """One slice per present class, then more tumour slices, then tumour-free brain.

    Small lesions may give fewer tumour slices than asked for; they are not dropped.
    """
    fg = []
    for c in rng.sample("1234", 4):
        options = [z for z in record["class_slices"][c] if z not in fg]
        if options and len(fg) < n_fg:
            fg.append(rng.choice(options))
    rest = [z for z in record["tumor_slices"] if z not in fg]
    rng.shuffle(rest)
    fg += rest[:n_fg-len(fg)]
    tumour = set(record["tumor_slices"])
    bg = [z for z in record["brain_slices"] if z not in tumour]
    rng.shuffle(bg)
    return fg, bg[:n_bg]


def batches(store, pairs, config, seed):
    """Endless batches, half tumour and half tumour-free, redrawn every pass."""
    half, epoch = config["batch_size"]//2, 0
    while True:
        fg, bg = [], []
        for i, p in enumerate(pairs):
            a, b = draw(store.index[(p["patient"], p["current_timepoint"])], rng_for("draw", seed, epoch, i),
                        config["foreground_slices_per_pair"], config["background_slices_per_pair"])
            fg += [(i, z) for z in a]
            bg += [(i, z) for z in b]
        rng = rng_for("order", seed, epoch)
        rng.shuffle(fg)
        rng.shuffle(bg)
        n = min(len(fg), len(bg))//half
        if not n:
            raise ValueError("no batches could be formed")
        for k in range(n):
            yield fg[k*half:(k+1)*half]+bg[k*half:(k+1)*half]
        epoch += 1


def collate(store, pairs, batch, histories, max_history, drop):
    """uint8 images (B, max_history+1, 12, H, W); missing visits are zeros on the left."""
    images = np.zeros((len(batch), max_history+1, 12, store.h, store.w), np.uint8)
    days = np.zeros((len(batch), max_history), np.float32)
    present = np.zeros((len(batch), max_history), np.float32)
    targets = np.zeros((len(batch), store.h, store.w), np.int64)
    for b, (i, z) in enumerate(batch):
        patient, current = pairs[i]["patient"], pairs[i]["current_timepoint"]
        images[b, -1] = store.slab((patient, current), z)
        targets[b] = store.mask((patient, current))[z]
        chain = [] if (drop[b] or not max_history) else histories[i]
        for k, (timepoint, gap) in enumerate(chain):
            slot = max_history-len(chain)+k
            images[b, slot] = store.slab((patient, timepoint), z)
            days[b, slot], present[b, slot] = gap, 1.0
    return images, days, present, targets
