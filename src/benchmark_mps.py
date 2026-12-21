"""Small forward/backward MPS benchmark; never runs a training epoch."""
from __future__ import annotations

import json
import math
import resource
import shutil
import statistics
import time
from pathlib import Path

import torch

from preprocessing import PairDataset, TinyUNet, VisitDataset, make_loader


def sync():
    torch.mps.synchronize()


def benchmark_batch(batch_size: int, repeats=3):
    torch.manual_seed(7)
    model = TinyUNet().to("mps")
    x = torch.randn(batch_size, 12, 128, 128, device="mps")
    target = torch.randint(0, 5, (batch_size, 128, 128), device="mps")
    samples = []
    for index in range(repeats + 1):
        model.zero_grad(set_to_none=True)
        sync(); start = time.perf_counter()
        logits = model(x)
        loss = torch.nn.functional.cross_entropy(logits, target)
        sync(); forward = time.perf_counter() - start
        start = time.perf_counter()
        loss.backward()
        sync(); backward = time.perf_counter() - start
        if index:
            samples.append({"forward_s": forward, "backward_s": backward,
                            "mps_allocated_mib": torch.mps.current_allocated_memory()/2**20,
                            "mps_driver_mib": torch.mps.driver_allocated_memory()/2**20,
                            "process_maxrss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20})
    return {"batch_size": batch_size, "forward_median_s": statistics.median(x["forward_s"] for x in samples),
            "backward_median_s": statistics.median(x["backward_s"] for x in samples),
            "max_mps_allocated_mib": max(x["mps_allocated_mib"] for x in samples),
            "max_mps_driver_mib": max(x["mps_driver_mib"] for x in samples),
            "max_process_rss_mib": max(x["process_maxrss_mib"] for x in samples),
            "parameters": sum(p.numel() for p in model.parameters())}


def main():
    free = shutil.disk_usage(".").free
    if free < 6 * 2**30:
        raise RuntimeError("less than 6 GiB free; benchmark stopped")
    if not torch.backends.mps.is_available():
        raise RuntimeError("PyTorch MPS is unavailable")
    audit = json.loads(Path("reports/day1_private/audit.json").read_text())
    pairs = json.loads(Path("reports/day2_private/pairs.json").read_text())
    root = Path("data/raw/MU-Glioma-Post")
    visit = VisitDataset(audit["observations"][:1], root, slices=(77,))
    pair = PairDataset([next(x for x in pairs if x["time_eligible"])], root, slices=(77,))
    t0 = time.perf_counter(); vb = next(iter(make_loader(visit))); visit_load = time.perf_counter()-t0
    t0 = time.perf_counter(); pb = next(iter(make_loader(pair))); pair_load = time.perf_counter()-t0
    t0 = time.perf_counter(); next(iter(make_loader(visit))); warm_visit_load = time.perf_counter()-t0
    t0 = time.perf_counter(); next(iter(make_loader(pair))); warm_pair_load = time.perf_counter()-t0
    assert vb["image"].shape == (1, 12, 128, 128) and vb["mask"].shape == (1, 128, 128)
    assert pb["previous"].shape == pb["current"].shape == (1, 12, 128, 128)
    results = [benchmark_batch(1), benchmark_batch(2)]
    cohort_visits = 596  # TCIA collection description; planning scenario only
    slices_per_visit = 155
    bytes_per_visit = 240*240*slices_per_visit*(4*2+1)  # four float16 scans and one uint8 mask
    batch2 = results[1]
    step = batch2["forward_median_s"] + batch2["backward_median_s"]
    steps_epoch = math.ceil(cohort_visits*slices_per_visit/2)
    metrics = {"torch": torch.__version__, "device": "mps", "input_shape": [12, 128, 128],
               "measurements": results, "cold_visit_loader_s": visit_load, "cold_pair_loader_s": pair_load,
               "warm_visit_loader_s": warm_visit_load, "warm_pair_loader_s": warm_pair_load,
               "disk_free_gib": free/2**30, "cohort_scenario_visits": cohort_visits,
               "steps_per_epoch_batch2_all_slices": steps_epoch,
               "compute_hours_per_epoch": steps_epoch*step/3600,
               "compute_hours_100_epochs": steps_epoch*step*100/3600,
               "warm_io_plus_compute_hours_per_epoch": (cohort_visits*slices_per_visit*warm_visit_load + steps_epoch*step)/3600,
               "float16_full_volume_cache_gib": cohort_visits*bytes_per_visit/2**30}
    path = Path("reports/day2_private/benchmark.json")
    path.write_text(json.dumps(metrics, indent=2) + "\n")
    report_path = Path("reports/day2_preprocessing.md")
    report = report_path.read_text()
    insertion = f"""The Apple M1 MPS pilot used a 12-channel, 5-class, base-width-8 U-Net ({results[0]['parameters']:,} parameters) at 128 × 128. Batch 1 median forward/backward times were {results[0]['forward_median_s']:.3f}/{results[0]['backward_median_s']:.3f} s; batch 2 times were {results[1]['forward_median_s']:.3f}/{results[1]['backward_median_s']:.3f} s (one warmup, three measured repetitions). Batch 2 maximum sampled post-backward PyTorch MPS allocated/driver memory was {results[1]['max_mps_allocated_mib']:.1f}/{results[1]['max_mps_driver_mib']:.1f} MiB; process maximum RSS was {results[1]['max_process_rss_mib']:.1f} MiB. A cold real-data visit/pair loader sample took {visit_load:.2f}/{pair_load:.2f} s; repeating that sample with cached normalization statistics took {warm_visit_load:.2f}/{warm_pair_load:.2f} s. These are forward/backward smoke tests on random tensors, not training throughput or model accuracy.

Using the [TCIA collection's 596-visit count](https://www.cancerimagingarchive.net/collection/mu-glioma-post/) as a planning scenario, all 155 slices per visit would give {steps_epoch:,} batch-2 steps per epoch. The measured **compute-only** rate implies {metrics['compute_hours_per_epoch']:.2f} h/epoch or {metrics['compute_hours_100_epochs']:.1f} h for 100 epochs. A direct extrapolation that also charges the one-sample warm compressed-file loader time for every slice is {metrics['warm_io_plus_compute_hours_per_epoch']:.1f} h/epoch; this is a rough I/O scenario, not a measured training epoch. Validation, optimizer updates, augmentation, thermal throttling, and paired-input overhead are excluded. A persistent whole-volume float16 cache plus uint8 masks would require about {metrics['float16_full_volume_cache_gib']:.1f} GiB, exceeding the current {metrics['disk_free_gib']:.1f} GiB free and the 6 GiB reserve. On-demand slices avoid this cache.
"""
    report = report.replace("The measured benchmark and estimates are written below by `src/benchmark_mps.py` after execution.", insertion)
    report_path.write_text(report)
    print(json.dumps({"batch_1": results[0], "batch_2": results[1], "disk_free_gib": metrics["disk_free_gib"]}))


if __name__ == "__main__":
    main()
