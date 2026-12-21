"""Write a SYNTHETIC cohort with the project's file layout and counts, for a dry run.

  python tests/phantom.py /tmp/phantom

Test-patient scans are deliberately not written, so any attempt to read them fails.
Nothing produced from this data is a research result.
"""
import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np

SHAPE = (240, 240, 155)
AFFINE = np.diag([-1., -1., 1., 1.])


def ellipsoid(centre, radii):
    x, y, z = np.ogrid[:240, :240, :155]
    return sum(((a-c)/r)**2 for a, c, r in zip((x, y, z), centre, radii)) <= 1


def write_visit(root, patient, timepoint, rng, size):
    folder = root/"data/raw/MU-Glioma-Post"/patient/f"Timepoint_{timepoint}"
    folder.mkdir(parents=True, exist_ok=True)
    brain = ellipsoid((120, 120, 75), (68, 86, 62))
    centre = (120+rng.integers(-25, 25), 120+rng.integers(-30, 30), 75+rng.integers(-15, 15))
    mask = np.zeros(SHAPE, np.uint8)
    for label, r in ((2, 2.2), (3, 1.3), (1, .8), (4, .5)):
        mask[ellipsoid(centre, (size*r,)*3) & brain] = label
    contrast = {"brain_t1c": (0, 20, 20, 160, -60), "brain_t1n": (0, -30, -10, 10, -60),
                "brain_t2f": (0, 40, 120, 80, -70), "brain_t2w": (0, 60, 70, 50, 150)}
    noise = np.repeat(rng.normal(0, 12, (240, 240, 31)), 5, axis=2)
    for name, values in contrast.items():
        image = np.where(brain, 200+np.asarray(values)[mask]+noise, 0).astype(np.int16)
        nib.save(nib.Nifti1Image(image, AFFINE), folder/f"{patient}_Timepoint_{timepoint}_{name}.nii.gz")
    nib.save(nib.Nifti1Image(mask, AFFINE), folder/f"{patient}_Timepoint_{timepoint}_tumorMask.nii.gz")


def main(root):
    nib.openers.Opener.default_compresslevel = 1
    rng = np.random.default_rng(0)
    names = [f"SYNTH_{i:02d}" for i in range(25)]
    splits = {"seed": 20261221, "train": names[:17], "validation": names[17:21], "test": names[21:]}
    # 34 + 6 + 5 timed pairs and 2 untimed ones, as in the real manifest.
    visits = {n: 3 for n in names[:17]} | dict(zip(names[17:], (3, 3, 2, 2, 3, 3, 3, 2)))
    pairs = []
    for name in names:
        for t in range(1, visits[name]):
            gap = int(rng.integers(20, 200))
            timed = not (name in splits["test"] and sum(not p["time_eligible"] for p in pairs) < 2)
            pairs.append({"patient": name, "previous_timepoint": t, "current_timepoint": t+1,
                          "elapsed_days": gap if timed else None, "time_eligible": timed})
        if name not in splits["test"]:
            for t in range(1, visits[name]+1):
                write_visit(root, name, t, np.random.default_rng([names.index(name), t]), 7+2*t)
    out = root/"reports/day2_private"
    out.mkdir(parents=True, exist_ok=True)
    (out/"splits.json").write_text(json.dumps(splits))
    (out/"pairs.json").write_text(json.dumps(pairs))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
