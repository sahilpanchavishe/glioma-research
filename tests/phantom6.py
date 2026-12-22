"""SYNTHETIC Day 6 cohort for dry runs: python tests/phantom6.py /tmp/phantom6. Never a research result.

Lockbox patients get empty scan files, so opening one crashes the run.
"""
import json
import sys
from pathlib import Path

import numpy as np
from openpyxl import Workbook

from phantom import write_visit

COUNT = 16


def main(root):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
    from day6_data import FILES, build_pairs, make_split
    names = [f"PatientID_9{i:03d}" for i in range(COUNT)]
    visits = {n: [1, 2, 3] if i % 3 else [1, 3] for i, n in enumerate(names)}
    rng = np.random.default_rng(3)
    days = {n: dict(zip(t, np.cumsum(rng.integers(20, 200, len(t))).tolist())) for n, t in visits.items()}
    del days[names[15]][visits[names[15]][0]]  # one missing date
    old = {"seed": 20261221, "train": names[:3], "validation": names[3:5], "test": names[5:6]}
    pairs = build_pairs(visits, days)
    config = json.loads((Path(__file__).resolve().parents[1]/"configs/day6_cv.json").read_text())
    config.update(lockbox_patients=3, folds=3, seeds=[11, 22], steps_per_run=24)
    config["analysis"]["bootstrap_samples"] = 2000
    (root/"dry6.json").parent.mkdir(parents=True, exist_ok=True)
    (root/"dry6.json").write_text(json.dumps(config))
    lockbox = set(make_split(pairs, old, config)["lockbox"])
    for n in names:
        for t in visits[n]:
            if n in lockbox:
                folder = root/"data/raw/MU-Glioma-Post"/n/f"Timepoint_{t}"
                folder.mkdir(parents=True, exist_ok=True)
                for m in FILES:
                    (folder/f"{n}_Timepoint_{t}_{m}.nii.gz").write_bytes(b"")
            else:
                write_visit(root, n, t, np.random.default_rng([names.index(n), t]), 7+2*t)
    (root/f"data/raw/MU-Glioma-Post/{names[7]}/Timepoint_4").mkdir(exist_ok=True)  # visit with no files
    out = root/"reports/day2_private"
    out.mkdir(parents=True, exist_ok=True)
    (out/"splits.json").write_text(json.dumps(old))
    (out/"pairs.json").write_text(json.dumps([p for p in pairs if p["patient"] in names[:6]]))
    book = Workbook()
    sheet = book.active
    sheet.title = "MU Glioma Post"
    sheet.append(["Patient_ID"]+[f"Number of Days from Diagnosis to MRI (Timepoint_{t}) " for t in range(1, 7)])
    for n in names:
        sheet.append([n]+[days[n].get(t) for t in range(1, 7)])
    (root/"data/metadata").mkdir(parents=True, exist_ok=True)
    book.save(root/"data/metadata/MU-Glioma-Post_ClinicalData-July2025.xlsx")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
