"""Recompute training-only voxel distribution for the frozen Day 4 sample."""
from __future__ import annotations

import json
from pathlib import Path

from day3_data import assert_storage, load_frozen_partitions
from day4_audit import training_balance


def main():
    assert_storage()
    _,selected=load_frozen_partitions()
    samples=[tuple(x) for x in json.loads(Path("reports/day4_private/training_slices.json").read_text())]
    result=training_balance(selected["train"],samples)
    Path("reports/day4_private/day4_balance.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result))


if __name__=="__main__":main()
