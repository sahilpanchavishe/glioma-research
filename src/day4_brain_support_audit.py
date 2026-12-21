"""Training-only audit of MRI-derived support; no validation or test masks."""
from __future__ import annotations

import json
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage

from day3_data import ROOT, assert_storage, load_frozen_partitions, read_native_mask
from preprocessing import MODALITIES, visit_path


def main():
    assert_storage()
    _, selected=load_frozen_partitions()
    foreground=raw_outside=dilated_outside=0
    for pair in selected["train"]:
        patient,current=pair["patient"],pair["current_timepoint"]
        gt,_,_=read_native_mask(patient,current)
        union=np.zeros(gt.shape,dtype=bool)
        for modality in MODALITIES:
            image=nib.load(str(visit_path(ROOT,patient,current,modality)))
            volume=np.asarray(image.dataobj)
            union |= np.isfinite(volume)&(volume!=0)
        tumor=gt>0
        foreground+=int(tumor.sum())
        raw_outside+=int(np.count_nonzero(tumor&~union))
        support=ndimage.binary_dilation(union,iterations=1)
        dilated_outside+=int(np.count_nonzero(tumor&~support))
    result={"training_pairs":len(selected["train"]),"foreground_voxels":foreground,
            "outside_raw_mri_union":raw_outside,"outside_one_voxel_dilation":dilated_outside,
            "validation_or_test_masks_accessed":False}
    path=Path("reports/day4_private/brain_support_audit.json")
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result))


if __name__=="__main__":main()
