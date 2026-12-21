"""Lazy 2.5D MRI loading, RAS orientation, and pilot PyTorch datasets."""
from __future__ import annotations

from pathlib import Path

import nibabel as nib
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader

MODALITIES = ("brain_t1c", "brain_t1n", "brain_t2f", "brain_t2w")


def filter_partition(rows: list[dict], splits: dict, partition: str) -> list[dict]:
    """Select complete patient groups before constructing either dataset."""
    if partition not in ("train", "validation", "test"):
        raise ValueError(f"unknown partition: {partition}")
    allowed = set(splits[partition])
    return [row for row in rows if row["patient"] in allowed]


def visit_path(root: Path, patient: str, timepoint: int, modality: str) -> Path:
    name = f"{patient}_Timepoint_{timepoint}_{modality}.nii.gz"
    return root / patient / f"Timepoint_{timepoint}" / name


def zscore_nonzero(data: np.ndarray) -> np.ndarray:
    data = np.asarray(data, dtype=np.float32)
    valid = np.isfinite(data) & (data != 0)
    out = np.zeros(data.shape, dtype=np.float32)
    if valid.any():
        mean = float(data[valid].mean())
        std = float(data[valid].std())
        out[valid] = (data[valid] - mean) / max(std, 1e-6)
    return out


def resize_plane(data: np.ndarray, size: tuple[int, int], mask: bool = False) -> np.ndarray:
    """size is (height, width); label maps use nearest-neighbour interpolation."""
    if mask:
        image = Image.fromarray(np.asarray(data, dtype=np.uint8))
        return np.asarray(image.resize((size[1], size[0]), Image.Resampling.NEAREST), dtype=np.uint8)
    image = Image.fromarray(np.asarray(data, dtype=np.float32), mode="F")
    return np.asarray(image.resize((size[1], size[0]), Image.Resampling.BILINEAR), dtype=np.float32)


class SliceExtractor:
    """Keep only scalar modality statistics; never cache full MRI volumes."""

    def __init__(self, root: Path, size: tuple[int, int] = (128, 128)):
        self.root, self.size = Path(root), size
        self.stats: dict[tuple[str, int, str], tuple[float, float]] = {}

    def _image(self, patient: str, timepoint: int, modality: str):
        image = nib.load(str(visit_path(self.root, patient, timepoint, modality)))
        axes = nib.aff2axcodes(image.affine)
        if axes[0] not in ("L", "R") or axes[1] not in ("A", "P") or axes[2] not in ("S", "I"):
            raise ValueError(f"unsupported slice orientation {axes}")
        return image, axes

    def _stats(self, patient: str, timepoint: int, modality: str, image):
        key = (patient, timepoint, modality)
        if key not in self.stats:
            data = np.asarray(image.dataobj, dtype=np.float32)
            valid = np.isfinite(data) & (data != 0)
            if valid.any():
                mean = float(data[valid].mean())
                std = float(data[valid].std())
                self.stats[key] = (mean, max(std, 1e-6))
            else:
                self.stats[key] = (0.0, 1.0)
            del data
        return self.stats[key]

    @staticmethod
    def _ras_plane(plane: np.ndarray, axes) -> np.ndarray:
        if axes[0] == "L":
            plane = np.flip(plane, axis=0)
        if axes[1] == "P":
            plane = np.flip(plane, axis=1)
        return np.ascontiguousarray(plane.T)

    def extract(self, patient: str, timepoint: int, z: int):
        channels = []
        for modality in MODALITIES:
            image, axes = self._image(patient, timepoint, modality)
            if not 0 <= z < image.shape[2]:
                raise IndexError(z)
            mean, std = self._stats(patient, timepoint, modality, image)
            native_z = image.shape[2] - 1 - z if axes[2] == "I" else z
            native_indices = [min(max(native_z + (-d if axes[2] == "I" else d), 0), image.shape[2] - 1) for d in (-1, 0, 1)]
            slab = np.asarray(image.dataobj[:, :, min(native_indices):max(native_indices) + 1], dtype=np.float32)
            for index in native_indices:
                plane = slab[:, :, index - min(native_indices)]
                plane = self._ras_plane(plane, axes)
                valid = np.isfinite(plane) & (plane != 0)
                norm = np.zeros(plane.shape, dtype=np.float32)
                norm[valid] = (plane[valid] - mean) / std
                channels.append(resize_plane(norm, self.size))
            del slab
        mask_image, axes = self._image(patient, timepoint, "tumorMask")
        native_z = mask_image.shape[2] - 1 - z if axes[2] == "I" else z
        mask = np.asarray(mask_image.dataobj[:, :, native_z], dtype=np.uint8)
        mask = resize_plane(self._ras_plane(mask, axes), self.size, mask=True)
        return np.stack(channels).astype(np.float32), mask.astype(np.int64)


class VisitDataset(Dataset):
    def __init__(self, observations: list[dict], root: Path, size=(128, 128), slices=(40, 77, 115)):
        self.items = [(o["patient"], o["timepoint"], z) for o in observations for z in slices]
        self.extractor = SliceExtractor(root, size)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        patient, timepoint, z = self.items[index]
        image, mask = self.extractor.extract(patient, timepoint, z)
        return {"image": torch.from_numpy(image), "mask": torch.from_numpy(mask),
                "patient": patient, "timepoint": timepoint, "slice": z}


class PairDataset(Dataset):
    def __init__(self, pairs: list[dict], root: Path, size=(128, 128), slices=(40, 77, 115)):
        eligible = [p for p in pairs if p["time_eligible"]]
        self.items = [(p, z) for p in eligible for z in slices]
        self.extractor = SliceExtractor(root, size)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        pair, z = self.items[index]
        prev, previous_mask = self.extractor.extract(pair["patient"], pair["previous_timepoint"], z)
        curr, current_mask = self.extractor.extract(pair["patient"], pair["current_timepoint"], z)
        return {"previous": torch.from_numpy(prev), "current": torch.from_numpy(curr),
                "previous_mask": torch.from_numpy(previous_mask), "current_mask": torch.from_numpy(current_mask),
                "elapsed_days": torch.tensor(pair["elapsed_days"], dtype=torch.float32),
                "volume_change_ml": torch.tensor(pair["total_labels_1_3_change_ml"], dtype=torch.float32),
                "patient": pair["patient"], "slice": z}


def make_loader(dataset: Dataset, batch_size=1, shuffle=False):
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=0, pin_memory=False)


class ConvBlock(torch.nn.Module):
    def __init__(self, input_channels: int, output_channels: int):
        super().__init__()
        self.layers = torch.nn.Sequential(
            torch.nn.Conv2d(input_channels, output_channels, 3, padding=1),
            torch.nn.GroupNorm(4, output_channels), torch.nn.ReLU(inplace=True),
            torch.nn.Conv2d(output_channels, output_channels, 3, padding=1),
            torch.nn.GroupNorm(4, output_channels), torch.nn.ReLU(inplace=True))

    def forward(self, x):
        return self.layers(x)


class TinyUNet(torch.nn.Module):
    def __init__(self, input_channels=12, classes=5, base=8):
        super().__init__()
        self.enc1 = ConvBlock(input_channels, base)
        self.enc2 = ConvBlock(base, 2 * base)
        self.bottom = ConvBlock(2 * base, 4 * base)
        self.pool = torch.nn.MaxPool2d(2)
        self.up2 = torch.nn.ConvTranspose2d(4 * base, 2 * base, 2, stride=2)
        self.dec2 = ConvBlock(4 * base, 2 * base)
        self.up1 = torch.nn.ConvTranspose2d(2 * base, base, 2, stride=2)
        self.dec1 = ConvBlock(2 * base, base)
        self.head = torch.nn.Conv2d(base, classes, 1)

    def forward(self, x):
        a = self.enc1(x)
        b = self.enc2(self.pool(a))
        c = self.bottom(self.pool(b))
        d = self.dec2(torch.cat((self.up2(c), b), dim=1))
        return self.head(self.dec1(torch.cat((self.up1(d), a), dim=1)))
