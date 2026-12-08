"""Processed iris images, training-only augmentations and stable eye labels."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping

import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset

from src.evaluation import resolve_processed_paths


class _IrisDataset(Dataset):
    def __init__(
        self, df: pd.DataFrame, processed_dir: str | Path, *, augment: bool = False,
        rgb: bool = False, label_col: str = "class_idx",
        class_to_idx: Mapping[int | str, int] | None = None,
    ) -> None:
        self.root = Path(processed_dir)
        self.frame = resolve_processed_paths(df, processed_dir=self.root, merge_seg_metadata=False)
        labels = self.frame[label_col]
        if labels.empty or labels.isna().any() or self.frame.rel_path.duplicated().any():
            raise ValueError("Expected unique image paths and non-empty, non-null labels.")
        self.class_to_idx = (dict(class_to_idx) if class_to_idx is not None
                             else {k: i for i, k in enumerate(sorted(labels.unique().tolist()))})
        if set(self.class_to_idx.values()) != set(range(len(self.class_to_idx))):
            raise ValueError("class_to_idx must map onto consecutive labels starting at zero.")
        mapped = labels.map(self.class_to_idx)
        if mapped.isna().any():
            raise ValueError("An eye in this split is absent from the training label map.")
        self.labels = mapped.astype(int).tolist()
        self.rgb = rgb
        self.augment = augment
        self.transform = self._make_transform() if augment else None

    def _make_transform(self):
        raise NotImplementedError

    def __len__(self) -> int:
        return len(self.labels)

    def _read(self, relative: str, size: tuple[int, int]) -> Image.Image:
        with Image.open(self.root / relative) as im:
            if im.size != size:
                raise ValueError(f"{relative}: expected {size} (width, height), got {im.size}")
            return im.convert("L")

    @staticmethod
    def _tensor(image: Image.Image) -> torch.Tensor:
        return torch.frombuffer(bytearray(image.tobytes()), dtype=torch.uint8).view(
            1, image.height, image.width
        ).float().div_(255)

    def _normalize(self, x: torch.Tensor) -> torch.Tensor:
        if self.rgb:
            mean = x.new_tensor([0.485, 0.456, 0.406])[:, None, None]
            std = x.new_tensor([0.229, 0.224, 0.225])[:, None, None]
            return (x.expand(3, -1, -1) - mean) / std
        return (x - 0.449) / 0.226


class IrisROIDataset(_IrisDataset):
    """Return (normalized 224x224 ROI, contiguous label, raw relative path)."""

    def _make_transform(self):
        from torchvision.transforms import ColorJitter, Compose, RandomAffine

        return Compose([RandomAffine(10, translate=(0.04, 0.04), scale=(0.95, 1.05)),
                        ColorJitter(brightness=0.15, contrast=0.15)])

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, str]:
        row = self.frame.iloc[index]
        image = self._read(row.roi_path, (224, 224))
        if self.transform is not None:
            image = self.transform(image)
        return self._normalize(self._tensor(image)), self.labels[index], row.rel_path


class IrisRubberSheetDataset(_IrisDataset):
    """Return a 64x256 strip and optionally append its aligned, binary valid mask."""

    def __init__(self, df: pd.DataFrame, processed_dir: str | Path, *, valid_mask: bool = True,
                 **kwargs) -> None:
        super().__init__(df, processed_dir, **kwargs)
        self.valid_mask = valid_mask

    def _make_transform(self):
        from torchvision.transforms import ColorJitter

        return ColorJitter(brightness=0.15, contrast=0.15)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, str]:
        row = self.frame.iloc[index]
        image = self._read(row.rubber_sheet_path, (256, 64))
        if self.transform is not None:
            image = self.transform(image)
        x = self._normalize(self._tensor(image))
        if self.valid_mask:
            mask = self._tensor(self._read(row.mask_path, (256, 64))).gt(0.5)
            x = torch.cat([x, mask.to(x.dtype)])
        if self.augment:
            # Axis -1 is theta. Roll the complete tensor to preserve mask alignment.
            x = x.roll(int(torch.randint(-8, 9, ()).item()), dims=-1)
        return x, self.labels[index], row.rel_path
