"""PyTorch Dataset loader for Image-Based Deepfake Detection in TruthLens AI."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import torch
from PIL import Image, UnidentifiedImageError
from torch.utils.data import Dataset

from app.config import BINARY_LABEL_TO_ID


def validate_image_file(image_path: str | Path) -> bool:
    """Verify that an image file exists and decodes cleanly with Pillow."""
    p = Path(image_path)
    if not p.is_file():
        return False
    try:
        with Image.open(p) as img:
            img.verify()
        return True
    except (UnidentifiedImageError, OSError):
        return False


class ImageDeepfakeDataset(Dataset):
    """PyTorch dataset for REAL vs FAKE visual deepfake classification."""

    def __init__(
        self,
        records: list[dict[str, Any]],
        transform: Callable[[Image.Image], torch.Tensor],
        face_crop_fn: Callable[[Image.Image], Image.Image] | None = None,
    ) -> None:
        self.samples = [
            r
            for r in records
            if r.get("file_path")
            and r.get("label") in BINARY_LABEL_TO_ID
            and Path(r["file_path"]).is_file()
        ]
        self.transform = transform
        self.face_crop_fn = face_crop_fn

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.samples[idx]
        with Image.open(row["file_path"]) as img:
            rgb = img.convert("RGB")
            if self.face_crop_fn is not None:
                rgb = self.face_crop_fn(rgb)
            tensor = self.transform(rgb)
        return {
            "pixel_values": tensor,
            "labels": torch.tensor(BINARY_LABEL_TO_ID[row["label"]], dtype=torch.long),
            "sample_id": row["sample_id"],
        }
