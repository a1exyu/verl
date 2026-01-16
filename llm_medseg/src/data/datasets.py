from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from .transforms import build_transforms


class SegmentationDataset(Dataset):
    def __init__(
        self,
        image_paths: list[str],
        mask_paths: list[str],
        img_size: int,
        train: bool = True,
        text_emb: torch.Tensor | None = None,
        num_classes: int = 1,
    ) -> None:
        if len(image_paths) != len(mask_paths):
            raise ValueError("image_paths and mask_paths must be same length")
        self.image_paths = image_paths
        self.mask_paths = mask_paths
        self.transform = build_transforms(img_size, train=train)
        self.text_emb = text_emb
        self.num_classes = num_classes

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        img_path = self.image_paths[idx]
        mask_path = self.mask_paths[idx]
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise FileNotFoundError(f"Mask not found: {mask_path}")
        mask = (mask > 0).astype(np.float32)
        transformed = self.transform(image=image, mask=mask)
        image_tensor = transformed["image"]
        mask_tensor = transformed["mask"].unsqueeze(0)
        sample = {
            "image": image_tensor,
            "mask": mask_tensor,
        }
        if self.text_emb is not None:
            sample["text_emb"] = self.text_emb
        return sample


def build_split_paths(root: str) -> tuple[list[str], list[str]]:
    image_dir = Path(root) / "images"
    mask_dir = Path(root) / "masks"
    image_paths = sorted(str(p) for p in image_dir.glob("*"))
    mask_paths = sorted(str(p) for p in mask_dir.glob("*"))
    return image_paths, mask_paths
