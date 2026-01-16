from pathlib import Path
from typing import Tuple

import numpy as np
from sklearn.model_selection import train_test_split


def split_dataset(image_dir: str, mask_dir: str, seed: int = 42, val_ratio: float = 0.1, test_ratio: float = 0.2) -> Tuple[list[str], list[str], list[str]]:
    image_paths = sorted([str(p) for p in Path(image_dir).glob("*")])
    mask_paths = sorted([str(p) for p in Path(mask_dir).glob("*")])
    if len(image_paths) != len(mask_paths):
        raise ValueError("Number of images and masks must match.")

    indices = np.arange(len(image_paths))
    train_idx, test_idx = train_test_split(indices, test_size=test_ratio, random_state=seed, shuffle=True)
    train_idx, val_idx = train_test_split(train_idx, test_size=val_ratio / (1 - test_ratio), random_state=seed, shuffle=True)

    return train_idx.tolist(), val_idx.tolist(), test_idx.tolist()
