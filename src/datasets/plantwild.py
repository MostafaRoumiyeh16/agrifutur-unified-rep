"""PlantWild v2 dataset adapter.

Converts the folder-per-class structure into normalized records that the
existing smoke_test pipeline can consume directly.

Folder structure expected:
    dataset_dir/
        apple black rot/
            apple_black_rot_1.jpg
            ...
        banana anthracnose/
            ...

Each folder name is the disease label. The caption is generated from the
label using a simple template: "a photo of {label}".
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import List

CAPTION_TEMPLATE = "a photo of {label}"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}


def _is_image(path: Path) -> bool:
    return path.suffix.lower() in IMAGE_SUFFIXES


def load_plantwild(
    dataset_dir: Path,
    n_per_class: int = 3,
    seed: int = 42,
) -> List[dict]:
    """Load a stratified slice of PlantWild v2.

    Samples n_per_class images from each disease folder so the slice is
    balanced across all 115 classes. Stratified sampling prevents the
    evaluation from being dominated by large classes.

    Args:
        dataset_dir:  path to the extracted plantwild_v2 root folder
        n_per_class:  images to sample per disease class (default 3)
        seed:         random seed for reproducibility

    Returns:
        List of dicts with keys:
            image_path  (Path)   path to the image file
            text        (str)    caption for the image
            label       (str)    raw folder name e.g. "apple black rot"
            group       (str)    always "agri" for this dataset
            dataset     (str)    always "plantwild_v2"

    Raises:
        FileNotFoundError: if dataset_dir does not exist
        ValueError: if no disease folders are found inside dataset_dir
    """
    dataset_dir = Path(dataset_dir)
    if not dataset_dir.exists():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")

    class_dirs = sorted(p for p in dataset_dir.iterdir() if p.is_dir())
    if not class_dirs:
        raise ValueError(f"No class folders found in {dataset_dir}")

    rng = random.Random(seed)
    records = []

    for class_dir in class_dirs:
        label = class_dir.name                        # e.g. "apple black rot"
        images = [p for p in class_dir.iterdir() if _is_image(p)]

        if not images:
            print(f"  [skip] no images in: {label}")
            continue

        sample = rng.sample(images, min(n_per_class, len(images)))

        for image_path in sample:
            records.append({
                "image_path": image_path,
                "text": CAPTION_TEMPLATE.format(label=label),
                "label": label,
                "group": "agri",
                "dataset": "plantwild_v2",
            })

    return records