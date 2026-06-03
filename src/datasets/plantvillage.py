"""PlantVillage dataset adapter.

Folder-per-class structure, same pattern as PlantWild. Each folder is
named Crop___Condition (triple underscore separator). Labels include
both diseases and healthy classes.

Expected structure:
    dataset_dir/
        Apple___Black_rot/
        Apple___healthy/
        Tomato___Late_blight/
        ...
"""

from __future__ import annotations

import random
import re
from pathlib import Path
from typing import List

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def _is_image(path: Path) -> bool:
    return path.suffix.lower() in IMAGE_SUFFIXES


def _label_to_caption(folder_name: str) -> str:
    """Convert folder name to a natural language caption.

    Examples:
        Apple___Black_rot              -> "a photo of apple black rot"
        Tomato___healthy               -> "a photo of healthy tomato"
        Corn_(maize)___Common_rust_    -> "a photo of corn maize common rust"
    """
    parts = folder_name.split("___")
    if len(parts) != 2:
        # Fallback for unexpected format
        return "a photo of " + folder_name.lower().replace("_", " ").strip()

    crop, condition = parts

    # Clean: remove parentheses content, underscores, extra spaces
    crop = re.sub(r"\(.*?\)", "", crop)
    crop = crop.replace("_", " ").lower().strip()
    condition = condition.replace("_", " ").lower().strip()

    if condition == "healthy":
        return f"a photo of healthy {crop}"
    return f"a photo of {crop} {condition}"


def load_plantvillage(
    dataset_dir: Path,
    n_per_class: int = 10,
    seed: int = 42,
) -> List[dict]:
    """Load a stratified slice of PlantVillage.

    Args:
        dataset_dir:  path to the root folder containing class subfolders
        n_per_class:  images to sample per class (default 10)
        seed:         random seed for reproducibility

    Returns:
        List of dicts with keys:
            image_path  (Path)
            text        (str)   generated caption
            label       (str)   cleaned label e.g. "apple black rot"
            group       (str)   "agri"
            dataset     (str)   "plantvillage"

    Raises:
        FileNotFoundError: if dataset_dir does not exist
        ValueError: if no class folders are found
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
        caption = _label_to_caption(class_dir.name)
        label = caption.replace("a photo of ", "").strip()
        images = [p for p in class_dir.iterdir() if _is_image(p)]

        if not images:
            print(f"  [skip] no images in: {class_dir.name}")
            continue

        sample = rng.sample(images, min(n_per_class, len(images)))
        for image_path in sample:
            records.append({
                "image_path": image_path,
                "text": caption,
                "label": label,
                "group": "agri",
                "dataset": "plantvillage",
            })

    return records