"""DeepWeeds dataset adapter.

Flat image folder + CSV labels (DeepWeedsX format). Each CSV row maps an
image filename to a species index (0-8): 8 weed species + 1 negative class.

Expected structure:
    dataset_dir/
        DeepWeeds_Images_256/        <- all images, flat
            20160928-140314-0.jpg
            ...
        train_set_labels.csv         <- columns: Label (filename), Species (int)
        test_set_labels.csv

Class index -> species (verified against the DeepWeeds paper and the
DeepWeedsX label maps; Negative sits at index 2, alphabetical order):
    0 chinee apple   3 parkinsonia     6 rubber vine
    1 lantana        4 parthenium      7 siam weed
    2 negative       5 prickly acacia  8 snake weed
"""

from __future__ import annotations

import csv
import random
from pathlib import Path
from typing import List

IMAGES_SUBDIR = "DeepWeeds_Images_256"

SPECIES = {
    0: "chinee apple (Ziziphus mauritiana)",
    1: "lantana (Lantana camara)",
    2: "negative",
    3: "parkinsonia (Parkinsonia aculeata)",
    4: "parthenium (Parthenium hysterophorus)",
    5: "prickly acacia (Vachellia nilotica)",
    6: "rubber vine (Cryptostegia grandiflora)",
    7: "siam weed (Chromolaena odorata)",
    8: "snake weed (Stachytarpheta)",
}


def _caption(species_idx: int) -> str:
    name = SPECIES[species_idx]
    if name == "negative":
        return "a photo of background vegetation with no weeds"
    return f"a photo of {name}, a weed plant"


def load_deepweeds(
    dataset_dir: Path,
    n_per_class: int = 10,
    seed: int = 42,
) -> List[dict]:
    """Load a stratified slice of DeepWeeds.

    Args:
        dataset_dir:  root containing DeepWeeds_Images_256/ and *labels*.csv
        n_per_class:  images to sample per class (default 10)
        seed:         random seed for reproducibility

    Returns:
        List of dicts with keys: image_path, text, label, group, dataset

    Raises:
        FileNotFoundError: if the image folder or label CSVs are missing
        ValueError: if no labelled rows are found
    """
    dataset_dir = Path(dataset_dir)
    images_dir = dataset_dir / IMAGES_SUBDIR
    if not images_dir.exists():
        raise FileNotFoundError(f"Image folder not found: {images_dir}")

    csv_paths = sorted(dataset_dir.glob("*labels*.csv"))
    if not csv_paths:
        raise FileNotFoundError(f"No label CSVs (*labels*.csv) found in {dataset_dir}")

    # Pool filenames by class index across all CSVs found
    by_class: dict[int, list[str]] = {}
    for csv_path in csv_paths:
        with open(csv_path, newline="") as f:
            for row in csv.DictReader(f):
                filename = row["Label"].strip()
                species_idx = int(row["Species"])
                by_class.setdefault(species_idx, []).append(filename)

    if not by_class:
        raise ValueError(f"No labelled rows found in {csv_paths}")

    rng = random.Random(seed)
    records = []
    for species_idx in sorted(by_class):
        caption = _caption(species_idx)
        label = SPECIES[species_idx]
        sample = rng.sample(by_class[species_idx],
                            min(n_per_class, len(by_class[species_idx])))
        for filename in sample:
            image_path = images_dir / filename
            if not image_path.exists():
                print(f"  [skip] missing image: {filename}")
                continue
            records.append({
                "image_path": image_path,
                "text": caption,
                "label": label,
                "group": "agri",
                "dataset": "deepweeds",
            })

    return records