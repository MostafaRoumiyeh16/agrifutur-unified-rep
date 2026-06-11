"""Data handling for the CLIP-LoRA experiment.

Reuses the project's dataset adapters READ-ONLY (import only, no edits) and
builds a balanced few-shot support set plus a disjoint, balanced test set.
The active dataset is chosen by config (`dataset.name`), so DeepWeeds,
PlantWild, or PlantVillage can be swapped without touching code.
Images are preprocessed with the transform supplied by the caller.
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset

# --- read-only access to the existing project adapters --------------------
# The experiment folder lives at <root>/experiments/clip_lora; the project
# root is two parents up. We add it to sys.path WITHOUT modifying anything.
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

_ALL = 100_000  # large n_per_class to pull every available image per class


def _load_records(name: str, dataset_dir: str):
    """Load all records for the named dataset via its project adapter.

    Lazy-imports only the chosen adapter, so the others are never touched
    (keeps the experiment robust and fully isolated). Each adapter follows
    the project convention: loader(Path(dir), n_per_class=..., seed=...).
    """
    if name == "deepweeds":
        from src.datasets.deepweeds import load_deepweeds as loader
    elif name == "plantwild":
        from src.datasets.plantwild import load_plantwild as loader
    elif name == "plantvillage":
        from src.datasets.plantvillage import load_plantvillage as loader
    else:
        raise ValueError(f"unknown dataset '{name}' "
                         f"(expected: deepweeds | plantwild | plantvillage)")
    return loader(Path(dataset_dir), n_per_class=_ALL, seed=42)


class FewShotImageDataset(Dataset):
    """Wraps a list of records into (preprocessed_image, label_index) pairs."""

    def __init__(self, records, label_to_idx, preprocess):
        self.records = records
        self.label_to_idx = label_to_idx
        self.preprocess = preprocess

    def __len__(self):
        return len(self.records)

    def __getitem__(self, i):
        r = self.records[i]
        img = Image.open(r["image_path"]).convert("RGB")
        return self.preprocess(img), self.label_to_idx[r["label"]]


def build_splits(dataset_cfg: dict, shots: int, seed: int):
    """Build disjoint balanced support/test record lists for the active dataset.

    `dataset_cfg` is the 'dataset' section of config.yaml. It selects the
    adapter via `dataset_cfg['name']` and the path via
    `dataset_cfg['<name>_dir']`, and reads `dataset_cfg['test_per_class']`.

    Pulls all records via the adapter, then per class shuffles with `seed`
    and takes the first `shots` for support and the next `test_per_class`
    for test, guaranteeing the two are disjoint.

    Returns:
        support_records, test_records, label_to_idx, label_to_caption
    """
    name = dataset_cfg["name"]
    dataset_dir = dataset_cfg[f"{name}_dir"]
    test_per_class = dataset_cfg["test_per_class"]

    records = _load_records(name, dataset_dir)

    by_label = {}
    for r in records:
        by_label.setdefault(r["label"], []).append(r)

    labels = sorted(by_label)
    label_to_idx = {l: i for i, l in enumerate(labels)}
    label_to_caption = {r["label"]: r["text"] for r in records}

    rng = random.Random(seed)
    support, test = [], []
    for label in labels:
        items = list(by_label[label])
        rng.shuffle(items)
        support.extend(items[:shots])
        test.extend(items[shots:shots + test_per_class])
    return support, test, label_to_idx, label_to_caption


def class_prompts(label_to_idx: dict, label_to_caption: dict) -> list:
    """Ordered list of class captions, index-aligned with label_to_idx."""
    inv = {i: l for l, i in label_to_idx.items()}
    return [label_to_caption[inv[i]] for i in range(len(inv))]