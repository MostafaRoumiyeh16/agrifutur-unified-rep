"""Data handling for the CLIP-LoRA DeepWeeds experiment.

Reuses the project's DeepWeeds adapter READ-ONLY (import only, no edits) and
builds a balanced few-shot support set plus a disjoint, balanced test set.
Images are preprocessed with the OpenCLIP transform supplied by the caller.
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset

# --- read-only access to the existing project adapter ---------------------
# The experiment folder lives at <root>/experiments/clip_lora; the project
# root is three parents up. We add it to sys.path WITHOUT importing or
# modifying anything else.
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.datasets.deepweeds import load_deepweeds  # noqa: E402  (read-only)

_ALL = 100_000  # large n_per_class to pull every available image per class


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


def build_splits(deepweeds_dir, shots, test_per_class, seed):
    """Build disjoint balanced support/test record lists.

    Pulls all records via the adapter, then per class shuffles with `seed`
    and takes the first `shots` for support and the next `test_per_class`
    for test, guaranteeing the two are disjoint.

    Returns:
        support_records, test_records, label_to_idx, label_to_caption
    """
    records = load_deepweeds(Path(deepweeds_dir), n_per_class=_ALL, seed=42)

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


def class_prompts(label_to_idx, label_to_caption):
    """Ordered list of class captions, index-aligned with label_to_idx."""
    inv = {i: l for l, i in label_to_idx.items()}
    return [label_to_caption[inv[i]] for i in range(len(inv))]
