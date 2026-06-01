"""Smoke test driver: loads pairs, encodes them, scores the results.

Three public functions:
    load_pairs   — manifest CSV → list of Pair dataclass instances
    run          — backbone + pairs → similarity matrix + metrics per group
    print_report — pretty-print the results with PASS/WEAK/FAIL verdicts
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import List

import torch
from PIL import Image


@dataclass
class Pair:
    image_path: Path
    text: str
    group: str


def load_pairs(manifest_csv: Path, images_dir: Path) -> List[Pair]:
    """Read the manifest and return only pairs whose image file exists."""
    pairs = []
    with open(manifest_csv, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            img_path = images_dir / row["image"]
            if not img_path.exists():
                print(f"  [skip] missing image: {row['image']}")
                continue
            pairs.append(Pair(img_path, row["text"], row["group"]))

    if not pairs:
        raise FileNotFoundError(
            f"No valid image-text pairs found. "
            f"Check that images are in {images_dir} and match manifest filenames."
        )
    return pairs


def run(backbone, pairs: List[Pair]) -> dict:
    """Encode all pairs and compute retrieval metrics per group and overall.

    Args:
        backbone: any Backbone subclass (OpenCLIP or SigLIP)
        pairs:    list of Pair instances from load_pairs

    Returns:
        dict with keys: backbone_name, overall, one key per group,
        sim_matrix, and labels (for debugging).
    """
    from src.metrics import ranking_metrics

    images = [Image.open(p.image_path).convert("RGB") for p in pairs]
    texts = [p.text for p in pairs]

    img_emb = backbone.encode_image(images)   # (N, D) normalized
    txt_emb = backbone.encode_text(texts)     # (N, D) normalized
    sim = (img_emb @ txt_emb.T).cpu()         # (N, N) cosine similarity

    results: dict = {
        "backbone_name": backbone.name,
        "overall": ranking_metrics(sim),
        "sim_matrix": sim,
        "labels": texts,
    }

    # Score each group independently using only its own rows and columns.
    groups = sorted({p.group for p in pairs})
    for group in groups:
        indices = [i for i, p in enumerate(pairs) if p.group == group]
        if len(indices) < 2:
            print(f"  [skip] group '{group}' has fewer than 2 pairs — skipping metrics")
            continue
        sub_sim = sim[indices][:, indices]
        results[group] = ranking_metrics(sub_sim)

    return results


def _verdict(r_at_1: float) -> str:
    if r_at_1 >= 0.8:
        return "PASS"
    if r_at_1 >= 0.5:
        return "WEAK"
    return "FAIL"


def print_report(results: dict) -> None:
    width = 60
    print("\n" + "=" * width)
    print(f"SMOKE TEST  |  {results['backbone_name']}")
    print("=" * width)

    for key in ["control", "agri", "overall"]:
        if key not in results:
            continue
        r = results[key]
        verdict = _verdict(r["r@1"])
        print(
            f"  {key:<10}  R@1={r['r@1']:.2f}  "
            f"mean_rank={r['mean_rank']:.2f}  "
            f"(n={r['n']})  →  {verdict}"
        )

    print("=" * width)