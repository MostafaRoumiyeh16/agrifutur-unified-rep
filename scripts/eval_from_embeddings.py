"""Score zero-shot accuracy from a saved embeddings file (no model load).

Pairs with save_embeddings.py: encode the slow model once, then evaluate
instantly from the cached .pt as many times as you like.

Usage (from project root):
    python scripts/eval_from_embeddings.py \
        --embeddings runs/embeddings/plantvillage_siglip2_large_384_1900img.pt
"""

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.embeddings import load_embeddings
from src.metrics import zero_shot_accuracy


def parse_args():
    p = argparse.ArgumentParser(description="Zero-shot eval from saved embeddings.")
    p.add_argument("--embeddings", required=True, help="Path to a saved .pt file")
    return p.parse_args()


def main():
    args = parse_args()
    data = load_embeddings(args.embeddings)
    records = data["records"]
    img_emb = data["image_emb"]
    txt_emb = data["text_emb"]
    meta = data["meta"]

    # one caption embedding per class (first row matching each label)
    labels = sorted({r["label"] for r in records})
    label_to_idx = {lab: i for i, lab in enumerate(labels)}
    true_indices = torch.tensor([label_to_idx[r["label"]] for r in records])

    label_to_row = {}
    for i, r in enumerate(records):
        label_to_row.setdefault(r["label"], i)
    class_emb = txt_emb[[label_to_row[lab] for lab in labels]]

    sim = img_emb @ class_emb.T
    metrics = zero_shot_accuracy(sim, true_indices, ks=(1, 5))

    n_classes = len(labels)
    random_baseline = 1.0 / n_classes
    width = 60
    print("=" * width)
    print(f"ZERO-SHOT (cached)  |  {meta.get('dataset_type','?')}  |  {meta.get('backbone','?')}")
    print(f"  {metrics['n']} images  |  {n_classes} classes  |  n_per_class={meta.get('n_per_class','?')}")
    print("=" * width)
    print(f"  acc@1            = {metrics['acc@1']:.3f}")
    print(f"  acc@5            = {metrics['acc@5']:.3f}")
    print(f"  random baseline  = {random_baseline:.3f}  (acc@1 if guessing)")
    print(f"  improvement      = {metrics['acc@1'] / random_baseline:.1f}x over random")
    print("=" * width)


if __name__ == "__main__":
    main()