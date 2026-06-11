"""Measure embedding clustering quality with k-NN class agreement.

Reads a saved embeddings cache (.pt) and reports, for each image, whether
its nearest neighbors share its class. This is the quantitative companion
to the UMAP plot: a single number for "do same-class images sit together".

Usage (from project root):
    python scripts/knn_clustering.py \
        --embeddings runs/embeddings/plantwild_siglip2_large_384_2793img.pt
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.embeddings import load_embeddings
from src.metrics import knn_metrics


def parse_args():
    p = argparse.ArgumentParser(description="k-NN clustering metric from saved embeddings.")
    p.add_argument("--embeddings", required=True, help="Path to a saved .pt file")
    return p.parse_args()


def main():
    args = parse_args()
    data = load_embeddings(args.embeddings)
    emb = data["image_emb"]
    labels = [r["label"] for r in data["records"]]
    meta = data["meta"]

    m = knn_metrics(emb, labels, ks=(1, 5, 10))
    baseline = 1.0 / m["n_classes"]

    width = 60
    print("=" * width)
    print(f"k-NN CLUSTERING  |  {meta.get('dataset_type','?')}  |  {meta.get('backbone','?')}")
    print(f"  {m['n']} images  |  {m['n_classes']} classes")
    print("=" * width)
    print(f"  knn_acc@1   = {m['knn_acc@1']:.3f}   (nearest neighbor same class?)")
    print(f"  knn_acc@5   = {m['knn_acc@5']:.3f}   (majority of 5 neighbors)")
    print(f"  knn_acc@10  = {m['knn_acc@10']:.3f}")
    print(f"  purity@5    = {m['purity@5']:.3f}   (avg fraction of 5 neighbors same class)")
    print(f"  random      = {baseline:.3f}   (chance level)")
    print(f"  improvement = {m['knn_acc@1'] / baseline:.1f}x over random")
    print("=" * width)


if __name__ == "__main__":
    main()