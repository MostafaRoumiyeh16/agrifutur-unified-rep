"""Visualize PlantWild embeddings using UMAP.

Encodes images with a frozen backbone, reduces to 2D with UMAP, and
plots a scatter colored by crop family. If the embedding space has
real agricultural structure, diseases of the same crop should cluster
together even with zero training on this dataset.

Usage (from project root):
    python scripts/visualize_embeddings.py --backbone siglip_large \
        --dataset PATH/TO/plantwild_v2 --n-per-class 10
"""

import argparse
import sys
from pathlib import Path

import random
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import numpy as np
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.backbone import load_backbone
from src.datasets.plantwild import load_plantwild


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone", default="siglip_large")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--n-per-class", type=int, default=10)
    parser.add_argument("--config", default=str(ROOT / "config" / "backbones.yaml"))
    parser.add_argument("--output", default=str(ROOT / "runs" / "umap_plantwild.png"))
    parser.add_argument("--max-classes", type=int, default=None,
                        help="Limit to a random subset of N classes (default: all)")
    return parser.parse_args()

def limit_classes(records, max_classes, seed=42):
    """Keep only a random subset of `max_classes` classes (seeded)."""
    labels = sorted({r["label"] for r in records})
    if max_classes is None or max_classes >= len(labels):
        return records
    rng = random.Random(seed)
    keep = set(rng.sample(labels, max_classes))
    return [r for r in records if r["label"] in keep]

def extract_crop(label: str) -> str:
    """Extract crop family from label. First word is always the crop.

    Examples:
        "apple black rot"     -> "apple"
        "tomato early blight" -> "tomato"
        "wheat head scab"     -> "wheat"
    """
    return label.split()[0]


def encode_all(backbone, records, batch_size=16):
    """Encode images in batches, return (N, D) numpy array."""
    import torch

    all_emb = []
    for i in range(0, len(records), batch_size):
        batch = records[i : i + batch_size]
        images = [Image.open(r["image_path"]).convert("RGB") for r in batch]
        emb = backbone.encode_image(images).cpu().numpy()
        all_emb.append(emb)
        if (i // batch_size) % 5 == 0:
            print(f"  Encoded {min(i + batch_size, len(records))}/{len(records)} ...")
    return np.vstack(all_emb)


def run_umap(embeddings: np.ndarray, n_neighbors: int = 15, min_dist: float = 0.1):
    """Reduce embeddings to 2D with UMAP."""
    from umap import UMAP
    print("Running UMAP ...")
    reducer = UMAP(n_neighbors=n_neighbors, min_dist=min_dist, random_state=42)
    return reducer.fit_transform(embeddings)


def plot(coords, records, output_path: Path):
    """Scatter plot colored by crop family."""
    crops = [extract_crop(r["label"]) for r in records]
    unique_crops = sorted(set(crops))
    color_map = {crop: i for i, crop in enumerate(unique_crops)}
    colors = [color_map[c] for c in crops]

    cmap = cm.get_cmap("tab20", len(unique_crops))

    fig, ax = plt.subplots(figsize=(16, 12))
    scatter = ax.scatter(
        coords[:, 0], coords[:, 1],
        c=colors, cmap=cmap,
        s=20, alpha=0.7, linewidths=0,
    )

    # One legend entry per crop
    handles = [
        plt.Line2D([0], [0], marker="o", color="w",
                   markerfacecolor=cmap(color_map[crop]),
                   markersize=8, label=crop)
        for crop in unique_crops
    ]
    ax.legend(handles=handles, bbox_to_anchor=(1.01, 1), loc="upper left",
              fontsize=8, ncol=2, frameon=False)

    ax.set_title("PlantWild v2 — Image Embeddings (UMAP 2D)\n"
                 "Colored by crop family, zero fine-tuning",
                 fontsize=13)
    ax.set_xlabel("UMAP dim 1")
    ax.set_ylabel("UMAP dim 2")
    ax.set_xticks([])
    ax.set_yticks([])

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"Saved to {output_path}")


def main():
    args = parse_args()
    cfg = yaml.safe_load(open(args.config))

    if args.backbone not in cfg:
        print(f"Backbone '{args.backbone}' not in config. "
              f"Available: {list(cfg.keys())}")
        sys.exit(1)

    print(f"Loading PlantWild v2 ({args.n_per_class} per class) ...")
    records = load_plantwild(Path(args.dataset), n_per_class=args.n_per_class)
    if args.max_classes:
        records = limit_classes(records, args.max_classes)
    print(f"Loaded {len(records)} records across "
          f"{len({r['label'] for r in records})} classes")

    print(f"Loading backbone: {args.backbone} ...")
    backbone = load_backbone(cfg[args.backbone])

    embeddings = encode_all(backbone, records)
    print(f"Embeddings shape: {embeddings.shape}")

    coords = run_umap(embeddings)
    plot(coords, records, Path(args.output))


if __name__ == "__main__":
    main()