"""Zero-shot classification evaluation for folder-per-class datasets.

This is the correct evaluation when a dataset has few classes with many
images each (e.g. PlantVillage: 38 classes, 10 images each). Instead of
image-text retrieval (which breaks when captions repeat), we:

  1. Build ONE caption per class (K unique captions)
  2. Encode all images and all K class captions
  3. For each image, pick the class with highest similarity
  4. Measure top-1 and top-5 accuracy

Works for both PlantWild and PlantVillage via --dataset-type.

Usage (from project root):
    python scripts/run_zeroshot.py --backbone siglip_large \
        --dataset-type plantvillage --dataset PATH/TO/plantvillage
"""

import argparse
import sys
from pathlib import Path

import torch
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.backbone import load_backbone
from src.datasets.plantwild import load_plantwild
from src.datasets.plantvillage import load_plantvillage
from src.metrics import zero_shot_accuracy
from src.datasets.deepweeds import load_deepweeds

ADAPTERS = {
    "plantwild": load_plantwild,
    "plantvillage": load_plantvillage,
    "deepweeds": load_deepweeds,
}


def parse_args():
    parser = argparse.ArgumentParser(description="Zero-shot classification eval.")
    parser.add_argument("--backbone", default="siglip_large")
    parser.add_argument("--dataset-type", required=True, choices=list(ADAPTERS))
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--n-per-class", type=int, default=10)
    parser.add_argument("--config", default=str(ROOT / "config" / "backbones.yaml"))
    return parser.parse_args()


def encode_images(backbone, records, batch_size=16):
    """Encode all images in batches, return (N, D) tensor on CPU."""
    embs = []
    for i in range(0, len(records), batch_size):
        batch = records[i : i + batch_size]
        images = [Image.open(r["image_path"]).convert("RGB") for r in batch]
        embs.append(backbone.encode_image(images).cpu())
        if (i // batch_size) % 5 == 0:
            print(f"  Encoded {min(i + batch_size, len(records))}/{len(records)} ...")
    return torch.cat(embs, dim=0)


def build_class_space(records):
    """Build the K unique classes and the per-image true class index.

    Returns:
        class_labels:   sorted list of unique labels (length K)
        class_captions: caption for each class (length K, same order)
        true_indices:   (N,) tensor of correct class index per image
    """
    label_to_caption = {r["label"]: r["text"] for r in records}
    class_labels = sorted(label_to_caption)
    class_captions = [label_to_caption[lab] for lab in class_labels]

    label_to_idx = {lab: i for i, lab in enumerate(class_labels)}
    true_indices = torch.tensor([label_to_idx[r["label"]] for r in records])
    return class_labels, class_captions, true_indices


def main():
    args = parse_args()
    cfg = yaml.safe_load(open(args.config))
    if args.backbone not in cfg:
        print(f"Backbone '{args.backbone}' not in config. Available: {list(cfg)}")
        sys.exit(1)

    print(f"Loading {args.dataset_type} from: {args.dataset}")
    load_fn = ADAPTERS[args.dataset_type]
    records = load_fn(Path(args.dataset), n_per_class=args.n_per_class)

    class_labels, class_captions, true_indices = build_class_space(records)
    n_classes = len(class_labels)
    print(f"Loaded {len(records)} images across {n_classes} classes")

    print(f"Loading backbone: {args.backbone} ...")
    backbone = load_backbone(cfg[args.backbone])

    print("Encoding class captions ...")
    class_emb = backbone.encode_text(class_captions).cpu()   # (K, D)

    img_emb = encode_images(backbone, records)               # (N, D)
    sim = img_emb @ class_emb.T                              # (N, K)

    metrics = zero_shot_accuracy(sim, true_indices, ks=(1, 5))

    random_baseline = 1.0 / n_classes
    width = 60
    print("\n" + "=" * width)
    print(f"ZERO-SHOT  |  {args.dataset_type}  |  {backbone.name}")
    print(f"  {metrics['n']} images  |  {n_classes} classes")
    print("=" * width)
    print(f"  acc@1            = {metrics['acc@1']:.3f}")
    print(f"  acc@5            = {metrics['acc@5']:.3f}")
    print(f"  random baseline  = {random_baseline:.3f}  (acc@1 if guessing)")
    print(f"  improvement      = {metrics['acc@1'] / random_baseline:.1f}x over random")
    print("=" * width)


if __name__ == "__main__":
    main()