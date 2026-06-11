"""Retrieval evaluation for folder/CSV datasets (reusable across datasets).

Builds an N x N image-text similarity matrix and reports Recall@k and mean
rank. Mirrors run_zeroshot.py's structure but uses the retrieval metric.

NOTE: retrieval is only meaningful when captions are mostly unique per image
(e.g. PlantWild at 3/class, 115 classes). On few-class datasets (PlantVillage
38, DeepWeeds 9) many images share one caption, so R@1 ~ R@5 ~ R@10 and the
numbers are distorted -- prefer run_zeroshot.py there.

Usage (from project root):
    python scripts/run_retrieval.py --backbone siglip_large \
        --dataset-type deepweeds --dataset PATH/TO/deepweeds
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
from src.datasets.deepweeds import load_deepweeds
from src.metrics import ranking_metrics

ADAPTERS = {
    "plantwild": load_plantwild,
    "plantvillage": load_plantvillage,
    "deepweeds": load_deepweeds,
}


def parse_args():
    parser = argparse.ArgumentParser(description="Retrieval evaluation.")
    parser.add_argument("--backbone", default="siglip_large")
    parser.add_argument("--dataset-type", required=True, choices=list(ADAPTERS))
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--n-per-class", type=int, default=3)
    parser.add_argument("--config", default=str(ROOT / "config" / "backbones.yaml"))
    return parser.parse_args()


def encode_records(backbone, records, batch_size=16):
    """Encode all images and texts in small batches to avoid OOM."""
    all_img_emb, all_txt_emb = [], []
    for i in range(0, len(records), batch_size):
        batch = records[i : i + batch_size]
        images = [Image.open(r["image_path"]).convert("RGB") for r in batch]
        texts  = [r["text"] for r in batch]
        all_img_emb.append(backbone.encode_image(images).cpu())
        all_txt_emb.append(backbone.encode_text(texts).cpu())
        if (i // batch_size) % 5 == 0:
            print(f"  Encoded {min(i + batch_size, len(records))}/{len(records)} ...")
    return torch.cat(all_img_emb, dim=0), torch.cat(all_txt_emb, dim=0)


def main():
    args = parse_args()
    cfg = yaml.safe_load(open(args.config))
    if args.backbone not in cfg:
        print(f"Backbone '{args.backbone}' not in config. Available: {list(cfg)}")
        sys.exit(1)

    print(f"Loading {args.dataset_type} from: {args.dataset}")
    records = ADAPTERS[args.dataset_type](Path(args.dataset), n_per_class=args.n_per_class)
    n_classes = len({r["label"] for r in records})
    n_unique_caps = len({r["text"] for r in records})
    print(f"Loaded {len(records)} pairs across {n_classes} classes "
          f"({n_unique_caps} unique captions)")
    if n_unique_caps < len(records):
        print("  ! captions are not unique per image -- retrieval R@k will be "
              "distorted; zero-shot is the better metric for this dataset.")

    print(f"Loading backbone: {args.backbone} ...")
    backbone = load_backbone(cfg[args.backbone])
    img_emb, txt_emb = encode_records(backbone, records)
    sim = (img_emb @ txt_emb.T).cpu()
    metrics = ranking_metrics(sim)

    width = 60
    print("\n" + "=" * width)
    print(f"RETRIEVAL  |  {args.dataset_type}  |  {backbone.name}")
    print(f"  {len(records)} pairs  |  {n_classes} classes")
    print("=" * width)
    print(f"  R@1        = {metrics['r@1']:.3f}")
    print(f"  R@5        = {metrics.get('r@5', 0):.3f}")
    print(f"  R@10       = {metrics.get('r@10', 0):.3f}")
    print(f"  mean_rank  = {metrics['mean_rank']:.2f}")
    print(f"  n          = {metrics['n']}")
    print("=" * width)


if __name__ == "__main__":
    main()