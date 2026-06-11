"""Encode a dataset through a backbone and save embeddings + metadata.

Encoding (especially large models on CPU) is the slow step. Run this once
per (backbone, dataset); downstream evals load the cached embeddings.

Usage (from project root):
    python scripts/save_embeddings.py --backbone siglip_so400m \
        --dataset-type plantwild --dataset PATH --device cpu --n-per-class 10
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
from src.embeddings import save_embeddings

ADAPTERS = {
    "plantwild": load_plantwild,
    "plantvillage": load_plantvillage,
    "deepweeds": load_deepweeds,
}


def parse_args():
    p = argparse.ArgumentParser(description="Encode a dataset and save embeddings.")
    p.add_argument("--backbone", required=True)
    p.add_argument("--dataset-type", required=True, choices=list(ADAPTERS))
    p.add_argument("--dataset", required=True)
    p.add_argument("--n-per-class", type=int, default=10)
    p.add_argument("--device", default=None, help="cpu | cuda | (default: auto)")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--out-dir", default=str(ROOT / "runs" / "embeddings"))
    p.add_argument("--config", default=str(ROOT / "config" / "backbones.yaml"))
    return p.parse_args()


def encode(backbone, records, batch_size):
    img, txt = [], []
    for i in range(0, len(records), batch_size):
        batch = records[i : i + batch_size]
        images = [Image.open(r["image_path"]).convert("RGB") for r in batch]
        texts = [r["text"] for r in batch]
        img.append(backbone.encode_image(images).cpu())
        txt.append(backbone.encode_text(texts).cpu())
        print(f"  Encoded {min(i + batch_size, len(records))}/{len(records)} ...")
    return torch.cat(img), torch.cat(txt)


def main():
    args = parse_args()
    cfg = yaml.safe_load(open(args.config))
    if args.backbone not in cfg:
        print(f"Backbone '{args.backbone}' not in config. Available: {list(cfg)}")
        sys.exit(1)

    print(f"Loading {args.dataset_type} from: {args.dataset}")
    records = ADAPTERS[args.dataset_type](Path(args.dataset), n_per_class=args.n_per_class)
    print(f"Loaded {len(records)} records across {len({r['label'] for r in records})} classes")

    print(f"Loading backbone: {args.backbone} (device={args.device or 'auto'}) ...")
    backbone = load_backbone(cfg[args.backbone], device=args.device)

    img_emb, txt_emb = encode(backbone, records, args.batch_size)

    out_name = f"{args.dataset_type}_{args.backbone}_{len(records)}img.pt"
    out_path = Path(args.out_dir) / out_name
    meta = {
        "backbone": args.backbone,
        "model_name": cfg[args.backbone].get("model_name", ""),
        "dataset_type": args.dataset_type,
        "dataset_path": str(args.dataset),
        "n_per_class": args.n_per_class,
        "device": args.device or "auto",
        "dim": img_emb.shape[1],
        "n": len(records),
    }
    save_embeddings(out_path, img_emb, txt_emb, records, meta)
    print(f"\nSaved embeddings -> {out_path}")
    print(f"  image_emb: {tuple(img_emb.shape)}  text_emb: {tuple(txt_emb.shape)}")
    print(f"  classes: {len({r['label'] for r in records})}  dim: {img_emb.shape[1]}")


if __name__ == "__main__":
    main()