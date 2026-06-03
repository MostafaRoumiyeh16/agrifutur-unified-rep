"""Step 2 validation: run PlantWild v2 through a frozen backbone.

This script loads a stratified slice of PlantWild v2, encodes every
image and its caption through a frozen backbone, and reports retrieval
metrics. The goal is NOT to get perfect scores — it is to measure how
well the frozen hub handles fine-grained agricultural disease recognition
before we commit to it.

Usage (from project root):
    python scripts/run_plantwild.py --backbone openclip --dataset PATH/TO/plantwild_v2
    python scripts/run_plantwild.py --backbone siglip  --dataset PATH/TO/plantwild_v2
    python scripts/run_plantwild.py --backbone all     --dataset PATH/TO/plantwild_v2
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
from src.metrics import ranking_metrics


def parse_args():
    parser = argparse.ArgumentParser(description="Run Step 2 validation on PlantWild v2.")
    parser.add_argument(
        "--backbone",
        default="all",
        help="Which backbone to test: openclip | siglip | all (default: all)",
    )
    parser.add_argument(
        "--dataset",
        required=True,
        help="Path to the extracted plantwild_v2 root folder",
    )
    parser.add_argument(
        "--n-per-class",
        type=int,
        default=3,
        help="Images to sample per disease class (default: 3)",
    )
    parser.add_argument(
        "--config",
        default=str(ROOT / "config" / "backbones.yaml"),
        help="Path to backbones config file",
    )
    return parser.parse_args()


# def encode_records(backbone, records, batch_size=16):
#     """Encode all images and texts in small batches to avoid OOM."""
#     all_img_emb = []
#     all_txt_emb = []

#     for i in range(0, len(records), batch_size):
#         batch = records[i : i + batch_size]
#         images = [Image.open(r["image_path"]).convert("RGB") for r in batch]
#         texts  = [r["text"] for r in batch]

#         all_img_emb.append(backbone.encode_image(images).cpu())
#         all_txt_emb.append(backbone.encode_text(texts).cpu())

#         if (i // batch_size) % 5 == 0:
#             print(f"  Encoded {min(i + batch_size, len(records))}/{len(records)} ...")

#     img_emb = torch.cat(all_img_emb, dim=0)
#     txt_emb = torch.cat(all_txt_emb, dim=0)
#     return img_emb, txt_emb

def encode_records(backbone, records):
    """Encode all images and texts at once on the model's device (no batching)."""
    images = [Image.open(r["image_path"]).convert("RGB") for r in records]
    texts  = [r["text"] for r in records]

    print(f"  Encoding {len(records)} images on {backbone.device} ...")
    img_emb = backbone.encode_image(images).cpu()
    print(f"  Encoding {len(records)} captions on {backbone.device} ...")
    txt_emb = backbone.encode_text(texts).cpu()
    print("  Done.")
    return img_emb, txt_emb

def print_report(backbone_name, records, metrics):
    width = 60
    print("\n" + "=" * width)
    print(f"PLANTWILD v2  |  {backbone_name}")
    print(f"  {len(records)} pairs  |  {len({r['label'] for r in records})} classes")
    print("=" * width)
    print(f"  R@1        = {metrics['r@1']:.3f}")
    print(f"  R@5        = {metrics.get('r@5', 0):.3f}")
    print(f"  R@10       = {metrics.get('r@10', 0):.3f}")
    print(f"  mean_rank  = {metrics['mean_rank']:.2f}")
    print(f"  n          = {metrics['n']}")
    print("=" * width)

    r1 = metrics["r@1"]
    if r1 >= 0.8:
        note = "Strong hub candidate for fine-grained disease recognition."
    elif r1 >= 0.5:
        note = "Understands coarse disease concepts; struggles with fine-grained."
    elif r1 >= 0.2:
        note = "Weak on fine-grained agriculture — domain gap is significant."
    else:
        note = "Near-random — this backbone needs domain adaptation for disease tasks."
    print(f"  -> {note}")
    print("=" * width)


def main():
    args = parse_args()

    cfg = yaml.safe_load(open(args.config))
    backbones_to_run = list(cfg.keys()) if args.backbone == "all" else [args.backbone]

    for name in backbones_to_run:
        if name not in cfg:
            print(f"Error: backbone '{name}' not found in config. "
                  f"Available: {list(cfg.keys())}")
            sys.exit(1)

    print(f"Loading PlantWild v2 from: {args.dataset}")
    records = load_plantwild(Path(args.dataset), n_per_class=args.n_per_class)
    print(f"Loaded {len(records)} records across "
          f"{len({r['label'] for r in records})} disease classes")

    all_metrics = {}
    for name in backbones_to_run:
        print(f"\nLoading backbone: {name} ...")
        backbone = load_backbone(cfg[name], device="cpu")

        img_emb, txt_emb = encode_records(backbone, records)
        sim = (img_emb @ txt_emb.T).cpu()
        metrics = ranking_metrics(sim)

        print_report(name, records, metrics)
        all_metrics[name] = metrics

    if len(all_metrics) > 1:
        print("\n" + "#" * 60)
        print("COMPARISON")
        print("#" * 60)
        for name, m in all_metrics.items():
            print(f"  {name:<14}  R@1={m['r@1']:.3f}  "
                  f"R@10={m.get('r@10', 0):.3f}  "
                  f"mean_rank={m['mean_rank']:.2f}")
        winner = max(all_metrics, key=lambda k: all_metrics[k]["r@1"])
        print(f"\n  -> {winner} scores higher on PlantWild v2.")
        print("#" * 60)


if __name__ == "__main__":
    main()