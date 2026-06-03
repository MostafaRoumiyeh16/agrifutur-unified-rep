"""Step 2 validation: run PlantVillage through a frozen backbone.

Same pipeline as run_plantwild.py but adapted for PlantVillage's
38-class lab-image dataset. Comparing results with PlantWild tells us
whether the hub is robust across image distributions (wild vs lab).

Usage (from project root):
    python scripts/run_plantvillage.py --backbone siglip_large \
        --dataset PATH/TO/plantvillage
    python scripts/run_plantvillage.py --backbone all \
        --dataset PATH/TO/plantvillage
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
from src.datasets.plantvillage import load_plantvillage
from src.metrics import ranking_metrics


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run Step 2 validation on PlantVillage."
    )
    parser.add_argument(
        "--backbone",
        default="siglip_large",
        help="Which backbone to test: openclip | siglip | siglip_large | all",
    )
    parser.add_argument(
        "--dataset",
        required=True,
        help="Path to the PlantVillage root folder (contains class subfolders)",
    )
    parser.add_argument(
        "--n-per-class",
        type=int,
        default=7,
        help="Images to sample per class (default: 10)",
    )
    parser.add_argument(
        "--config",
        default=str(ROOT / "config" / "backbones.yaml"),
    )
    return parser.parse_args()


def encode_records(backbone, records, batch_size=16):
    """Encode images and texts in batches to avoid GPU OOM."""
    all_img_emb = []
    all_txt_emb = []

    for i in range(0, len(records), batch_size):
        batch = records[i : i + batch_size]
        images = [Image.open(r["image_path"]).convert("RGB") for r in batch]
        texts  = [r["text"] for r in batch]
        all_img_emb.append(backbone.encode_image(images).cpu())
        all_txt_emb.append(backbone.encode_text(texts).cpu())
        if (i // batch_size) % 5 == 0:
            print(f"  Encoded {min(i + batch_size, len(records))}/{len(records)} ...")

    return torch.cat(all_img_emb, dim=0), torch.cat(all_txt_emb, dim=0)


def print_report(backbone_name, records, metrics):
    width = 60
    n_classes = len({r["label"] for r in records})
    print("\n" + "=" * width)
    print(f"PLANTVILLAGE  |  {backbone_name}")
    print(f"  {len(records)} pairs  |  {n_classes} classes")
    print("=" * width)
    print(f"  R@1        = {metrics['r@1']:.3f}")
    print(f"  R@5        = {metrics.get('r@5', 0):.3f}")
    print(f"  R@10       = {metrics.get('r@10', 0):.3f}")
    print(f"  mean_rank  = {metrics['mean_rank']:.2f}")
    print(f"  n          = {metrics['n']}")
    print("=" * width)

    r1 = metrics["r@1"]
    if r1 >= 0.8:
        note = "Strong. Hub generalizes well to lab-controlled images."
    elif r1 >= 0.5:
        note = "Moderate. Some distribution gap between wild and lab images."
    elif r1 >= 0.2:
        note = "Weak. Hub struggles on lab-controlled image distribution."
    else:
        note = "Near-random. Significant domain gap."
    print(f"  -> {note}")
    print("=" * width)


def main():
    args = parse_args()
    cfg = yaml.safe_load(open(args.config))
    backbones_to_run = list(cfg.keys()) if args.backbone == "all" else [args.backbone]

    for name in backbones_to_run:
        if name not in cfg:
            print(f"Error: '{name}' not in config. Available: {list(cfg.keys())}")
            sys.exit(1)

    print(f"Loading PlantVillage from: {args.dataset}")
    records = load_plantvillage(Path(args.dataset), n_per_class=args.n_per_class)
    print(f"Loaded {len(records)} records across "
          f"{len({r['label'] for r in records})} classes")

    all_metrics = {}
    for name in backbones_to_run:
        print(f"\nLoading backbone: {name} ...")
        backbone = load_backbone(cfg[name])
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
        print(f"\n  -> {winner} scores highest on PlantVillage.")
        print("#" * 60)


if __name__ == "__main__":
    main()