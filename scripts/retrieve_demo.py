"""Per-image caption retrieval demo on 'unlabeled' images.

Treats N images as unlabeled: the model sees only the pixels and retrieves
the best-matching caption from the FULL vocabulary of class captions (like
it would on a real Data Lake). The true label is revealed only afterward,
to mark each prediction correct or not -- the model never uses it.

Usage (from project root):
    python scripts/retrieve_demo.py --backbone siglip2_large_384 \
        --dataset PATH/TO/plantwild --n-images 10 --device cpu
"""

import argparse
import random
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.backbone import load_backbone
from src.datasets.plantwild import load_plantwild


def parse_args():
    p = argparse.ArgumentParser(description="Per-image caption retrieval demo.")
    p.add_argument("--backbone", default="siglip2_large_384")
    p.add_argument("--dataset", required=True)
    p.add_argument("--n-images", type=int, default=10)
    p.add_argument("--device", default=None, help="cpu | cuda | (default: auto)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--config", default=str(ROOT / "config" / "backbones.yaml"))
    p.add_argument("--viz", default=str(ROOT / "runs" / "retrieve_demo.png"))
    return p.parse_args()


def main():
    args = parse_args()
    cfg = yaml.safe_load(open(args.config))
    if args.backbone not in cfg:
        print(f"Backbone '{args.backbone}' not in config. Available: {list(cfg)}")
        sys.exit(1)

    # one image per class, then pick N at random -> N distinct diseases
    records = load_plantwild(Path(args.dataset), n_per_class=1)
    rng = random.Random(args.seed)
    sample = rng.sample(records, min(args.n_images, len(records)))

    # full candidate vocabulary = every class's caption (the model chooses from all)
    all_records = load_plantwild(Path(args.dataset), n_per_class=1)
    label_to_caption = {r["label"]: r["text"] for r in all_records}
    vocab_labels = sorted(label_to_caption)
    vocab_captions = [label_to_caption[l] for l in vocab_labels]

    print(f"Loading backbone: {args.backbone} (device={args.device or 'auto'}) ...")
    backbone = load_backbone(cfg[args.backbone], device=args.device)

    print(f"Encoding {len(vocab_captions)} candidate captions ...")
    cap_emb = backbone.encode_text(vocab_captions).cpu()          # (V, D)

    images = [Image.open(r["image_path"]).convert("RGB") for r in sample]
    img_emb = backbone.encode_image(images).cpu()                 # (N, D)

    sims = img_emb @ cap_emb.T                                    # (N, V)
    top3 = sims.topk(3, dim=1)

    width = 70
    print("\n" + "=" * width)
    print("PER-IMAGE CAPTION RETRIEVAL  (model sees no labels)")
    print("=" * width)
    n_correct = 0
    titles = []
    for i, r in enumerate(sample):
        true_cap = r["text"]
        idxs = top3.indices[i].tolist()
        scores = top3.values[i].tolist()
        pred_cap = vocab_captions[idxs[0]]
        ok = (pred_cap == true_cap)
        n_correct += ok
        print(f"\nImage {i+1}: TRUE = {true_cap}")
        for rank, (j, s) in enumerate(zip(idxs, scores), 1):
            mark = "  <-- correct" if vocab_captions[j] == true_cap else ""
            print(f"   {rank}. {vocab_captions[j]:<40} {s:.3f}{mark}")
        print(f"   => top-1 {'CORRECT' if ok else 'wrong'}")
        titles.append((f"pred: {pred_cap.replace('a photo of ','')}\n"
                       f"true: {true_cap.replace('a photo of ','')}", ok))

    print("\n" + "=" * width)
    print(f"  top-1 correct: {n_correct}/{len(sample)}")
    print("=" * width)

    # visual: images with predicted vs true caption, green if correct
    cols = 5
    rows = (len(sample) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4.5 * rows))
    axes = axes.flatten() if hasattr(axes, "flatten") else [axes]
    for ax in axes:
        ax.axis("off")
    for ax, img, (title, ok) in zip(axes, images, titles):
        ax.imshow(img)
        ax.set_title(title, fontsize=9, color=("green" if ok else "red"), loc="left")
    fig.suptitle("Caption retrieval on unlabeled images (true revealed only to score)",
                 fontsize=13)
    fig.tight_layout()
    Path(args.viz).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.viz, dpi=130, bbox_inches="tight")
    print(f"Saved visual -> {args.viz}")


if __name__ == "__main__":
    main()