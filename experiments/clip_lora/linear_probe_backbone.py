"""Linear-probe few-shot baseline for ANY backbone in config/backbones.yaml.

Generalizes linear_probe.py beyond OpenCLIP by reusing the project's own
Backbone abstraction (read-only import), so it works for SigLIP, SigLIP 2,
ALIGN, OpenCLIP, etc. -- each with its correct preprocessing. The encoder is
frozen; only a linear classifier is trained on the extracted features
(multinomial logistic regression == the CLIP paper's linear probe).

For each split it ALSO computes zero-shot accuracy on the SAME test images
(cosine similarity between frozen image features and class-caption features),
so zero-shot and linear probe are a true apples-to-apples comparison.

The active dataset is chosen by `dataset.name` in config.yaml.

Run from the project root, e.g.:
    python experiments/clip_lora/linear_probe_backbone.py --backbone siglip
    python experiments/clip_lora/linear_probe_backbone.py --backbone siglip2_base_384

Reuses src/backbone.py and src/datasets/* READ-ONLY; writes only inside outputs/.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parents[1]
for p in (str(HERE), str(PROJECT_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from src.backbone import load_backbone          # noqa: E402  (read-only)
from _shared import (  # noqa: E402
    fit_linear_probe,
    load_backbones,
    load_config,
    probe_accuracy,
    resolve_device,
)
from data import build_splits, class_prompts     # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description="Linear-probe baseline for any backbone.")
    p.add_argument("--backbone", default="siglip",
                   help="A key from config/backbones.yaml (e.g. siglip, siglip2_base_384)")
    return p.parse_args()


@torch.no_grad()
def encode_records(backbone, records, batch_size: int = 64) -> torch.Tensor:
    """Encode image records into frozen (normalized) features via the Backbone."""
    feats = []
    for i in range(0, len(records), batch_size):
        batch = records[i:i + batch_size]
        images = [Image.open(r["image_path"]).convert("RGB") for r in batch]
        feats.append(backbone.encode_image(images).cpu())
        print(f"    encoded {min(i + batch_size, len(records))}/{len(records)}")
    return torch.cat(feats)


@torch.no_grad()
def zero_shot_accuracy(img_feats: torch.Tensor, labels: torch.Tensor,
                       text_feats: torch.Tensor) -> float:
    """Cosine-similarity argmax accuracy (frozen image vs class-caption features).

    Both feature sets are already L2-normalized by the Backbone, so the dot
    product is cosine similarity -- exactly the CLIP zero-shot rule.
    """
    logits = img_feats @ text_feats.t()
    return (logits.argmax(1) == labels).float().mean().item()


def labels_tensor(records, label_to_idx: dict) -> torch.Tensor:
    return torch.tensor([label_to_idx[r["label"]] for r in records])


def main():
    args = parse_args()
    exp = load_config()
    backbones = load_backbones()
    if args.backbone not in backbones:
        print(f"Backbone '{args.backbone}' not in config/backbones.yaml. "
              f"Available: {list(backbones)}")
        sys.exit(1)

    device = resolve_device(exp)
    dataset_name = exp["dataset"]["name"]
    probe_cfg = exp.get("linear_probe", {})
    weight_decay = probe_cfg.get("weight_decay", 1e-3)
    max_iter = probe_cfg.get("max_iter", 100)

    out_dir = Path(exp["output"]["dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Dataset: {dataset_name}")
    print(f"Loading backbone: {args.backbone} (device={device}) ...")
    backbone = load_backbone(backbones[args.backbone], device=str(device))

    text_feats = None  # class-caption features, computed once and reused
    results = []
    for shots in exp["train"]["shots"]:
        if shots < 1:
            print(f"  skipping {shots}-shot (linear probe needs >=1 support image/class)")
            continue
        for seed in exp["train"]["seeds"]:
            print(f"  {args.backbone} | {dataset_name} | {shots}-shot seed{seed}")
            support, test, label_to_idx, label_to_caption = build_splits(
                exp["dataset"], shots, seed
            )

            # class-caption features (same every split -> compute once)
            if text_feats is None:
                captions = class_prompts(label_to_idx, label_to_caption)
                text_feats = backbone.encode_text(captions).cpu()

            Xtr = encode_records(backbone, support)
            ytr = labels_tensor(support, label_to_idx)
            Xte = encode_records(backbone, test)
            yte = labels_tensor(test, label_to_idx)

            # zero-shot on the SAME test images, then the linear probe
            zs = zero_shot_accuracy(Xte, yte, text_feats)
            clf = fit_linear_probe(Xtr, ytr, len(label_to_idx),
                                   weight_decay, max_iter, device)
            lp = probe_accuracy(clf, Xte, yte, device)
            print(f"    -> zero-shot={zs:.3f}  linear-probe={lp:.3f}")

            results.append({"backbone": args.backbone, "dataset": dataset_name,
                            "shots": shots, "seed": seed,
                            "zero_shot_acc@1": zs, "linear_probe_acc@1": lp})

    out_path = out_dir / f"linear_probe_{args.backbone}_{dataset_name}_results.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)

    # summary: zero-shot vs linear probe per shot (both on the same test images)
    shot_values = sorted({r["shots"] for r in results})
    print("\n" + "=" * 58)
    print(f"{args.backbone} | {dataset_name} (mean acc@1 over seeds)")
    print("=" * 58)
    print(f"  {'shots':>5} | {'zero-shot':>10} | {'linear probe':>12}")
    print("  " + "-" * 34)
    for s in shot_values:
        zs = [r["zero_shot_acc@1"] for r in results if r["shots"] == s]
        lp = [r["linear_probe_acc@1"] for r in results if r["shots"] == s]
        print(f"  {s:>5} | {sum(zs)/len(zs):>10.3f} | {sum(lp)/len(lp):>12.3f}")
    print("=" * 58)
    print("  (zero-shot uses the frozen model; it varies slightly across rows")
    print("   only because each shot count yields a slightly different test set)")
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()