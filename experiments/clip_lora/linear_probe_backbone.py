"""Linear-probe few-shot baseline for ANY backbone in config/backbones.yaml.

Generalizes linear_probe.py beyond OpenCLIP by reusing the project's own
Backbone abstraction (read-only import), so it works for SigLIP, SigLIP 2,
ALIGN, OpenCLIP, etc. -- each with its correct preprocessing. The encoder is
frozen; only a linear classifier is trained on the extracted features
(multinomial logistic regression == the CLIP paper's linear probe).

Run from the project root, e.g.:
    python experiments/clip_lora/linear_probe_backbone.py --backbone siglip
    python experiments/clip_lora/linear_probe_backbone.py --backbone siglip2_base_384

Reuses src/backbone.py and src/datasets/deepweeds.py READ-ONLY; writes only
inside outputs/.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from PIL import Image

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parents[1]
for p in (str(HERE), str(PROJECT_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from src.backbone import load_backbone          # noqa: E402  (read-only)
from data import build_splits                   # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description="Linear-probe baseline for any backbone.")
    p.add_argument("--backbone", default="siglip",
                   help="A key from config/backbones.yaml (e.g. siglip, siglip2_base_384)")
    return p.parse_args()


def load_configs():
    with open(HERE / "config.yaml") as f:
        exp = yaml.safe_load(f)
    with open(PROJECT_ROOT / "config" / "backbones.yaml") as f:
        backbones = yaml.safe_load(f)
    return exp, backbones


@torch.no_grad()
def encode_records(backbone, records, batch_size=64):
    """Encode image records into frozen features via the project Backbone."""
    feats = []
    for i in range(0, len(records), batch_size):
        batch = records[i:i + batch_size]
        images = [Image.open(r["image_path"]).convert("RGB") for r in batch]
        feats.append(backbone.encode_image(images).cpu())
        print(f"    encoded {min(i + batch_size, len(records))}/{len(records)}")
    return torch.cat(feats)


def fit_linear_probe(X, y, num_classes, weight_decay, max_iter, device):
    clf = nn.Linear(X.shape[1], num_classes).to(device)
    X, y = X.to(device), y.to(device)
    opt = torch.optim.LBFGS(clf.parameters(), lr=1.0, max_iter=max_iter,
                            line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(clf(X), y) + weight_decay * clf.weight.pow(2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return clf


@torch.no_grad()
def probe_accuracy(clf, X, y, device):
    return (clf(X.to(device)).argmax(1).cpu() == y).float().mean().item()


def labels_tensor(records, label_to_idx):
    return torch.tensor([label_to_idx[r["label"]] for r in records])


def main():
    args = parse_args()
    exp, backbones = load_configs()
    if args.backbone not in backbones:
        print(f"Backbone '{args.backbone}' not in config/backbones.yaml. "
              f"Available: {list(backbones)}")
        sys.exit(1)

    device = torch.device(exp["device"] if (exp["device"] == "cpu"
                          or torch.cuda.is_available()) else "cpu")
    probe_cfg = exp.get("linear_probe", {})
    weight_decay = probe_cfg.get("weight_decay", 1e-3)
    max_iter = probe_cfg.get("max_iter", 100)

    out_dir = Path(exp["output"]["dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading backbone: {args.backbone} (device={device}) ...")
    backbone = load_backbone(backbones[args.backbone], device=str(device))

    results = []
    for shots in exp["train"]["shots"]:
        for seed in exp["train"]["seeds"]:
            print(f"  {args.backbone} | {shots}-shot seed{seed}")
            support, test, label_to_idx, _ = build_splits(
                exp["dataset"]["deepweeds_dir"], shots,
                exp["dataset"]["test_per_class"], seed
            )
            Xtr = encode_records(backbone, support)
            ytr = labels_tensor(support, label_to_idx)
            Xte = encode_records(backbone, test)
            yte = labels_tensor(test, label_to_idx)

            clf = fit_linear_probe(Xtr, ytr, len(label_to_idx),
                                   weight_decay, max_iter, device)
            acc = probe_accuracy(clf, Xte, yte, device)
            print(f"    -> acc@1 = {acc:.3f}")
            results.append({"backbone": args.backbone, "shots": shots,
                            "seed": seed, "acc@1": acc, "method": "linear_probe"})

    out_path = out_dir / f"linear_probe_{args.backbone}_results.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)

    # summary table: mean acc@1 per shot
    shot_values = sorted({r["shots"] for r in results})
    print("\n" + "=" * 50)
    print(f"LINEAR PROBE | {args.backbone} | DeepWeeds (mean acc@1)")
    print("=" * 50)
    for s in shot_values:
        accs = [r["acc@1"] for r in results if r["shots"] == s]
        print(f"  {s:>2}-shot: {sum(accs)/len(accs):.3f}")
    print("=" * 50)
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
