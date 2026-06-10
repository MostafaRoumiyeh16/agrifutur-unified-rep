"""Linear-probe few-shot baseline (the original CLIP paper's method).

Radford et al. (2021) measure few-shot by freezing the image encoder,
extracting features, and fitting an L2-regularized logistic regression on
K labeled examples per class. This script reproduces that as the control
for the CLIP-LoRA experiment: it isolates what LoRA adds over simply
training a linear classifier on top of frozen features.

Implemented in pure torch (a softmax linear classifier trained with
cross-entropy + L2 == multinomial logistic regression), so NO new
dependency is introduced. Reuses data.py (and thus the project's DeepWeeds
adapter, read-only). Writes only inside outputs/.

Run from the project root:
    python experiments/clip_lora/linear_probe.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import open_clip  # noqa: E402

from data import FewShotImageDataset, build_splits, class_prompts  # noqa: E402


def load_config():
    with open(HERE / "config.yaml") as f:
        return yaml.safe_load(f)


@torch.no_grad()
def encode_features(model, loader, device):
    """Return (features, labels) tensors from the frozen image encoder."""
    feats, labels = [], []
    for images, y in loader:
        f = model.encode_image(images.to(device))
        feats.append(f.cpu())
        labels.append(y)
    return torch.cat(feats), torch.cat(labels)


def fit_linear_probe(X, y, num_classes, weight_decay, max_iter, device):
    """Fit multinomial logistic regression (frozen features -> class)."""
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
    pred = clf(X.to(device)).argmax(1).cpu()
    return (pred == y).float().mean().item()


def main():
    cfg = load_config()
    device = torch.device(cfg["device"] if (cfg["device"] == "cpu"
                          or torch.cuda.is_available()) else "cpu")
    probe_cfg = cfg.get("linear_probe", {})
    weight_decay = probe_cfg.get("weight_decay", 1e-3)
    max_iter = probe_cfg.get("max_iter", 100)

    out_dir = Path(cfg["output"]["dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading frozen {cfg['model']['name']} / {cfg['model']['pretrained']} ...")
    model, _, preprocess = open_clip.create_model_and_transforms(
        cfg["model"]["name"], pretrained=cfg["model"]["pretrained"]
    )
    model = model.to(device).eval()

    results = []
    for shots in cfg["train"]["shots"]:
        for seed in cfg["train"]["seeds"]:
            # SAME split as the LoRA run -> apples-to-apples comparison
            support, test, label_to_idx, _ = build_splits(
                cfg["dataset"]["deepweeds_dir"], shots,
                cfg["dataset"]["test_per_class"], seed
            )
            n_classes = len(label_to_idx)

            sup_loader = DataLoader(
                FewShotImageDataset(support, label_to_idx, preprocess),
                batch_size=64, shuffle=False)
            test_loader = DataLoader(
                FewShotImageDataset(test, label_to_idx, preprocess),
                batch_size=64, shuffle=False)

            Xtr, ytr = encode_features(model, sup_loader, device)
            Xte, yte = encode_features(model, test_loader, device)

            clf = fit_linear_probe(Xtr, ytr, n_classes, weight_decay, max_iter, device)
            acc = probe_accuracy(clf, Xte, yte, device)
            print(f"  linear-probe {shots}-shot seed{seed}: acc@1={acc:.3f}")
            results.append({"shots": shots, "seed": seed, "acc@1": acc,
                            "method": "linear_probe"})

    with open(out_dir / "linear_probe_results.json", "w") as f:
        json.dump(results, f, indent=2)

    # ---- comparison table vs zero-shot + LoRA (read from results.json) ----
    lora_path = out_dir / "results.json"
    lora = json.load(open(lora_path)) if lora_path.exists() else []

    def mean_acc(records, shots, method=None):
        accs = [r["acc@1"] for r in records
                if r["shots"] == shots and (method is None or r.get("method") == method)]
        return sum(accs) / len(accs) if accs else None

    shot_values = sorted({r["shots"] for r in results})
    zs = mean_acc(lora, 0)  # 0-shot rows in LoRA results = frozen zero-shot

    print("\n" + "=" * 64)
    print("FEW-SHOT COMPARISON on DeepWeeds (mean acc@1 over seeds)")
    print("=" * 64)
    print(f"  zero-shot (frozen, text prompts): {zs:.3f}" if zs is not None
          else "  zero-shot: run run.py for the 0-shot baseline")
    print(f"  {'shots':>5} | {'linear probe':>12} | {'CLIP-LoRA':>10}")
    print("  " + "-" * 36)
    for s in shot_values:
        lp = mean_acc(results, s, "linear_probe")
        lr = mean_acc(lora, s)
        lp_s = f"{lp:.3f}" if lp is not None else "  -  "
        lr_s = f"{lr:.3f}" if lr is not None else "  -  "
        print(f"  {s:>5} | {lp_s:>12} | {lr_s:>10}")
    print("=" * 64)
    print(f"Saved -> {out_dir/'linear_probe_results.json'}")


if __name__ == "__main__":
    main()
