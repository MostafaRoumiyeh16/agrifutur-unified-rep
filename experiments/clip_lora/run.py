"""Entry point for the CLIP-LoRA experiment.

Orchestrates: load config -> build OpenCLIP model -> (optionally inject LoRA)
-> build balanced few-shot data -> train LoRA -> evaluate -> save results.
Sweeps over shots and seeds defined in config.yaml. The active dataset is
chosen by `dataset.name` in config.yaml. Writes EVERYTHING under the
configured output directory and nowhere else.

Run from the project root:
    python experiments/clip_lora/run.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import open_clip  # noqa: E402  (already a project dependency via OpenCLIPBackbone)

from _shared import load_config, resolve_device  # noqa: E402
from data import FewShotImageDataset, build_splits, class_prompts  # noqa: E402
from evaluate import evaluate  # noqa: E402
from lora import (  # noqa: E402
    count_parameters,
    freeze_non_lora,
    inject_lora,
    lora_state_dict,
)
from train import train_lora  # noqa: E402


def build_model(cfg: dict, device: torch.device, inject: bool):
    """Create a fresh OpenCLIP model, optionally inject + freeze LoRA."""
    model, _, preprocess = open_clip.create_model_and_transforms(
        cfg["model"]["name"], pretrained=cfg["model"]["pretrained"]
    )
    tokenizer = open_clip.get_tokenizer(cfg["model"]["name"])
    model = model.to(device)
    if inject:
        n = inject_lora(
            model,
            rank=cfg["lora"]["rank"],
            alpha=cfg["lora"]["alpha"],
            dropout=cfg["lora"]["dropout"],
            adapt_matrices=tuple(cfg["lora"]["adapt_matrices"]),
            encoders=cfg["lora"]["encoders"],
        )
        freeze_non_lora(model)
        model = model.to(device)
        tr, tot = count_parameters(model)
        print(f"  injected LoRA into {n} attention blocks | "
              f"trainable {tr:,} / {tot:,} ({100*tr/tot:.3f}%)")
    return model, tokenizer, preprocess


def main():
    cfg = load_config()
    device = resolve_device(cfg)
    dataset_name = cfg["dataset"]["name"]
    print(f"Dataset: {dataset_name}")

    out_dir = Path(cfg["output"]["dir"])
    (out_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    (out_dir / "logs").mkdir(parents=True, exist_ok=True)

    stamp = time.strftime("%Y%m%d-%H%M%S")
    results = []
    # shots = 0 is the frozen zero-shot baseline (no injection, no training)
    shot_list = [0] + list(cfg["train"]["shots"])

    for shots in shot_list:
        for seed in cfg["train"]["seeds"]:
            tag = f"{shots}shot_seed{seed}"
            print(f"\n=== {tag} ===")

            support, test, label_to_idx, label_to_caption = build_splits(
                cfg["dataset"], shots, seed
            )
            captions = class_prompts(label_to_idx, label_to_caption)

            inject = shots > 0
            model, tokenizer, preprocess = build_model(cfg, device, inject)

            if inject and support:
                support_ds = FewShotImageDataset(support, label_to_idx, preprocess)
                support_loader = DataLoader(
                    support_ds, batch_size=min(cfg["train"]["batch_size"], len(support_ds)),
                    shuffle=True, drop_last=False
                )
                train_cfg = {**cfg["train"], "encoders": cfg["lora"]["encoders"]}
                train_lora(model, tokenizer, support_loader, captions, train_cfg, device)
                torch.save(lora_state_dict(model),
                           out_dir / "checkpoints" / f"lora_{dataset_name}_{tag}.pt")

            test_ds = FewShotImageDataset(test, label_to_idx, preprocess)
            test_loader = DataLoader(test_ds, batch_size=64, shuffle=False)
            metrics = evaluate(model, tokenizer, test_loader, captions, device)
            metrics.update(shots=shots, seed=seed, dataset=dataset_name)
            print(f"  -> acc@1={metrics['acc@1']:.3f}  acc@5={metrics['acc@5']:.3f}")
            results.append(metrics)

            with open(out_dir / f"results_{dataset_name}.json", "w") as f:
                json.dump(results, f, indent=2)

    # console summary: mean acc@1 per shot
    print("\n" + "=" * 50)
    print(f"SUMMARY | {dataset_name} (mean acc@1 over seeds)")
    print("=" * 50)
    for shots in shot_list:
        accs = [r["acc@1"] for r in results if r["shots"] == shots]
        print(f"  {shots:>2}-shot:  {sum(accs)/len(accs):.3f}")
    with open(out_dir / "logs" / f"run_{dataset_name}_{stamp}.json", "w") as f:
        json.dump({"config": cfg, "results": results}, f, indent=2)
    print(f"\nResults -> {out_dir/f'results_{dataset_name}.json'}")


if __name__ == "__main__":
    main()