"""CLI entry point for the Step 1 smoke test.

Usage (from project root):
    python scripts/run_smoke_test.py --backbone openclip
    python scripts/run_smoke_test.py --backbone siglip
    python scripts/run_smoke_test.py --backbone all
"""

import argparse
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.backbone import load_backbone
from src.smoke_test import load_pairs, run, print_report


def parse_args():
    parser = argparse.ArgumentParser(description="Run the Step 1 smoke test.")
    parser.add_argument(
        "--backbone",
        default="all",
        help="Which backbone to test: openclip | siglip | all (default: all)",
    )
    parser.add_argument(
        "--config",
        default=str(ROOT / "config" / "backbones.yaml"),
        help="Path to backbones config file",
    )
    parser.add_argument(
        "--manifest",
        default=str(ROOT / "data" / "smoke_test" / "manifest.csv"),
        help="Path to the manifest CSV",
    )
    parser.add_argument(
        "--images",
        default=str(ROOT / "data" / "smoke_test" / "images"),
        help="Path to the folder containing smoke test images",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    cfg = yaml.safe_load(open(args.config))
    backbones_to_run = list(cfg.keys()) if args.backbone == "all" else [args.backbone]

    # Validate requested backbone names before loading any model
    for name in backbones_to_run:
        if name not in cfg:
            print(f"Error: backbone '{name}' not found in config. "
                  f"Available: {list(cfg.keys())}")
            sys.exit(1)

    pairs = load_pairs(Path(args.manifest), Path(args.images))
    print(f"Loaded {len(pairs)} pairs "
          f"({sum(1 for p in pairs if p.group == 'control')} control, "
          f"{sum(1 for p in pairs if p.group == 'agri')} agri)")

    all_results = {}
    for name in backbones_to_run:
        print(f"\nLoading backbone: {name} ...")
        backbone = load_backbone(cfg[name])
        results = run(backbone, pairs)
        print_report(results)
        all_results[name] = results

    if len(all_results) > 1:
        print("\n" + "#" * 60)
        print("COMPARISON")
        print("#" * 60)
        for name, results in all_results.items():
            o = results["overall"]
            print(f"  {name:<12}  overall R@1 = {o['r@1']:.2f}  "
                  f"mean_rank = {o['mean_rank']:.2f}")
        print("\nThe backbone with higher R@1 is the stronger hub candidate.")
        print("#" * 60)


if __name__ == "__main__":
    main()