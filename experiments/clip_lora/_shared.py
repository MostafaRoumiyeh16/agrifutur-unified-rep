"""Shared helpers for the CLIP-LoRA experiment scripts.

Small, dependency-light utilities used by more than one entry point
(`run.py`, `linear_probe.py`, `linear_probe_backbone.py`): config/device
loading and the linear-probe fit/accuracy routines. Factored here so the
linear-probe baselines share one implementation instead of duplicating it.

Behaviour is identical to the inlined versions these replaced — this module
introduces no new logic and no new dependency.
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parents[1]


def load_config() -> dict:
    """Load the experiment hyperparameters from `config.yaml`."""
    with open(HERE / "config.yaml") as f:
        return yaml.safe_load(f)


def load_backbones() -> dict:
    """Load the project's backbone registry from `config/backbones.yaml`."""
    with open(PROJECT_ROOT / "config" / "backbones.yaml") as f:
        return yaml.safe_load(f)


def resolve_device(cfg: dict) -> torch.device:
    """Resolve the configured device, falling back to CPU if CUDA is absent."""
    want = cfg["device"]
    use = want if (want == "cpu" or torch.cuda.is_available()) else "cpu"
    return torch.device(use)


def fit_linear_probe(X: torch.Tensor, y: torch.Tensor, num_classes: int,
                     weight_decay: float, max_iter: int,
                     device: torch.device) -> nn.Linear:
    """Fit multinomial logistic regression (frozen features -> class).

    A softmax linear classifier trained with cross-entropy + L2 is exactly
    multinomial logistic regression — the CLIP paper's linear-probe protocol.

    The L2 penalty is divided by the number of support samples N so that it
    stays on the same per-sample scale as the mean-reduced cross-entropy.
    Without this, the *effective* regularization strength would be N*weight_decay
    and would change with the shot count (N = shots * num_classes), bending the
    few-shot curve. Normalizing by N keeps `weight_decay` meaning the same thing
    at every shot count.
    """
    clf = nn.Linear(X.shape[1], num_classes).to(device)
    X, y = X.to(device), y.to(device)
    n = X.shape[0]
    opt = torch.optim.LBFGS(clf.parameters(), lr=1.0, max_iter=max_iter,
                            line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(clf(X), y) + weight_decay * clf.weight.pow(2).sum() / n
        loss.backward()
        return loss

    opt.step(closure)
    return clf


@torch.no_grad()
def probe_accuracy(clf: nn.Linear, X: torch.Tensor, y: torch.Tensor,
                   device: torch.device) -> float:
    """Top-1 accuracy of a fitted linear probe on `(X, y)`."""
    pred = clf(X.to(device)).argmax(1).cpu()
    return (pred == y).float().mean().item()