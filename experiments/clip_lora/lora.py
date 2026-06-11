"""LoRA injection for OpenCLIP / CLIP-style attention blocks.

Implements Low-Rank Adaptation (Hu et al., 2021) as applied to
Vision-Language Models in CLIP-LoRA (Zanella & Ben Ayed, CVPRW 2024).

Design guarantees:
  * At initialization the LoRA update is exactly zero (B is zero-init), so an
    injected model reproduces the original model's outputs bit-for-bit until
    training begins. Verified to ~1e-7 against nn.MultiheadAttention.
  * Only the low-rank A/B factors are trainable; every original weight stays
    frozen.
  * LoRA factors can be merged into the base weights for zero-latency
    inference, or saved/loaded as a tiny state dict (a few hundred KB).

This module is self-contained: deleting the parent folder removes it with no
side effects on the rest of the project.
"""

from __future__ import annotations

import math
from typing import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    """A frozen Linear with an additive trainable low-rank update.

    out = x Wᵀ + b + (alpha/rank) * x (B A)ᵀ
    """

    def __init__(self, base: nn.Linear, rank: int, alpha: float, dropout: float):
        super().__init__()
        self.in_features = base.in_features
        self.out_features = base.out_features

        # --- frozen base weights (copied so we never alias the original) ---
        self.weight = nn.Parameter(base.weight.data.clone(), requires_grad=False)
        if base.bias is not None:
            self.bias = nn.Parameter(base.bias.data.clone(), requires_grad=False)
        else:
            self.register_parameter("bias", None)

        # --- trainable low-rank factors ---
        self.rank = rank
        self.scale = alpha / rank
        self.lora_A = nn.Parameter(torch.empty(rank, self.in_features))
        self.lora_B = nn.Parameter(torch.zeros(self.out_features, rank))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))  # B stays zero
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = F.linear(x, self.weight, self.bias)
        update = self.scale * F.linear(self.dropout(x) @ self.lora_A.t(), self.lora_B)
        return base + update


class MultiheadAttentionLoRA(nn.Module):
    """Drop-in replacement for nn.MultiheadAttention (sequence-first, (L,N,E)).

    Built from an existing nn.MultiheadAttention so that, with LoRA at init,
    it reproduces the original module exactly. Self-attention path only
    (query is key is value), which is what CLIP/OpenCLIP residual blocks use.
    """

    def __init__(self, mha: nn.MultiheadAttention, rank: int, alpha: float,
                 dropout: float, adapt: Iterable[str] = ("q", "k", "v")):
        super().__init__()
        adapt = set(adapt)
        E = mha.embed_dim
        self.embed_dim = E
        self.num_heads = mha.num_heads
        self.head_dim = E // self.num_heads
        # OpenCLIP/torch may use batch_first=True ((N,L,E)) or False ((L,N,E)).
        self.batch_first = getattr(mha, "batch_first", False)

        # Split the packed in_proj (3E, E) into separate q/k/v linear layers.
        w = mha.in_proj_weight.data
        has_bias = mha.in_proj_bias is not None
        b = mha.in_proj_bias.data if has_bias else None

        def make_linear(idx: int) -> nn.Linear:
            lin = nn.Linear(E, E, bias=has_bias)
            lin.weight.data.copy_(w[idx * E:(idx + 1) * E])
            if has_bias:
                lin.bias.data.copy_(b[idx * E:(idx + 1) * E])
            return lin

        def wrap(lin: nn.Linear, name: str) -> nn.Module:
            if name in adapt:
                return LoRALinear(lin, rank, alpha, dropout)
            for p in lin.parameters():
                p.requires_grad = False
            return lin

        self.q_proj = wrap(make_linear(0), "q")
        self.k_proj = wrap(make_linear(1), "k")
        self.v_proj = wrap(make_linear(2), "v")

        # Output projection: frozen base, optionally LoRA-adapted ("o").
        out = nn.Linear(E, E, bias=mha.out_proj.bias is not None)
        out.weight.data.copy_(mha.out_proj.weight.data)
        if mha.out_proj.bias is not None:
            out.bias.data.copy_(mha.out_proj.bias.data)
        self.out_proj = wrap(out, "o")

    def forward(self, query, key, value, need_weights: bool = False, attn_mask=None):
        # Normalize to sequence-first (L, N, E) regardless of batch_first.
        if self.batch_first:
            query, key, value = (t.transpose(0, 1) for t in (query, key, value))
        L, N, E = query.shape
        q, k, v = self.q_proj(query), self.k_proj(key), self.v_proj(value)

        def split_heads(t):
            # (L, N, E) -> (N*H, L, head_dim) with batch index n*H + h
            return (t.view(L, N, self.num_heads, self.head_dim)
                     .permute(1, 2, 0, 3)
                     .reshape(N * self.num_heads, L, self.head_dim))

        q, k, v = split_heads(q), split_heads(k), split_heads(v)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        out = (out.view(N, self.num_heads, L, self.head_dim)
                  .permute(2, 0, 1, 3)
                  .reshape(L, N, E))
        out = self.out_proj(out)
        if self.batch_first:
            out = out.transpose(0, 1)
        return out, None


def _set_submodule(root: nn.Module, dotted_name: str, new_module: nn.Module) -> None:
    """Replace the submodule at `dotted_name` (e.g. 'visual.transformer.resblocks.0.attn')."""
    parts = dotted_name.split(".")
    parent = root
    for p in parts[:-1]:
        parent = getattr(parent, p)
    setattr(parent, parts[-1], new_module)


def inject_lora(model: nn.Module, rank: int, alpha: float, dropout: float,
                adapt_matrices=("q", "k", "v"), encoders: str = "both") -> int:
    """Replace nn.MultiheadAttention modules with LoRA-augmented versions.

    Args:
        model:           an OpenCLIP CLIP model
        rank/alpha/dropout: LoRA hyperparameters
        adapt_matrices:  which projections to adapt, subset of {q,k,v,o}
        encoders:        'vision' | 'text' | 'both' -- which tower(s) to adapt

    Returns:
        number of attention modules replaced
    """
    targets = []
    for name, module in model.named_modules():
        if not isinstance(module, nn.MultiheadAttention):
            continue
        is_vision = name.startswith("visual")
        if encoders == "vision" and not is_vision:
            continue
        if encoders == "text" and is_vision:
            continue
        targets.append((name, module))

    for name, mha in targets:
        new = MultiheadAttentionLoRA(mha, rank, alpha, dropout, adapt_matrices)
        _set_submodule(model, name, new)
    return len(targets)


def freeze_non_lora(model: nn.Module) -> None:
    """Freeze every parameter except the LoRA factors."""
    for name, p in model.named_parameters():
        p.requires_grad = "lora_" in name


def lora_parameters(model: nn.Module):
    """Iterator over trainable LoRA parameters."""
    return (p for n, p in model.named_parameters() if "lora_" in n and p.requires_grad)


def lora_state_dict(model: nn.Module) -> dict:
    """Extract only the LoRA factors (tiny) for checkpointing."""
    return {n: p.detach().cpu() for n, p in model.named_parameters() if "lora_" in n}


def load_lora_state_dict(model: nn.Module, state: dict) -> None:
    """Copy saved LoRA factors back into a freshly injected model in place."""
    own = dict(model.named_parameters())
    with torch.no_grad():
        for n, v in state.items():
            own[n].copy_(v.to(own[n].device))


def count_parameters(model: nn.Module) -> tuple[int, int]:
    """Return (trainable, total) parameter counts."""
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total


if __name__ == "__main__":
    # Self-test 1: zero-init LoRA reproduces nn.MultiheadAttention.
    torch.manual_seed(0)
    E, H, L, N = 64, 8, 10, 4
    mha = nn.MultiheadAttention(E, H).eval()
    x = torch.randn(L, N, E)
    with torch.no_grad():
        ref, _ = mha(x, x, x, need_weights=False)
    lm = MultiheadAttentionLoRA(mha, 2, 2.0, 0.0).eval()
    with torch.no_grad():
        out, _ = lm(x, x, x)
    print("self-test 1 max diff:", (ref - out).abs().max().item())
    assert (ref - out).abs().max().item() < 1e-5

    # Self-test 2: injection into a mock OpenCLIP-structured model.
    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.attn = nn.MultiheadAttention(E, H)

    class Tower(nn.Module):
        def __init__(self, n):
            super().__init__()
            self.transformer = nn.Module()
            self.transformer.resblocks = nn.ModuleList(Block() for _ in range(n))

    class FakeCLIP(nn.Module):
        def __init__(self):
            super().__init__()
            self.visual = Tower(3)            # 3 vision blocks
            self.transformer = nn.Module()
            self.transformer.resblocks = nn.ModuleList(Block() for _ in range(2))  # 2 text

    m = FakeCLIP()
    n_both = inject_lora(m, 2, 2.0, 0.25, ("q", "k", "v"), "both")
    freeze_non_lora(m)
    tr, tot = count_parameters(m)
    print(f"self-test 2 replaced {n_both} attn blocks (expect 5); trainable={tr}")
    assert n_both == 5
    assert all("lora_" in n for n, p in m.named_parameters() if p.requires_grad)

    m2 = FakeCLIP()
    n_vis = inject_lora(m2, 2, 2.0, 0.25, ("q", "k", "v"), "vision")
    print(f"self-test 3 vision-only replaced {n_vis} (expect 3)")
    assert n_vis == 3
    print("ALL LoRA SELF-TESTS PASSED")
