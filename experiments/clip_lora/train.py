"""Few-shot LoRA training loop for CLIP-LoRA on DeepWeeds.

Trains ONLY the injected LoRA factors with cross-entropy on the cosine
similarity logits between image embeddings and class-caption embeddings
(the standard CLIP zero-shot prediction head, Eqs. 1-3 in the paper).
"""

from __future__ import annotations

import itertools

import torch
import torch.nn.functional as F

from lora import lora_parameters


def _encode_text(model, tokens: torch.Tensor) -> torch.Tensor:
    feats = model.encode_text(tokens)
    return F.normalize(feats, dim=-1)


def _adapts_text_encoder(config: dict) -> bool:
    """Whether the configured LoRA encoders include the text tower."""
    return config.get("encoders", "both") in ("text", "both")


def train_lora(model, tokenizer, support_loader, class_captions, config: dict,
               device: torch.device):
    """Train LoRA factors on the support set. Returns the trained model.

    Args:
        model:          OpenCLIP model with LoRA already injected
        tokenizer:      open_clip tokenizer
        support_loader: DataLoader over (image, label) support pairs
        class_captions: list of K class caption strings
        config:         dict (the 'train' + 'lora' sections matter here)
        device:         torch device
    """
    shots = len(support_loader.dataset) // len(class_captions)
    total_iters = max(1, config["iterations_per_shot"] * max(shots, 1))
    adapt_text = _adapts_text_encoder(config)

    text_tokens = tokenizer(class_captions).to(device)
    logit_scale = model.logit_scale.exp().detach()

    params = list(lora_parameters(model))
    optim = torch.optim.AdamW(params, lr=config["lr"],
                              weight_decay=config["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=total_iters)

    model.train()
    # If the text tower is frozen, its class embeddings are constant -> cache.
    cached_text = None if adapt_text else _encode_text(model, text_tokens).detach()

    data_iter = itertools.cycle(support_loader)
    for step in range(total_iters):
        images, labels = next(data_iter)
        images, labels = images.to(device), labels.to(device)

        img_feats = F.normalize(model.encode_image(images), dim=-1)
        text_feats = _encode_text(model, text_tokens) if adapt_text else cached_text
        logits = logit_scale * img_feats @ text_feats.t()

        loss = F.cross_entropy(logits, labels)
        optim.zero_grad()
        loss.backward()
        optim.step()
        sched.step()

        if step % max(1, total_iters // 10) == 0 or step == total_iters - 1:
            print(f"    iter {step+1}/{total_iters}  loss={loss.item():.4f}")

    return model
