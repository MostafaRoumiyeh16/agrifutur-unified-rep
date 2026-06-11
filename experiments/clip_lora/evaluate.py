"""Evaluate a (LoRA-adapted or frozen) CLIP model on the DeepWeeds test split."""

from __future__ import annotations

import torch
import torch.nn.functional as F


@torch.no_grad()
def evaluate(model, tokenizer, test_loader, class_captions: list,
             device: torch.device) -> dict:
    """Compute top-1 / top-5 accuracy on the test set.

    Returns a dict: {acc@1, acc@5, n, n_classes}.
    """
    model.eval()
    text_tokens = tokenizer(class_captions).to(device)
    text_feats = F.normalize(model.encode_text(text_tokens), dim=-1)
    logit_scale = model.logit_scale.exp()

    n = 0
    correct1 = 0
    correct5 = 0
    k5 = min(5, len(class_captions))
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        img_feats = F.normalize(model.encode_image(images), dim=-1)
        logits = logit_scale * img_feats @ text_feats.t()
        top5 = logits.topk(k5, dim=1).indices
        correct1 += (top5[:, 0] == labels).sum().item()
        correct5 += (top5 == labels.unsqueeze(1)).any(dim=1).sum().item()
        n += labels.numel()

    return {
        "acc@1": correct1 / max(n, 1),
        "acc@5": correct5 / max(n, 1),
        "n": n,
        "n_classes": len(class_captions),
    }
