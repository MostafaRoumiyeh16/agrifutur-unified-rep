"""Save and load encoded embeddings with full metadata.

Encoding images is the expensive step (especially large models on CPU).
This module persists image + text embeddings plus per-record metadata so
downstream evaluations (retrieval, zero-shot, UMAP) can run without
reloading the model or re-encoding.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import torch


def save_embeddings(out_path, image_emb, text_emb, records, meta):
    """Persist embeddings and metadata to a single .pt file.

    Args:
        out_path:    destination .pt path (parent dirs created if needed)
        image_emb:   (N, D) L2-normalized image embeddings
        text_emb:    (N, D) L2-normalized text embeddings
        records:     list of N dicts (image_path, text, label, group, dataset)
        meta:        dict of run-level metadata (backbone, dataset, etc.)

    Returns:
        the Path written
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "image_emb": image_emb.cpu(),
        "text_emb": text_emb.cpu(),
        "records": [
            {
                "image_path": str(r["image_path"]),
                "text": r["text"],
                "label": r["label"],
                "group": r.get("group", ""),
                "dataset": r.get("dataset", ""),
            }
            for r in records
        ],
        "meta": {**meta, "created": datetime.now(timezone.utc).isoformat()},
    }
    torch.save(payload, out_path)
    return out_path


def load_embeddings(path):
    """Load a saved embedding payload.

    Returns a dict with keys: image_emb, text_emb, records, meta.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Embedding file not found: {path}")
    return torch.load(path, weights_only=False)