"""Backbone abstraction: the frozen image-text hub.

Two frozen models sit behind one interface so the rest of the project
never cares which one is loaded. Both return L2-normalized embeddings in
the shared image-text space — ready to multiply directly into a similarity
matrix with sim = img_emb @ txt_emb.T.
"""

from __future__ import annotations

from typing import List

import torch
import torch.nn.functional as F
from PIL import Image


def _resolve_device(device: str | None) -> str:
    if device is not None:
        return device
    return "cuda" if torch.cuda.is_available() else "cpu"


class Backbone:
    """Base class. Subclasses implement _encode_image_raw / _encode_text_raw.

    Normalization and no_grad live here so subclasses cannot forget them.
    """

    name: str

    def __init__(self, device: str | None = None):
        self.device = _resolve_device(device)

    @torch.no_grad()
    def encode_image(self, images: List[Image.Image]) -> torch.Tensor:
        """Return (N, D) L2-normalized image embeddings."""
        raw = self._encode_image_raw(images)
        return F.normalize(raw.float(), dim=-1)

    @torch.no_grad()
    def encode_text(self, texts: List[str]) -> torch.Tensor:
        """Return (N, D) L2-normalized text embeddings."""
        raw = self._encode_text_raw(texts)
        return F.normalize(raw.float(), dim=-1)

    def _encode_image_raw(self, images: List[Image.Image]) -> torch.Tensor:
        raise NotImplementedError

    def _encode_text_raw(self, texts: List[str]) -> torch.Tensor:
        raise NotImplementedError


class OpenCLIPBackbone(Backbone):
    def __init__(self, model_name: str, pretrained: str, device: str | None = None):
        super().__init__(device)
        import open_clip

        model, _, preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained
        )
        self.model = model.eval().to(self.device)
        self.preprocess = preprocess
        self.tokenizer = open_clip.get_tokenizer(model_name)
        self.name = f"openclip/{model_name}/{pretrained}"

    def _encode_image_raw(self, images: List[Image.Image]) -> torch.Tensor:
        batch = torch.stack([self.preprocess(img) for img in images]).to(self.device)
        return self.model.encode_image(batch)

    def _encode_text_raw(self, texts: List[str]) -> torch.Tensor:
        tokens = self.tokenizer(texts).to(self.device)
        return self.model.encode_text(tokens)


class SigLIPBackbone(Backbone):
    def __init__(self, model_name: str, device: str | None = None):
        super().__init__(device)
        from transformers import AutoModel, AutoProcessor

        self.model = AutoModel.from_pretrained(model_name).eval().to(self.device)
        self.processor = AutoProcessor.from_pretrained(model_name)
        self.name = f"siglip/{model_name}"

    def _encode_image_raw(self, images: List[Image.Image]) -> torch.Tensor:
        inputs = self.processor(images=images, return_tensors="pt").to(self.device)
        return self.model.vision_model(**inputs).pooler_output

    def _encode_text_raw(self, texts: List[str]) -> torch.Tensor:
        # padding="max_length" matches how SigLIP was trained — do not change
        inputs = self.processor(
            text=texts, padding="max_length", truncation=True, return_tensors="pt"
        ).to(self.device)
        return self.model.text_model(**inputs).pooler_output

class ALIGNBackbone(Backbone):
    def __init__(self, model_name: str, device: str | None = None):
        super().__init__(device)
        from transformers import AlignModel, AlignProcessor

        self.model = AlignModel.from_pretrained(model_name).eval().to(self.device)
        self.processor = AlignProcessor.from_pretrained(model_name)
        self.name = f"align/{model_name}"

    def _encode_image_raw(self, images: List[Image.Image]) -> torch.Tensor:
        inputs = self.processor(images=images, return_tensors="pt").to(self.device)
        return self.model.get_image_features(**inputs).pooler_output

    def _encode_text_raw(self, texts: List[str]) -> torch.Tensor:
        inputs = self.processor(text=texts, padding=True,
                                truncation=True, return_tensors="pt").to(self.device)
        return self.model.get_text_features(**inputs).pooler_output

class OpenCLIPHubBackbone(Backbone):
    """OpenCLIP-format models loaded directly from HF Hub via the hf-hub: prefix.

    Covers BiomedCLIP and other community open_clip checkpoints that use
    create_model_from_pretrained instead of create_model_and_transforms.
    """

    def __init__(self, hf_hub_id: str, device: str | None = None):
        super().__init__(device)
        import open_clip

        model, preprocess = open_clip.create_model_from_pretrained(f"hf-hub:{hf_hub_id}")
        self.model = model.eval().to(self.device)
        self.preprocess = preprocess
        self.tokenizer = open_clip.get_tokenizer(f"hf-hub:{hf_hub_id}")
        self.name = f"openclip_hub/{hf_hub_id}"

    def _encode_image_raw(self, images: List[Image.Image]) -> torch.Tensor:
        batch = torch.stack([self.preprocess(img) for img in images]).to(self.device)
        return self.model.encode_image(batch)

    def _encode_text_raw(self, texts: List[str]) -> torch.Tensor:
        tokens = self.tokenizer(texts).to(self.device)
        return self.model.encode_text(tokens)

class SigLIP2Backbone(Backbone):
    """SigLIP2 models. Same get_*_features API as SigLIP but its own model class."""

    def __init__(self, model_name: str, device: str | None = None):
        super().__init__(device)
        from transformers import AutoModel, AutoProcessor

        self.model = AutoModel.from_pretrained(model_name).eval().to(self.device)
        self.processor = AutoProcessor.from_pretrained(model_name)
        self.name = f"siglip2/{model_name}"

    def _encode_image_raw(self, images: List[Image.Image]) -> torch.Tensor:
        inputs = self.processor(images=images, return_tensors="pt").to(self.device)
        return self.model.get_image_features(**inputs).pooler_output

    def _encode_text_raw(self, texts: List[str]) -> torch.Tensor:
        inputs = self.processor(
            text=texts, padding="max_length", truncation=True, return_tensors="pt"
        ).to(self.device)
        return self.model.get_text_features(**inputs).pooler_output

    
def load_backbone(cfg: dict, device: str | None = None) -> Backbone:
    """Factory. cfg is one entry from config/backbones.yaml.

    Args:
        cfg:    dict with at least a "type" key ("openclip" or "siglip")
        device: optional device override; auto-detects CUDA otherwise

    Raises:
        ValueError: if cfg["type"] is not recognised
    """
    kind = cfg["type"].lower()
    if kind == "openclip":
        return OpenCLIPBackbone(cfg["model_name"], cfg["pretrained"], device)
    if kind == "siglip":
        return SigLIPBackbone(cfg["model_name"], device)
    if kind == "align":
        return ALIGNBackbone(cfg["model_name"], device)
    if kind == "openclip_hub":
        return OpenCLIPHubBackbone(cfg["model_name"], device)
    if kind == "siglip2":
        return SigLIP2Backbone(cfg["model_name"], device)

    raise ValueError(
        f"Unknown backbone type: {cfg['type']!r}."
    )
