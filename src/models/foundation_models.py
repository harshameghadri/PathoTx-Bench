#!/usr/bin/env python3
"""
Pathology Foundation Model Integration (Phikon, UNI, Virchow, Prov-GigaPath, CONCH, ResNet).

Provides:
1. FoundationBackboneRegistry: Catalog of multi-million-parameter vision backbones.
2. FoundationFeatureExtractor & load_foundation_extractor: Unified transformers + timm feature extractor.
3. LoRABottleneckAdapter: Parameter-efficient fine-tuning module (rank r=32).
4. FoundationToGeneRegressor: Adapts foundation ViT embeddings to continuous multi-omics regression.
"""

import os
from typing import Dict, List, Optional, Tuple, Union

from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms


class FoundationBackboneRegistry:
    """Registry of pre-trained Computational Pathology Foundation Models."""

    MODELS = {
        "resnet50": {
            "name": "ImageNet ResNet-50",
            "dim": 2048,
            "architecture": "CNN",
            "pretraining": "ImageNet-1k",
            "source": "torchvision / timm",
            "timm_model_id": "resnet50",
            "backend": "timm",
            "pooling": "avg",
            "gated": False,
        },
        "dinov2": {
            "name": "DINOv2-Base (Meta AI)",
            "dim": 768,
            "architecture": "ViT-Base/14",
            "pretraining": "LVD-142M Natural Images (DINOv2 SSL, zero pathology/TCGA slides)",
            "source": "hf-hub: facebook/dinov2-base",
            "hf_model_id": "facebook/dinov2-base",
            "backend": "transformers",
            "pooling": "cls",
            "gated": False,
        },
        "phikon": {
            "name": "Phikon (Owkin)",
            "dim": 768,
            "architecture": "ViT-Base/16",
            "pretraining": "40M+ TCGA Pan-Cancer Histopathology Tiles (iBOT)",
            "source": "hf-hub: owkin/phikon",
            "hf_model_id": "owkin/phikon",
            "backend": "transformers",
            "pooling": "cls",
            "gated": False,
        },
        "uni": {
            "name": "UNI (Mahmood Lab)",
            "dim": 1024,
            "architecture": "ViT-Large/16",
            "pretraining": "100M+ WSI patches (Massive Multi-Tissue)",
            "source": "hf-hub: mahmoodlab/UNI",
            "hf_model_id": "mahmoodlab/UNI",
            "timm_model_id": "hf-hub:mahmoodlab/UNI",
            "backend": "timm",
            "pooling": "cls",
            "gated": True,
        },
        "virchow": {
            "name": "Virchow (Paige AI)",
            "dim": 2560,
            "architecture": "ViT-Huge/14",
            "pretraining": "1.5M Whole-Slide Images (Memorial Sloan Kettering)",
            "source": "hf-hub: paige-ai/Virchow",
            "hf_model_id": "paige-ai/Virchow",
            "timm_model_id": "hf-hub:paige-ai/Virchow",
            "backend": "timm",
            "pooling": "cls_patch_mean",
            "n_prefix_tokens": 1,
            "gated": True,
        },
        "virchow2": {
            "name": "Virchow2 (Paige AI)",
            "dim": 2560,
            "architecture": "ViT-Huge/14 (reg4)",
            "pretraining": "3.1M Whole-Slide Images (Memorial Sloan Kettering)",
            "source": "hf-hub: paige-ai/Virchow2",
            "hf_model_id": "paige-ai/Virchow2",
            "timm_model_id": "hf-hub:paige-ai/Virchow2",
            "backend": "timm",
            "pooling": "cls_patch_mean",
            "n_prefix_tokens": 5,
            "gated": True,
        },
        "gigapath": {
            "name": "Prov-GigaPath (Microsoft / Providence)",
            "dim": 1536,
            "architecture": "GigaPath-ViT",
            "pretraining": "1.3B Pathology Patches across 30k Patients",
            "source": "hf-hub: prov-gigapath/prov-gigapath",
            "hf_model_id": "prov-gigapath/prov-gigapath",
            "timm_model_id": "hf-hub:prov-gigapath/prov-gigapath",
            "backend": "timm",
            "pooling": "cls",
            "gated": True,
        },
        "conch": {
            "name": "CONCH (Mahmood Lab)",
            "dim": 512,
            "architecture": "Co-pathology Vision-Language ViT",
            "pretraining": "Cross-Modal Pathology Text-Image Pairs",
            "source": "hf-hub: mahmoodlab/CONCH",
            "hf_model_id": "mahmoodlab/CONCH",
            "backend": "transformers",
            "pooling": "cls",
            "gated": True,
        },
    }

    @classmethod
    def get_spec(cls, backbone_name: str) -> Optional[Dict]:
        """Resolve registry entry from a short alias, HuggingFace repo ID, or hf-hub: ID."""
        raw = backbone_name.strip().lower()
        cleaned = raw[len("hf-hub:"):].strip() if raw.startswith("hf-hub:") else raw
        norm = cleaned.replace("-", "").replace("_", "")
        if cleaned in cls.MODELS:
            return cls.MODELS[cleaned]
        for key, spec in cls.MODELS.items():
            hf_id = spec.get("hf_model_id", "").lower()
            timm_id = spec.get("timm_model_id", "").lower()
            if hf_id and (cleaned == hf_id or norm == hf_id.replace("-", "").replace("_", "")):
                return spec
            if timm_id and raw == timm_id:
                return spec
        for key in sorted(cls.MODELS.keys(), key=len, reverse=True):
            if key in norm:
                return cls.MODELS[key]
        return None

    @classmethod
    def get_dimension(cls, backbone_name: str) -> int:
        spec = cls.get_spec(backbone_name)
        if spec is not None:
            return spec["dim"]
        if "resnet18" in backbone_name.lower() or "resnet34" in backbone_name.lower():
            return 512
        return 2048


class FoundationFeatureExtractor(nn.Module):
    """
    Unified feature extractor wrapping either a HuggingFace `transformers` ViT/AutoModel
    or a `timm` vision backbone (including `hf-hub:` timm pathology models).
    """

    def __init__(
        self,
        backbone_name: str,
        model_id: str,
        backend: str,
        model: nn.Module,
        feature_dim: int,
        processor=None,
        transform=None,
        pooling: str = "cls",
        n_prefix_tokens: int = 1,
    ):
        super().__init__()
        self.backbone_name = backbone_name
        self.model_id = model_id
        self.backend = backend
        self.model = model
        self.feature_dim = int(feature_dim)
        self.num_features = int(feature_dim)
        self.processor = processor
        self.transform = transform
        self.pooling = pooling
        self.n_prefix_tokens = int(n_prefix_tokens)

    def preprocess_pil(self, images: Union[Image.Image, List[Image.Image]]) -> torch.Tensor:
        """Convert one or more PIL RGB images into a normalized `(B, 3, H, W)` tensor."""
        if isinstance(images, Image.Image):
            images = [images]
        if self.backend == "transformers" and self.processor is not None:
            encoded = self.processor(images=images, return_tensors="pt")
            return encoded["pixel_values"]
        return torch.stack([self.transform(img) for img in images])

    def _pool_tokens(self, tokens: torch.Tensor) -> torch.Tensor:
        """Pool 3D token sequence `(B, T, D)` according to backbone pooling policy."""
        if self.pooling == "cls_patch_mean":
            cls_tok = tokens[:, 0, :]
            n_prefix = self.n_prefix_tokens if tokens.size(1) > self.n_prefix_tokens else 1
            if tokens.size(1) > n_prefix:
                patch_mean = tokens[:, n_prefix:, :].mean(dim=1)
            else:
                patch_mean = cls_tok
            return torch.cat([cls_tok, patch_mean], dim=-1)
        if self.pooling == "avg":
            return tokens.mean(dim=1)
        return tokens[:, 0, :]

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """
        Extract patch-level feature vectors `(B, feature_dim)`.
        """
        if self.backend == "transformers":
            outputs = self.model(pixel_values=pixel_values)
            if hasattr(outputs, "last_hidden_state"):
                return self._pool_tokens(outputs.last_hidden_state)
            if hasattr(outputs, "pooler_output") and outputs.pooler_output is not None:
                return outputs.pooler_output
            if isinstance(outputs, (tuple, list)):
                return self._pool_tokens(outputs[0])
            raise ValueError(f"Unsupported transformers output type: {type(outputs)}")

        feats = self.model(pixel_values)
        if feats.dim() == 3:
            return self._pool_tokens(feats)
        if feats.dim() > 2:
            feats = feats.flatten(1)
        return feats


def load_foundation_extractor(
    backbone_name: str,
    device: Union[str, torch.device] = "cuda",
) -> FoundationFeatureExtractor:
    """
    Load a frozen pretrained pathology foundation or CNN feature extractor.

    Routing policy:
    - Registered backbones use explicit `spec["backend"]` (`"timm"` or `"transformers"`)
      and `spec["pooling"]` (`"cls"`, `"cls_patch_mean"`, or `"avg"`).
    - `hf-hub:` identifiers route cleanly to `timm.create_model(...)` (UNI, Virchow/Virchow2,
      Prov-GigaPath) unless explicitly registered under `"transformers"`.
    - Plain `<org>/<repo>` identifiers without `hf-hub:` default to `transformers`.
    """
    target_device = torch.device(device)
    if target_device.type == "cuda" and not torch.cuda.is_available():
        target_device = torch.device("cpu")

    spec = FoundationBackboneRegistry.get_spec(backbone_name)
    raw = backbone_name.strip()

    if spec is not None:
        backend = spec["backend"]
        pooling = spec.get("pooling", "cls" if backend == "transformers" else "avg")
        n_prefix_tokens = int(spec.get("n_prefix_tokens", 1))
    elif raw.startswith("hf-hub:"):
        backend = "timm"
        pooling = "cls"
        n_prefix_tokens = 1
    elif "/" in raw:
        backend = "transformers"
        pooling = "cls"
        n_prefix_tokens = 1
    else:
        backend = "timm"
        pooling = "avg"
        n_prefix_tokens = 1

    if spec is not None and spec.get("gated", False) and not os.environ.get("HF_TOKEN"):
        gated_id = spec.get("hf_model_id", spec.get("timm_model_id", raw))
        raise RuntimeError(
            f"Backbone '{backbone_name}' ({gated_id}) is gated on HuggingFace and HF_TOKEN is not set. "
            "Use non-gated 'phikon' (owkin/phikon) or set HF_TOKEN."
        )

    if backend == "transformers":
        hf_model_id = (
            spec["hf_model_id"]
            if (spec is not None and "hf_model_id" in spec)
            else raw.replace("hf-hub:", "").strip()
        )
        from transformers import AutoConfig, AutoImageProcessor, AutoModel, ViTModel

        processor = AutoImageProcessor.from_pretrained(hf_model_id)
        config = AutoConfig.from_pretrained(hf_model_id)
        if getattr(config, "model_type", "") == "vit":
            hf_model = ViTModel.from_pretrained(hf_model_id, add_pooling_layer=False)
        else:
            hf_model = AutoModel.from_pretrained(hf_model_id)

        hf_model = hf_model.to(target_device).eval()
        for param in hf_model.parameters():
            param.requires_grad_(False)

        feature_dim = int(getattr(config, "hidden_size", spec["dim"] if spec else 768))
        fallback_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        return FoundationFeatureExtractor(
            backbone_name=backbone_name,
            model_id=hf_model_id,
            backend="transformers",
            model=hf_model,
            feature_dim=feature_dim,
            processor=processor,
            transform=fallback_transform,
            pooling=pooling,
            n_prefix_tokens=n_prefix_tokens,
        )

    import timm

    if spec is not None:
        timm_id = spec.get("timm_model_id") or (f"hf-hub:{spec['hf_model_id']}" if "hf_model_id" in spec else raw)
    else:
        timm_id = raw

    timm_model = timm.create_model(timm_id, pretrained=True, num_classes=0).to(target_device).eval()
    for param in timm_model.parameters():
        param.requires_grad_(False)

    base_dim = getattr(timm_model, "num_features", None)
    if isinstance(base_dim, (int, float)) and int(base_dim) > 0:
        feature_dim = int(base_dim) * 2 if pooling == "cls_patch_mean" else int(base_dim)
    else:
        feature_dim = FoundationBackboneRegistry.get_dimension(raw)

    model_prefix = getattr(timm_model, "num_prefix_tokens", None)
    if spec is None and isinstance(model_prefix, int) and model_prefix > 0:
        n_prefix_tokens = model_prefix

    timm_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    return FoundationFeatureExtractor(
        backbone_name=backbone_name,
        model_id=timm_id,
        backend="timm",
        model=timm_model,
        feature_dim=feature_dim,
        processor=None,
        transform=timm_transform,
        pooling=pooling,
        n_prefix_tokens=n_prefix_tokens,
    )


class LoRABottleneckAdapter(nn.Module):
    """
    Parameter-Efficient Fine-Tuning (PEFT) Adapter for Pathology Foundation Features.
    h' = h + alpha * (W_up(GELU(W_down(h))))
    """

    def __init__(self, in_features: int, bottleneck_rank: int = 32, alpha: float = 0.1, dropout: float = 0.1):
        super().__init__()
        self.in_features = in_features
        self.bottleneck_rank = bottleneck_rank
        self.alpha = alpha

        self.down_proj = nn.Linear(in_features, bottleneck_rank, bias=False)
        self.up_proj = nn.Linear(bottleneck_rank, in_features, bias=False)
        self.act = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(in_features)

        # Zero-initialize up-projection so adapter starts as identity
        nn.init.zeros_(self.up_proj.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Applies residual LoRA bottleneck adaptation."""
        residual = x
        h = self.down_proj(self.norm(x))
        h = self.act(h)
        h = self.dropout(h)
        h = self.up_proj(h)
        return residual + self.alpha * h


class FoundationToGeneRegressor(nn.Module):
    """
    High-performance Multi-Omics Head for Pre-Computed Foundation Model Embeddings.
    Pairs a LoRA bottleneck adapter with spatial gated attention pooling and continuous regression.
    """

    def __init__(
        self,
        foundation_name: str = "uni",
        n_genes: int = 1000,
        adapter_rank: int = 32,
        dropout: float = 0.2,
        foundation_dim: Optional[int] = None,
    ):
        super().__init__()
        self.foundation_name = foundation_name
        self.foundation_dim = int(foundation_dim or FoundationBackboneRegistry.get_dimension(foundation_name))
        self.n_genes = n_genes

        # Feature Adapter
        self.adapter = LoRABottleneckAdapter(self.foundation_dim, bottleneck_rank=adapter_rank, dropout=dropout)

        # Gated Attention Pooling
        self.attn_V = nn.Linear(self.foundation_dim, 256)
        self.attn_U = nn.Linear(self.foundation_dim, 256)
        self.attn_w = nn.Linear(256, 1)

        # Multi-gene Head + residual linear skip
        self.out_norm = nn.LayerNorm(self.foundation_dim)
        self.residual_skip = nn.Linear(self.foundation_dim, n_genes)
        self.head = nn.Sequential(
            nn.Linear(self.foundation_dim, 512),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(512, n_genes),
        )

    def forward(
        self,
        features: torch.Tensor,
        return_attention: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        Args:
            features: (N, foundation_dim) or (1, N, foundation_dim) or (B, N, foundation_dim)
        """
        if features.dim() == 2:
            features = features.unsqueeze(0)

        # 1. Adapt Foundation Features: (B, N, D)
        h = self.adapter(features)

        # 2. Gated Attention Pooling: (B, N, 1)
        a_v = torch.tanh(self.attn_V(h))
        a_u = torch.sigmoid(self.attn_U(h))
        attn_logits = self.attn_w(a_v * a_u)
        attn_weights = F.softmax(attn_logits, dim=1)

        slide_repr = torch.sum(h * attn_weights, dim=1)  # (B, D)

        # 3. Continuous Gene Expression Prediction
        normed = self.out_norm(slide_repr)
        predictions = self.residual_skip(normed) + self.head(normed)  # (B, n_genes)

        if return_attention:
            attn_out = attn_weights.squeeze(-1)
            if attn_out.size(0) == 1:
                attn_out = attn_out.squeeze(0)
            return predictions, attn_out
        return predictions
