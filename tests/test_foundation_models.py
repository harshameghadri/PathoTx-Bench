#!/usr/bin/env python3
"""
Unit tests for src/models/foundation_models.py:
- Registry backend ("timm" | "transformers") and pooling ("cls" | "cls_patch_mean" | "avg") metadata
- Clean routing of hf-hub: timm pathology backbones (UNI, Virchow2, Prov-GigaPath) to timm.create_model
- Clean routing of Owkin Phikon to HuggingFace transformers
- Gated HF_TOKEN guard, LoRABottleneckAdapter identity initialization, and FoundationToGeneRegressor
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
import torch.nn as nn
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from src.models.foundation_models import (
    FoundationBackboneRegistry,
    FoundationFeatureExtractor,
    FoundationToGeneRegressor,
    LoRABottleneckAdapter,
    load_foundation_extractor,
)


def test_registry_has_explicit_backend_and_pooling_metadata():
    valid_backends = {"timm", "transformers"}
    valid_poolings = {"cls", "cls_patch_mean", "avg"}

    for key in ("resnet50", "dinov2", "phikon", "uni", "virchow", "virchow2", "gigapath", "conch"):
        spec = FoundationBackboneRegistry.get_spec(key)
        assert spec is not None, f"Missing registry entry for {key}"
        assert spec["backend"] in valid_backends
        assert spec["pooling"] in valid_poolings

    assert FoundationBackboneRegistry.get_spec("uni")["backend"] == "timm"
    assert FoundationBackboneRegistry.get_spec("virchow")["backend"] == "timm"
    assert FoundationBackboneRegistry.get_spec("virchow2")["backend"] == "timm"
    assert FoundationBackboneRegistry.get_spec("gigapath")["backend"] == "timm"
    assert FoundationBackboneRegistry.get_spec("dinov2")["backend"] == "transformers"
    assert FoundationBackboneRegistry.get_spec("dinov2")["pooling"] == "cls"
    assert FoundationBackboneRegistry.get_spec("dinov2")["gated"] is False
    assert FoundationBackboneRegistry.get_spec("phikon")["backend"] == "transformers"
    assert FoundationBackboneRegistry.get_spec("phikon")["pooling"] == "cls"
    assert FoundationBackboneRegistry.get_spec("virchow2")["pooling"] == "cls_patch_mean"

    # Lookup via hf-hub: prefix distinguishes virchow vs virchow2
    assert FoundationBackboneRegistry.get_spec("hf-hub:mahmoodlab/UNI")["hf_model_id"] == "mahmoodlab/UNI"
    assert FoundationBackboneRegistry.get_spec("hf-hub:paige-ai/Virchow")["hf_model_id"] == "paige-ai/Virchow"
    assert FoundationBackboneRegistry.get_spec("hf-hub:paige-ai/Virchow2")["hf_model_id"] == "paige-ai/Virchow2"
    assert FoundationBackboneRegistry.get_spec("hf-hub:prov-gigapath/prov-gigapath")["hf_model_id"] == "prov-gigapath/prov-gigapath"


@pytest.mark.parametrize(
    "backbone_arg,expected_timm_id,base_dim,n_tokens,expected_out_dim,pooling",
    [
        ("uni", "hf-hub:mahmoodlab/UNI", 1024, 0, 1024, "cls"),
        ("hf-hub:mahmoodlab/UNI", "hf-hub:mahmoodlab/UNI", 1024, 0, 1024, "cls"),
        ("virchow2", "hf-hub:paige-ai/Virchow2", 1280, 261, 2560, "cls_patch_mean"),
        ("hf-hub:paige-ai/Virchow2", "hf-hub:paige-ai/Virchow2", 1280, 261, 2560, "cls_patch_mean"),
        ("gigapath", "hf-hub:prov-gigapath/prov-gigapath", 1536, 197, 1536, "cls"),
        ("hf-hub:prov-gigapath/prov-gigapath", "hf-hub:prov-gigapath/prov-gigapath", 1536, 197, 1536, "cls"),
        ("hf-hub:custom-org/custom-timm-vit", "hf-hub:custom-org/custom-timm-vit", 512, 0, 512, "cls"),
    ],
)
def test_hf_hub_timm_models_route_to_timm_not_transformers(
    monkeypatch,
    backbone_arg,
    expected_timm_id,
    base_dim,
    n_tokens,
    expected_out_dim,
    pooling,
):
    monkeypatch.setenv("HF_TOKEN", "test-hf-token")

    class FakeTimmModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.dummy = nn.Parameter(torch.zeros(1))
            self.num_features = base_dim
            self.num_prefix_tokens = 5 if "Virchow2" in expected_timm_id else 1

        def forward(self, x):
            bsz = x.size(0)
            if n_tokens == 0:
                return torch.ones((bsz, base_dim), dtype=x.dtype, device=x.device)
            tokens = torch.zeros((bsz, n_tokens, base_dim), dtype=x.dtype, device=x.device)
            # Distinct CLS (=1.0), register tokens (=99.0), and patch tokens (=3.0)
            tokens[:, 0, :] = 1.0
            if self.num_prefix_tokens > 1:
                tokens[:, 1:self.num_prefix_tokens, :] = 99.0
            tokens[:, self.num_prefix_tokens:, :] = 3.0
            return tokens

    created_calls = []

    def fake_create_model(model_id, pretrained=True, num_classes=0):
        created_calls.append((model_id, pretrained, num_classes))
        return FakeTimmModel()

    def forbid_transformers(*args, **kwargs):
        raise AssertionError("transformers AutoModel/ViTModel must NOT be called for timm backbones")

    with patch("timm.create_model", side_effect=fake_create_model), \
         patch("transformers.AutoModel.from_pretrained", side_effect=forbid_transformers), \
         patch("transformers.ViTModel.from_pretrained", side_effect=forbid_transformers):
        extractor = load_foundation_extractor(backbone_arg, device="cpu")

    assert created_calls == [(expected_timm_id, True, 0)]
    assert isinstance(extractor, FoundationFeatureExtractor)
    assert extractor.backend == "timm"
    assert extractor.pooling == pooling
    assert extractor.feature_dim == expected_out_dim

    img = Image.new("RGB", (256, 256), (128, 100, 140))
    pixel_values = extractor.preprocess_pil([img, img])
    assert pixel_values.shape == (2, 3, 224, 224)

    with torch.no_grad():
        feats = extractor(pixel_values)
    assert feats.shape == (2, expected_out_dim)
    if pooling == "cls_patch_mean":
        # CLS (=1.0) concatenated with mean of patch tokens (=3.0), ignoring register tokens (=99.0)
        assert torch.allclose(feats[:, :base_dim], torch.ones((2, base_dim)))
        assert torch.allclose(feats[:, base_dim:], torch.full((2, base_dim), 3.0))


def test_phikon_routes_to_transformers_and_gated_requires_token(monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    for gated_name in ("uni", "virchow2", "gigapath"):
        with pytest.raises(RuntimeError, match="HF_TOKEN"):
            load_foundation_extractor(gated_name, device="cpu")

    class FakeViT(nn.Module):
        def __init__(self):
            super().__init__()
            self.dummy = nn.Parameter(torch.zeros(1))

        def forward(self, pixel_values):
            bsz = pixel_values.size(0)
            hidden = torch.zeros((bsz, 197, 768), dtype=pixel_values.dtype, device=pixel_values.device)
            hidden[:, 0, :] = 2.5
            return SimpleNamespace(last_hidden_state=hidden)

    def fake_processor(images, return_tensors="pt"):
        return {"pixel_values": torch.zeros((len(images), 3, 224, 224), dtype=torch.float32)}

    with patch("transformers.AutoImageProcessor.from_pretrained", return_value=fake_processor), \
         patch("transformers.AutoConfig.from_pretrained", return_value=SimpleNamespace(model_type="vit", hidden_size=768)), \
         patch("transformers.ViTModel.from_pretrained", return_value=FakeViT()), \
         patch("timm.create_model", side_effect=AssertionError("timm must not be called for phikon")):
        extractor = load_foundation_extractor("phikon", device="cpu")

    assert extractor.backend == "transformers"
    assert extractor.pooling == "cls"
    assert extractor.feature_dim == 768
    px = extractor.preprocess_pil(Image.new("RGB", (224, 224), (10, 20, 30)))
    feats = extractor(px)
    assert feats.shape == (1, 768)
    assert torch.allclose(feats, torch.full((1, 768), 2.5))


@pytest.mark.parametrize(
    "alias",
    [
        "dinov2",
        "dinov2-base",
        "facebook/dinov2-base",
        "hf-hub:facebook/dinov2-base",
        "hf-hub: facebook/dinov2-base",
    ],
)
def test_dinov2_registry_aliases_and_metadata(alias):
    spec = FoundationBackboneRegistry.get_spec(alias)
    assert spec is not None
    assert spec["name"] == "DINOv2-Base (Meta AI)"
    assert spec["dim"] == 768
    assert spec["architecture"] == "ViT-Base/14"
    assert spec["pretraining"] == "LVD-142M Natural Images (DINOv2 SSL, zero pathology/TCGA slides)"
    assert spec["source"] == "hf-hub: facebook/dinov2-base"
    assert spec["hf_model_id"] == "facebook/dinov2-base"
    assert spec["backend"] == "transformers"
    assert spec["pooling"] == "cls"
    assert spec["gated"] is False
    assert FoundationBackboneRegistry.get_dimension(alias) == 768
    reg = FoundationToGeneRegressor(foundation_name=alias, n_genes=4, adapter_rank=4)
    assert reg.foundation_dim == 768


@pytest.mark.parametrize("alias", ["dinov2", "dinov2-base", "facebook/dinov2-base"])
def test_dinov2_routes_to_automodel_non_gated_and_cls_pools(monkeypatch, alias):
    from transformers.modeling_outputs import BaseModelOutputWithPooling

    monkeypatch.delenv("HF_TOKEN", raising=False)

    class FakeDinov2Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Parameter(torch.ones(1))

        def forward(self, pixel_values):
            bsz = pixel_values.size(0)
            hidden = torch.full((bsz, 257, 768), -7.5, dtype=pixel_values.dtype, device=pixel_values.device)
            hidden[:, 0, :] = 3.25
            pooler = torch.full((bsz, 1536), 99.0, dtype=pixel_values.dtype, device=pixel_values.device)
            return BaseModelOutputWithPooling(last_hidden_state=hidden, pooler_output=pooler)

    def fake_processor(images, return_tensors="pt"):
        return {"pixel_values": torch.zeros((len(images), 3, 224, 224), dtype=torch.float32)}

    proc_calls = []
    cfg_calls = []
    model_calls = []

    def fake_from_pretrained_proc(model_id):
        proc_calls.append(model_id)
        return fake_processor

    def fake_from_pretrained_cfg(model_id):
        cfg_calls.append(model_id)
        return SimpleNamespace(model_type="dinov2", hidden_size=768)

    def fake_from_pretrained_model(model_id):
        model_calls.append(model_id)
        return FakeDinov2Model()

    with patch("transformers.AutoImageProcessor.from_pretrained", side_effect=fake_from_pretrained_proc), \
         patch("transformers.AutoConfig.from_pretrained", side_effect=fake_from_pretrained_cfg), \
         patch("transformers.AutoModel.from_pretrained", side_effect=fake_from_pretrained_model), \
         patch("transformers.ViTModel.from_pretrained", side_effect=AssertionError("ViTModel must not be used for dinov2")), \
         patch("timm.create_model", side_effect=AssertionError("timm must not be called for dinov2")):
        extractor = load_foundation_extractor(alias, device="cpu")

    assert proc_calls == ["facebook/dinov2-base"]
    assert cfg_calls == ["facebook/dinov2-base"]
    assert model_calls == ["facebook/dinov2-base"]
    assert isinstance(extractor, FoundationFeatureExtractor)
    assert extractor.backend == "transformers"
    assert extractor.pooling == "cls"
    assert extractor.model_id == "facebook/dinov2-base"
    assert extractor.feature_dim == 768
    assert extractor.num_features == 768
    assert not extractor.model.training
    assert all(not p.requires_grad for p in extractor.model.parameters())

    imgs = [Image.new("RGB", (256, 256), (10, 20, 30)), Image.new("RGB", (256, 256), (40, 50, 60))]
    px = extractor.preprocess_pil(imgs)
    assert px.shape == (2, 3, 224, 224)
    with torch.no_grad():
        feats = extractor(px)
    assert feats.shape == (2, 768)
    assert torch.allclose(feats, torch.full((2, 768), 3.25))


def test_lora_adapter_identity_init_and_foundation_regressor():
    torch.manual_seed(0)
    adapter = LoRABottleneckAdapter(in_features=64, bottleneck_rank=8, alpha=0.1, dropout=0.0).eval()
    x = torch.randn(3, 10, 64, requires_grad=True)
    out = adapter(x)
    assert torch.allclose(out, x, atol=1e-6)

    out.sum().backward()
    assert adapter.up_proj.weight.grad is not None
    assert adapter.down_proj.weight.grad is not None

    reg = FoundationToGeneRegressor(foundation_name="virchow2", n_genes=12, adapter_rank=8)
    assert reg.foundation_dim == 2560
    bag = torch.randn(7, 2560)
    pred_1, attn_1 = reg(bag, return_attention=True)
    assert pred_1.shape == (1, 12)
    assert attn_1.shape == (7,)
    assert float(attn_1.sum()) == pytest.approx(1.0, abs=1e-5)

    batch_bags = torch.randn(2, 5, 2560)
    pred_b, attn_b = reg(batch_bags, return_attention=True)
    assert pred_b.shape == (2, 12)
    assert attn_b.shape == (2, 5)
    assert torch.allclose(attn_b.sum(dim=1), torch.ones(2), atol=1e-5)
