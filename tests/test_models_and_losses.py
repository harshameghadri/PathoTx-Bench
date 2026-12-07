#!/usr/bin/env python3
"""
Unit tests verifying mathematical correctness, numerical/AMP stability, multi-slide isolation,
and training hygiene across transformer models, spatial graph models, losses, and MILTrainer.
"""

import builtins
import importlib.util
import json
import os
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from models.loss_functions import (
    CellTypeRegularizedLoss,
    DifferentiablePearsonLoss,
    HybridMSEPearsonLoss,
)
from models.spatial_graph_models import (
    EdgeAwareSpatialTransformer,
    KNNGraphBuilder,
    PatchGCNRegressor,
    SpatialGraphConvLayer,
)
from models.transformer_models import (
    CrossModalTransformer,
    FoundationModelAdapter,
    HierarchicalTransformerBlock,
    M2OSTRegressor,
    MultiScaleFeatureExtractor,
)
import train_mil


# ---------------------------------------------------------------------------
# 1. Transformer Models Tests
# ---------------------------------------------------------------------------

def test_multiscale_extractor_attends_across_scales_per_patch_and_masks_padding():
    torch.manual_seed(0)
    extractor = MultiScaleFeatureExtractor(
        input_dim=64, hidden_dims=[40, 24, 16], num_heads=8
    )
    assert extractor.output_dim == 80
    assert extractor.common_dim >= 32
    assert extractor.common_dim % 8 == 0
    assert extractor.common_dim % extractor.num_heads == 0

    extractor.eval()
    x_a = torch.randn(1, 4, 64)
    x_b = x_a.clone()
    x_b[0, 0, :] += 100.0  # Mutate patch 0 only

    with torch.no_grad():
        out_a = extractor(x_a)
        out_b = extractor(x_b)

    assert out_a.shape == (1, 4, 80)
    # Cross-scale attention acts across scales per patch, so patches 1..3 must remain invariant
    assert not torch.allclose(out_a[0, 0], out_b[0, 0])
    assert torch.allclose(out_a[0, 1:], out_b[0, 1:], atol=1e-6)

    # Padding mask zeroes padded positions without disturbing real patches
    mask = torch.tensor([[False, False, True, True]])
    with torch.no_grad():
        out_masked = extractor(x_a, key_padding_mask=mask)
    assert torch.allclose(out_masked[0, :2], out_a[0, :2], atol=1e-6)
    assert torch.all(out_masked[0, 2:] == 0.0)

    # Check equal hidden_dims residual path and 1D/2D/3D shapes
    eq_ext = MultiScaleFeatureExtractor(input_dim=32, hidden_dims=[32, 32, 32], num_heads=8)
    assert eq_ext(torch.randn(32)).shape[-1] == 96
    assert eq_ext(torch.randn(5, 32)).shape == (5, 96)
    assert eq_ext(torch.randn(2, 5, 32)).shape == (2, 5, 96)


def test_hierarchical_transformer_block_slide_attention_gradients_and_context():
    torch.manual_seed(1)
    d_model = 64
    block = HierarchicalTransformerBlock(d_model=d_model, n_heads=4, d_ff=128, dropout=0.0)

    x = torch.randn(2, 6, d_model, requires_grad=True)
    ctx = torch.randn(2, 1, d_model, requires_grad=True)

    # Backwards-compatible default return
    out_compat = block(x, ctx)
    assert isinstance(out_compat, torch.Tensor)
    assert out_compat.shape == (2, 6, d_model)

    # return_context=True propagates updated slide_context and non-zero Q/K gradients
    out_x, out_ctx = block(x, ctx, return_context=True)
    assert out_x.shape == (2, 6, d_model)
    assert out_ctx.shape == (2, 1, d_model)

    loss = out_x.pow(2).sum() + out_ctx.pow(2).sum()
    loss.backward()

    in_proj_grad = block.slide_attention.in_proj_weight.grad
    assert in_proj_grad is not None
    # First 2 * d_model rows of MultiheadAttention.in_proj_weight are Q and K projections
    q_grad = in_proj_grad[:d_model]
    k_grad = in_proj_grad[d_model : 2 * d_model]
    v_grad = in_proj_grad[2 * d_model :]
    assert q_grad.abs().max().item() > 1e-6
    assert k_grad.abs().max().item() > 1e-6
    assert v_grad.abs().max().item() > 1e-6


def test_m2ost_regressor_strict_permutation_invariance_and_ckpt_branch():
    torch.manual_seed(2)
    model = M2OSTRegressor(input_dim=64, d_model=64, n_heads=4, n_layers=2, n_genes=12, dropout=0.0)
    assert hasattr(model, "residual_proj")
    assert hasattr(model, "gene_decoder")

    model.eval()
    bag = torch.randn(9, 64)
    perm = torch.randperm(9)

    with torch.no_grad():
        pred_1, attn_1 = model([bag])
        pred_2, attn_2 = model([bag[perm]])

    assert pred_1.shape == (1, 12)
    assert torch.allclose(pred_1, pred_2, atol=1e-5, rtol=1e-4)
    assert torch.allclose(attn_1[0][perm], attn_2[0], atol=1e-5, rtol=1e-4)

    # Also verify B > 8 checkpointed training path propagates gradients cleanly
    model.train()
    bags = [torch.randn(5 + (i % 3), 64) for i in range(10)]
    preds, _ = model(bags)
    assert preds.shape == (10, 12)
    preds.sum().backward()
    assert model.slide_context.grad is not None
    assert model.slide_context.grad.abs().max().item() > 0.0


def test_cross_modal_transformer_2d_batch_default_query_and_fp16():
    torch.manual_seed(3)
    cm = CrossModalTransformer(image_dim=64, genomic_dim=20, d_model=32, n_heads=4, n_layers=2)
    assert hasattr(cm, "default_query")
    assert not hasattr(cm, "default_prior")
    assert hasattr(cm, "residual_proj")
    assert hasattr(cm, "output_projection")

    # 2D batch (B, image_dim) with genomic_prior=None must NOT collapse batch into (1, genomic_dim)
    x_2d = torch.randn(5, 64)
    out_none = cm(x_2d, genomic_prior=None)
    assert out_none.shape == (5, 20)
    out_none.sum().backward()
    assert cm.default_query.grad is not None and cm.default_query.grad.abs().max().item() > 0

    # Actual genomic_prior uses genomic_projection
    cm.zero_grad()
    prior = torch.randn(5, 20)
    out_prior = cm(x_2d, genomic_prior=prior)
    assert out_prior.shape == (5, 20)
    out_prior.sum().backward()
    assert cm.genomic_projection.weight.grad is not None

    # FP16 safety with variable-length bags triggering key_padding_mask
    cm_half = CrossModalTransformer(image_dim=32, genomic_dim=10, d_model=32, n_heads=4, n_layers=1).half()
    bags_half = [torch.randn(3, 32, dtype=torch.float16), torch.randn(6, 32, dtype=torch.float16)]
    out_half = cm_half(bags_half)
    assert out_half.shape == (2, 10)
    assert torch.isfinite(out_half).all()


def test_foundation_model_adapter_fp16_variable_length_masking():
    torch.manual_seed(4)
    adapter = FoundationModelAdapter(foundation_dim=64, n_genes=16, adapter_rank=8).half()
    assert hasattr(adapter, "gene_head")
    assert hasattr(adapter, "residual_proj")

    bags = [torch.randn(2, 64, dtype=torch.float16), torch.randn(5, 64, dtype=torch.float16)]
    preds, attn = adapter(bags, return_attention=True)
    assert preds.shape == (2, 16)
    assert torch.isfinite(preds).all()
    assert len(attn) == 2
    assert attn[0].shape == (2,)
    assert attn[1].shape == (5,)
    assert abs(float(attn[0].float().sum()) - 1.0) < 1e-2
    assert abs(float(attn[1].float().sum()) - 1.0) < 1e-2


# ---------------------------------------------------------------------------
# 2. Spatial Graph Models Tests
# ---------------------------------------------------------------------------

def test_knn_graph_builder_slide_isolation_self_loop_and_normalized_sigma():
    # Slide 0 has 3 patches; Slide 1 has 1 isolated patch
    coords = torch.tensor(
        [
            [0.0, 0.0],
            [1.0, 0.0],
            [0.0, 1.0],
            [1.0, 1.0],  # Even if coordinates overlap/are near, slide_ids must isolate
        ],
        dtype=torch.float32,
    )
    slide_ids = torch.tensor([0, 0, 0, 1], dtype=torch.long)

    edge_index, edge_weights, rel_coords = KNNGraphBuilder.build_knn_graph(
        coords, k=8, slide_ids=slide_ids
    )
    assert torch.isfinite(edge_weights).all()
    assert torch.isfinite(rel_coords).all()

    src, tgt = edge_index[0], edge_index[1]
    # Zero cross-slide edges
    assert torch.all(slide_ids[src] == slide_ids[tgt])

    # Isolated node 3 must have self-loop (3, 3) with weight=1.0 and rel_coords=(0, 0)
    iso_mask = src == 3
    assert iso_mask.sum().item() == 1
    assert tgt[iso_mask].item() == 3
    assert torch.allclose(edge_weights[iso_mask], torch.ones((1, 1)))
    assert torch.allclose(rel_coords[iso_mask], torch.zeros((1, 2)))

    # Normalized coordinates (e.g. coords / 512.0 ~ 0.01 spacing) must not flatten Gaussian RBF to 1.0
    norm_coords = torch.tensor(
        [[0.0, 0.0], [0.01, 0.0], [0.5, 0.5], [1.0, 1.0]], dtype=torch.float32
    )
    _, norm_weights, _ = KNNGraphBuilder.build_knn_graph(norm_coords, k=3)
    assert norm_weights.min().item() < 0.85
    assert norm_weights.max().item() <= 1.0


def test_spatial_graph_conv_layer_per_source_softmax_and_fp16():
    torch.manual_seed(5)
    layer = SpatialGraphConvLayer(in_dim=16, out_dim=16, dropout=0.0)
    x = torch.randn(4, 16, requires_grad=True)
    edge_index = torch.tensor([[0, 0, 1, 2, 3], [1, 2, 0, 0, 3]], dtype=torch.long)
    edge_weights = torch.tensor([[0.9], [0.2], [0.9], [0.2], [1.0]], dtype=torch.float32)
    rel_coords = torch.randn(5, 2)

    out = layer(x, edge_index, edge_weights, rel_coords)
    assert out.shape == (4, 16)
    assert torch.isfinite(out).all()
    out.sum().backward()
    assert layer.attn_hidden.weight.grad is not None
    assert layer.attn_linear.weight.grad is not None

    # FP16 execution
    layer_half = SpatialGraphConvLayer(in_dim=16, out_dim=16, dropout=0.0).half()
    out_half = layer_half(
        x.detach().half(), edge_index, edge_weights.half(), rel_coords.half()
    )
    assert torch.isfinite(out_half).all()


def test_patch_gcn_regressor_single_and_batched_with_slide_ids():
    torch.manual_seed(6)
    model = PatchGCNRegressor(
        input_dim=32, hidden_dim=16, n_genes=10, n_layers=2, k_neighbors=4, dropout=0.0
    )
    assert hasattr(model, "gene_head")

    # Single slide with 1 isolated second slide
    feats_1 = torch.randn(6, 32)
    coords_1 = torch.rand(6, 2) * 5.0
    sids_1 = torch.tensor([0, 0, 0, 0, 0, 1], dtype=torch.long)
    pred_1, attn_1, repr_1 = model(
        feats_1, coords=coords_1, slide_ids=sids_1, return_attention=True, return_slide_repr=True
    )
    assert pred_1.shape == (1, 10)
    assert attn_1.shape == (6,)
    assert repr_1.shape == (1, 16)
    assert abs(float(attn_1.sum()) - 1.0) < 1e-5
    assert torch.isfinite(pred_1).all()

    # Batched B > 1
    feats_b = torch.randn(3, 8, 32)
    coords_b = torch.rand(3, 8, 2) * 5.0
    sids_b = torch.zeros(3, 8, dtype=torch.long)
    sids_b[:, 4:] = 1
    pred_b, attn_b, repr_b = model(
        feats_b, coords=coords_b, slide_ids=sids_b, return_attention=True, return_slide_repr=True
    )
    assert pred_b.shape == (3, 10)
    assert attn_b.shape == (3, 8)
    assert repr_b.shape == (3, 16)
    assert torch.allclose(attn_b.sum(dim=1), torch.ones(3), atol=1e-5)


def test_edge_aware_spatial_transformer_multi_slide_invariance_batch_and_attention():
    torch.manual_seed(7)
    model = EdgeAwareSpatialTransformer(
        input_dim=32, d_model=32, n_heads=4, n_layers=2, n_genes=10, dropout=0.1
    )
    assert hasattr(model, "attn_dropout")
    assert hasattr(model, "out_dropout")
    assert hasattr(model, "head")
    model.eval()

    # Capture spatial_bias_net input/output via forward hook to test exact intra-slide invariance
    captured_bias_inputs = []
    captured_bias_outputs = []

    def _hook(_mod, inp, out):
        captured_bias_inputs.append(inp[0].detach().clone())
        captured_bias_outputs.append(out.detach().clone())

    handle = model.spatial_bias_net.register_forward_hook(_hook)
    try:
        feats_s0 = torch.randn(6, 32)
        coords_s0 = torch.tensor(
            [[0.0, 0.0], [512.0, 0.0], [1024.0, 0.0], [0.0, 512.0], [512.0, 512.0], [1024.0, 512.0]]
        )
        with torch.no_grad():
            pred_s0, attn_s0 = model(feats_s0, coords=coords_s0, return_attention=True)

        assert pred_s0.shape == (1, 10)
        assert attn_s0.shape == (6,)
        assert torch.all(attn_s0 >= 0.0)
        assert torch.allclose(attn_s0.sum(), torch.tensor(1.0), atol=1e-5)

        # Add Slide 1 with +100,000 x-offset and completely different spacing/patch count
        feats_s1 = torch.randn(3, 32)
        coords_s1_100k = torch.tensor([[100000.0, 0.0], [104000.0, 0.0], [100000.0, 4000.0]])
        feats_multi = torch.cat([feats_s0, feats_s1], dim=0)
        coords_multi_100k = torch.cat([coords_s0, coords_s1_100k], dim=0)

        # Also test +500,000 x-offset
        coords_s1_500k = torch.tensor([[500000.0, 0.0], [504000.0, 0.0], [500000.0, 4000.0]])
        coords_multi_500k = torch.cat([coords_s0, coords_s1_500k], dim=0)

        with torch.no_grad():
            _ = model(feats_multi, coords=coords_multi_100k)  # slide_ids auto-inferred
            _ = model(feats_multi, coords=coords_multi_500k)  # slide_ids auto-inferred

        geom_s0 = captured_bias_inputs[0]       # (1, 6, 6, 3)
        geom_100k = captured_bias_inputs[1]     # (1, 9, 9, 3)
        geom_500k = captured_bias_inputs[2]     # (1, 9, 9, 3)
        bias_s0 = captured_bias_outputs[0]      # (1, 6, 6, n_heads)
        bias_100k = captured_bias_outputs[1]    # (1, 9, 9, n_heads)

        # Slide 0's normalized relative coordinates & spatial_bias must be 100% invariant
        assert torch.allclose(geom_100k[:, :6, :6, :], geom_s0, atol=1e-6)
        assert torch.allclose(geom_500k[:, :6, :6, :], geom_s0, atol=1e-6)
        assert torch.allclose(bias_100k[:, :6, :6, :], bias_s0, atol=1e-6)
        # Cross-slide geom_features must be strictly zero
        assert torch.all(geom_100k[:, :6, 6:, :] == 0.0)
        assert torch.all(geom_100k[:, 6:, :6, :] == 0.0)
    finally:
        handle.remove()

    # Batched B > 1 with return_attention=True
    feats_b = torch.randn(3, 5, 32)
    coords_b = torch.rand(3, 5, 2) * 2048.0
    preds_b, attn_b = model(feats_b, coords=coords_b, return_attention=True)
    assert preds_b.shape == (3, 10)
    assert attn_b.shape == (3, 5)
    assert torch.all(attn_b >= 0.0)
    assert torch.allclose(attn_b.sum(dim=1), torch.ones(3), atol=1e-5)

    # N=1 corner cases (B=1 and B>1) must still renormalize attention weights to 1.0
    with torch.no_grad():
        _, attn_n1_b1 = model(torch.randn(1, 1, 32), coords=torch.tensor([[[512.0, 512.0]]]), return_attention=True)
        _, attn_n1_b2 = model(torch.randn(2, 1, 32), coords=torch.tensor([[[0.0, 0.0]], [[1024.0, 1024.0]]]), return_attention=True)
    assert torch.allclose(attn_n1_b1.sum(), torch.tensor(1.0), atol=1e-5)
    assert torch.allclose(attn_n1_b2.sum(dim=1), torch.ones(2), atol=1e-5)

    # Single large continuous WSI spanning x = 0..169,728 in 512 px steps (no false split at x=100,000)
    xs_large = torch.arange(0.0, 170000.0, 512.0)
    coords_large = torch.stack([xs_large, torch.zeros_like(xs_large)], dim=-1)
    feats_large = torch.randn(len(xs_large), 32)
    with torch.no_grad():
        out_auto = model(feats_large, coords=coords_large, slide_ids=None)
        out_explicit = model(feats_large, coords=coords_large, slide_ids=torch.zeros(len(xs_large), dtype=torch.long))
    assert torch.allclose(out_auto, out_explicit, atol=1e-6)

    # FP16 (.half()) safety on both float16 coords (where diff**2 > 65504) and float32 169k coords
    model_fp16 = EdgeAwareSpatialTransformer(input_dim=32, d_model=32, n_heads=4, n_layers=2, n_genes=10).half().eval()
    coords_fp16 = torch.tensor([[0.0, 0.0], [512.0, 512.0], [60000.0, 40000.0]], dtype=torch.float16)
    coords_f32_large = torch.tensor([[0.0, 0.0], [512.0, 512.0], [169728.0, 81920.0]], dtype=torch.float32)
    feats_fp16 = torch.randn(3, 32, dtype=torch.float16)
    with torch.no_grad():
        preds_fp16, attn_fp16 = model_fp16(feats_fp16, coords=coords_fp16, slide_ids=torch.zeros(3, dtype=torch.long), return_attention=True)
        preds_f32c, attn_f32c = model_fp16(feats_fp16, coords=coords_f32_large, slide_ids=torch.zeros(3, dtype=torch.long), return_attention=True)
    assert torch.isfinite(preds_fp16).all() and torch.isfinite(attn_fp16).all()
    assert torch.isfinite(preds_f32c).all() and torch.isfinite(attn_f32c).all()
    assert torch.allclose(attn_fp16.float().sum(), torch.tensor(1.0), atol=1e-3)
    assert torch.allclose(attn_f32c.float().sum(), torch.tensor(1.0), atol=1e-3)

    # Gradient checkpointing compatibility (used in scripts/run_full_cohort_training.py)
    from torch.utils.checkpoint import checkpoint as grad_checkpoint

    model.train()
    f_ckpt = torch.randn(6, 32)
    c_ckpt = torch.rand(6, 2) * 2048.0
    out_ckpt = grad_checkpoint(model, f_ckpt, c_ckpt, use_reentrant=False)
    out_ckpt.sum().backward()
    assert model.head[-1].weight.grad is not None


# ---------------------------------------------------------------------------
# 3. Loss Functions Tests
# ---------------------------------------------------------------------------

def test_loss_functions_fp16_safety_and_singleton_batch_scaling():
    pearson = DifferentiablePearsonLoss()
    assert pearson.eps == pytest.approx(1e-6)

    # FP16 stability with small scale signals
    y_true = torch.tensor([[1.0, 2.0], [2.0, 1.0], [3.0, 0.0]], dtype=torch.float16)
    y_pred = torch.tensor([[1.0, 2.0], [2.0, 1.0], [3.0, 0.0]], dtype=torch.float16)
    loss_fp16 = pearson(y_pred, y_true)
    assert loss_fp16.dtype == torch.float32
    assert torch.isfinite(loss_fp16)
    assert loss_fp16.item() < 1e-3

    # Constant predictions in FP16 do not NaN
    y_const = torch.ones((3, 2), dtype=torch.float16)
    loss_const = pearson(y_const, y_true)
    assert torch.isfinite(loss_const)
    assert loss_const.item() == pytest.approx(1.0, abs=1e-4)

    # HybridMSEPearsonLoss singleton batch must scale MSE by lambda_mse (no 4x spike)
    hybrid = HybridMSEPearsonLoss(lambda_mse=0.25, lambda_corr=0.75)
    assert hybrid.pearson_loss.eps == pytest.approx(1e-6)

    yp_single = torch.tensor([[3.0, 1.0]])
    yt_single = torch.tensor([[1.0, 1.0]])
    expected_mse = 2.0  # ((3-1)^2 + (1-1)^2) / 2
    loss_single = hybrid(yp_single, yt_single)
    assert loss_single.item() == pytest.approx(0.25 * expected_mse, rel=1e-5)

    # CellTypeRegularizedLoss runs cleanly without cell fractions
    ct_loss = CellTypeRegularizedLoss()
    assert torch.isfinite(ct_loss(y_pred.float(), y_true.float()))


# ---------------------------------------------------------------------------
# 4. MILTrainer & train_mil.py Tests
# ---------------------------------------------------------------------------

def test_train_mil_optional_wandb_collapsed_metrics_and_checkpoints():
    # Verify MILTrainer initializes cleanly even when wandb is unavailable
    with patch.object(train_mil, "wandb", None):
        model = train_mil.MILRegressor(input_dim=16, hidden_dim=32, output_dim=4)
        with tempfile.TemporaryDirectory() as tmpdir:
            orig_cwd = os.getcwd()
            os.chdir(tmpdir)
            try:
                trainer = train_mil.MILTrainer(
                    model=model,
                    config={"logging": {"wandb": True}, "training": {"optimization": {"lr": 1e-3}}},
                    device=torch.device("cpu"),
                    run_id="unit_test_run",
                )
                assert trainer.use_wandb is False

                # Collapsed predictions (var == 0) must be recorded as 0.0, NOT dropped
                preds = np.array([
                    [1.0, 5.0, 2.0],
                    [2.0, 5.0, 4.0],
                    [3.0, 5.0, 6.0],
                    [4.0, 5.0, 8.0],
                ], dtype=np.float32)
                targets = np.array([
                    [1.0, 1.0, 1.0],
                    [2.0, 2.0, 2.0],
                    [3.0, 3.0, 3.0],
                    [4.0, 4.0, 4.0],
                ], dtype=np.float32)
                metrics = trainer.compute_correlation_metrics(preds, targets)
                assert metrics["n_genes_corr"] == 3
                assert metrics["median_pearson"] == pytest.approx(1.0, abs=1e-5)
                assert metrics["mean_pearson"] == pytest.approx(2.0 / 3.0, abs=1e-5)

                # save_checkpoint must only create *_best.pt and *_last.pt (no *_epoch_*.pt)
                trainer.save_checkpoint(epoch=0, val_loss=1.0, is_best=True)
                trainer.save_checkpoint(epoch=1, val_loss=0.8, is_best=True)
                trainer.save_checkpoint(epoch=2, val_loss=0.9, is_best=False)

                ckpt_files = sorted(os.listdir(trainer.checkpoint_dir))
                assert ckpt_files == ["unit_test_run_best.pt", "unit_test_run_last.pt"]
            finally:
                os.chdir(orig_cwd)

    # Also verify train_mil module itself can be imported in isolation when `import wandb` raises ImportError
    real_import = builtins.__import__

    def _mock_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "wandb":
            raise ImportError("No module named 'wandb'")
        return real_import(name, globals, locals, fromlist, level)

    spec = importlib.util.spec_from_file_location(
        "_train_mil_no_wandb", str(SRC_DIR / "train_mil.py")
    )
    isolated_mod = importlib.util.module_from_spec(spec)
    with patch("builtins.__import__", side_effect=_mock_import):
        spec.loader.exec_module(isolated_mod)
        assert isolated_mod.wandb is None


def test_train_mil_main_fails_fast_on_missing_expression_data():
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        splits_dir = tmp_path / "splits"
        data_dir = tmp_path / "data"
        expr_dir = tmp_path / "missing_expr"
        feat_dir = data_dir / "features"
        splits_dir.mkdir(parents=True)
        feat_dir.mkdir(parents=True)

        (splits_dir / "train_patients.json").write_text(json.dumps(["TCGA-00-0001"]))
        (splits_dir / "val_patients.json").write_text(json.dumps(["TCGA-00-0002"]))
        pd.DataFrame({
            "standard_barcode": ["TCGA-00-0001", "TCGA-00-0002"],
            "slide_id": ["s1", "s2"],
        }).to_csv(data_dir / "paired_samples.csv", index=False)

        cfg_path = tmp_path / "config.yaml"
        cfg_path.write_text(yaml.safe_dump({
            "expression": {"expr_dir": str(expr_dir), "filter_top_genes": 10},
            "data": {"features_dir": str(feat_dir)},
            "training": {"seed": 42, "model": {"fdim": 16, "hidden": 32, "out_dim": 10}},
        }))

        orig_cwd = os.getcwd()
        os.chdir(tmp_path)
        try:
            with patch.object(
                sys,
                "argv",
                [
                    "train_mil.py",
                    "--config",
                    str(cfg_path),
                    "--device",
                    "cpu",
                    "--split-dir",
                    str(splits_dir),
                    "--run-id",
                    "fail_fast_test",
                ],
            ):
                rc = train_mil.main()
            assert rc == 1
        finally:
            os.chdir(orig_cwd)
