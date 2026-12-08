#!/usr/bin/env python3
"""
Cohort v3 Biological Hypothesis Validation, MSigDB Hallmark Enrichment,
and Real WSI Patch Attention & Gene-Specific Input*Grad Heatmap Generation.

Reads outputs from `results/full_cohort_v3/`:
  - `test_predictions.npz`
  - `*_gene_evaluations.csv`
  - `final_benchmark_report.json`
  - `checkpoints/<model>.pt`

Writes:
  - `results/full_cohort_v3/hypothesis_validation/hypothesis_summary.json`
  - `results/full_cohort_v3/hypothesis_validation/hallmark_enrichment.csv`
  - `results/full_cohort_v3/attention_heatmaps/*.png`
  - `results/full_cohort_v3/attention_heatmaps/attention_metadata.json`
"""

import argparse
import gc
import inspect
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import openslide
import pandas as pd
import torch
from scipy.ndimage import binary_closing, binary_fill_holes, binary_opening, gaussian_filter
from scipy.spatial import cKDTree

# Ensure project root and src/ are importable
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from src.hypothesis_test import GENE_CORRELATES, HypothesisTester
from src.models.spatial_graph_models import EdgeAwareSpatialTransformer, PatchGCNRegressor
from src.models.transformer_models import FoundationModelAdapter
from src.train_mil import MILRegressor


SHOWCASE_ATTRIBUTION_GENES = ("CD8A", "COL1A1", "MKI67")


KEY_BIOLOGICAL_GENES = [
    "CD8A", "CD3D", "CD3E", "PTPRC", "CD68", "CD163", "IGKC",
    "MKI67", "PCNA", "TOP2A",
    "COL1A1", "ACTA2", "FAP", "VIM",
    "VEGFA", "CD34", "PECAM1",
    "TP53", "BAX", "BCL2",
    "PDCD1", "CTLA4", "CD274",
]


def setup_logging() -> logging.Logger:
    """Configure script logger."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - [%(levelname)s] - %(message)s",
    )
    return logging.getLogger("PathoTx-BiologyHeatmaps")


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    """Write JSON payload atomically via a temporary sibling file and os.replace."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_name(f".{target.name}.tmp.{os.getpid()}")
    tmp_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_path, target)


def _parse_positive_float(raw_val: Any) -> Optional[float]:
    """Parse a finite positive float from HDF5 attribute/metadata, else None."""
    if raw_val is None:
        return None
    try:
        val = float(raw_val)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(val) or val <= 0.0:
        return None
    return val


def resolve_slide_level0_tile_geometry(
    h5_attrs: Mapping[str, Any],
    tile_size: int = 512,
) -> Dict[str, Any]:
    """
    Resolve true Level-0 patch box size (`tile_size_level0`), `target_mpp`, and `mpp_x`
    from HDF5 slide attributes:
      1. Explicit `read_size` attribute if finite > 0.
      2. Else `round(base_tile_size * target_mpp / mpp_x)` when `target_mpp` and `mpp_x` exist (> 0).
      3. Else fallback to `base_tile_size` (`tile_size` attr if present, else `tile_size`).
    """
    attr_tile = _parse_positive_float(h5_attrs.get("tile_size"))
    base_tile = max(1, int(round(attr_tile))) if attr_tile is not None else max(1, int(tile_size))
    mpp_x = _parse_positive_float(h5_attrs.get("mpp_x"))
    target_mpp = _parse_positive_float(h5_attrs.get("target_mpp"))
    read_size = _parse_positive_float(h5_attrs.get("read_size"))

    if read_size is not None:
        tile_size_level0 = max(1, int(round(read_size)))
    elif target_mpp is not None and mpp_x is not None:
        tile_size_level0 = max(1, int(round(float(base_tile) * target_mpp / mpp_x)))
    else:
        tile_size_level0 = base_tile

    return {
        "tile_size_level0": int(tile_size_level0),
        "target_mpp": float(target_mpp) if target_mpp is not None else None,
        "mpp_x": float(mpp_x) if mpp_x is not None else None,
    }


def run_biological_validation(results_dir: Path, logger: logging.Logger) -> Dict[str, Any]:
    """Run Hypotheses A-E + Checkpoint validation and Hallmark pathway enrichment across Cohort v2."""
    hyp_out_dir = results_dir / "hypothesis_validation"
    hyp_out_dir.mkdir(parents=True, exist_ok=True)

    tester = HypothesisTester(str(results_dir))
    report_path = results_dir / "final_benchmark_report.json"
    report_data = json.loads(report_path.read_text()) if report_path.exists() else {}

    # Rank available models by median Pearson r
    model_medians: Dict[str, float] = {}
    for model_name in tester.available_models:
        panel_df = tester.get_panel_evaluations(model_name)
        model_medians[model_name] = float(panel_df["pearson_r"].median())

    non_baseline = {k: v for k, v in model_medians.items() if k != "mean_predictor"}
    best_model = max(non_baseline, key=non_baseline.get) if non_baseline else tester.available_models[0]

    deep_candidates = [
        m for m in non_baseline
        if m in {
            "foundation_lora_adapter",
            "gated_attention_mil",
            "cross_modal_transformer",
            "m2ost_transformer",
            "edge_aware_transformer",
            "patch_gcn_network",
        }
    ]
    best_deep_model = max(deep_candidates, key=lambda m: non_baseline[m]) if deep_candidates else best_model

    logger.info("Best overall model: %s (median r=%.4f)", best_model, model_medians[best_model])
    logger.info("Best deep model: %s (median r=%.4f)", best_deep_model, model_medians[best_deep_model])

    # Run full validation across all models
    per_model_hypotheses: Dict[str, Dict[str, Any]] = {}
    per_model_hallmark: Dict[str, List[Dict[str, Any]]] = {}
    per_model_top_bottom: Dict[str, Dict[str, Any]] = {}

    for model_name in tester.available_models:
        tester.select_model(model_name)
        per_model_hypotheses[model_name] = tester.test_all_hypotheses()
        hallmark_df = tester.compute_hallmark_enrichment(alpha=0.05)
        hallmark_df["model"] = model_name
        per_model_hallmark[model_name] = hallmark_df.to_dict(orient="records")
        per_model_top_bottom[model_name] = tester.get_top_bottom_protein_coding_genes(n=10)

    # Switch back to best overall model for primary artifacts
    tester.select_model(best_model)
    best_hypotheses = per_model_hypotheses[best_model]
    best_hallmark_df = pd.DataFrame(per_model_hallmark[best_model])
    best_top_bottom = per_model_top_bottom[best_model]

    # Save primary Hallmark CSV
    hallmark_csv_path = hyp_out_dir / "hallmark_enrichment.csv"
    best_hallmark_df.to_csv(hallmark_csv_path, index=False)
    logger.info("Saved Hallmark pathway enrichment CSV to %s", hallmark_csv_path)

    # Generate detailed markdown reports & figures for Hypotheses A-E + Checkpoint on best model
    for hyp_key, hyp_res in best_hypotheses.items():
        tester.create_hypothesis_visualization(hyp_res, str(hyp_out_dir))
        tester.generate_hypothesis_report(hyp_res, str(hyp_out_dir))

    # Build flat signature gene lookup across best_model + all models
    signature_genes: Dict[str, Dict[str, Any]] = {}
    for hyp_key, hyp_res in best_hypotheses.items():
        for g_res in hyp_res.get("gene_results", []):
            sym = g_res["gene_name"]
            meta = GENE_CORRELATES.get(sym.upper(), {})
            signature_genes[sym] = {
                "gene": sym,
                "gene_id": g_res["gene_id"],
                "gene_type": g_res.get("gene_type", ""),
                "hypothesis": hyp_key,
                "domain": meta.get("domain", hyp_res["hypothesis_description"]),
                "correlate": meta.get("correlate", hyp_res["rationale"]),
                "is_checkpoint": hyp_key == "Checkpoint",
                "pearson_r": g_res["pearson_r"],
                "pearson_p": g_res["pearson_p"],
                "pearson_q": g_res["pearson_q"],
                "spearman_rho": g_res["spearman_rho"],
                "spearman_p": g_res["spearman_p"],
                "spearman_q": g_res["spearman_q"],
                "mse": g_res["mse"],
                "mae": g_res["mae"],
                "significant_fdr": g_res["significant_fdr"],
                "spearman_significant_fdr": g_res.get("spearman_significant_fdr", g_res["significant_fdr"]),
                "pearson_significant_fdr": g_res.get("pearson_significant_fdr", False),
                "n_samples": g_res["n_samples"],
            }

    domain_validation_summary = {
        hk: {
            "domain": hv.get("hypothesis_description", ""),
            "overall_test_method": hv.get("overall_test_method", "composite_signature_pearson_greater"),
            "overall_p_value": hv.get("overall_p_value"),
            "composite_pearson_r": hv.get("composite_pearson_r"),
            "composite_spearman_rho": hv.get("composite_spearman_rho"),
            "n_significant_fdr": hv.get("n_significant_fdr"),
            "n_significant_within_fdr": hv.get("n_significant_within_fdr"),
            "n_genes": hv.get("n_genes"),
            "overall_significant": hv.get("overall_significant"),
        }
        for hk, hv in best_hypotheses.items()
    }

    summary_payload: Dict[str, Any] = {
        "best_model": best_model,
        "best_deep_model": best_deep_model,
        "n_test_patients": int(tester.targets.shape[0]),
        "n_genes_evaluated": int(tester.targets.shape[1]),
        "fdr_test_sidedness": "one_sided_greater",
        "model_median_pearson_r": model_medians,
        "domain_validation_summary": domain_validation_summary,
        "hypotheses": best_hypotheses,
        "deep_hypotheses": per_model_hypotheses.get(best_deep_model, {}),
        "signature_genes": signature_genes,
        "hallmark_enrichment": per_model_hallmark[best_model],
        "top_bottom_genes": best_top_bottom,
        "per_model_hypotheses": per_model_hypotheses,
        "per_model_hallmark": per_model_hallmark,
        "per_model_top_bottom": per_model_top_bottom,
        "cohort_metadata": {
            "n_patients_cohort": report_data.get("n_patients_cohort"),
            "feature_backbone": report_data.get("feature_backbone"),
        },
    }

    summary_json_path = hyp_out_dir / "hypothesis_summary.json"
    _atomic_write_json(summary_json_path, summary_payload)
    logger.info("Saved hypothesis validation summary JSON to %s", summary_json_path)

    return summary_payload


def _extract_state_dict(ckpt: Dict[str, Any]) -> Dict[str, torch.Tensor]:
    """Extract model state_dict cleanly from a checkpoint dict."""
    if isinstance(ckpt, dict):
        if "model_state_dict" in ckpt:
            return ckpt["model_state_dict"]
        if "state_dict" in ckpt:
            return ckpt["state_dict"]
    return ckpt


def _load_attention_checkpoint(
    ckpt_path: Path, model_name: str, device: torch.device
) -> Optional[Tuple[torch.nn.Module, Optional[np.ndarray], Optional[np.ndarray], Dict[str, Any]]]:
    """Load an attention-capable PyTorch checkpoint along with saved feat_mean/feat_std."""
    if not ckpt_path.exists():
        return None

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    state_dict = _extract_state_dict(ckpt)
    raw_cfg = ckpt.get("model_config", {}) if isinstance(ckpt, dict) else {}
    model_cfg = raw_cfg.get("kwargs", raw_cfg) if isinstance(raw_cfg, dict) else {}

    feat_mean = ckpt.get("feat_mean") if isinstance(ckpt, dict) else None
    feat_std = ckpt.get("feat_std") if isinstance(ckpt, dict) else None
    if feat_mean is not None:
        feat_mean = np.asarray(feat_mean.cpu().numpy() if torch.is_tensor(feat_mean) else feat_mean, dtype=np.float32)
    if feat_std is not None:
        feat_std = np.asarray(feat_std.cpu().numpy() if torch.is_tensor(feat_std) else feat_std, dtype=np.float32)

    if model_name == "gated_attention_mil":
        # Infer dimensions from state_dict if model_config missing
        if "input_norm.weight" in state_dict:
            in_dim = int(state_dict["input_norm.weight"].shape[0])
        elif "attention_pooling.gating.0.weight" in state_dict:
            in_dim = int(state_dict["attention_pooling.gating.0.weight"].shape[1])
        else:
            in_dim = int(model_cfg.get("input_dim", 2048))

        if "regressor.0.weight" in state_dict:
            hid_dim = int(state_dict["regressor.0.weight"].shape[0])
        else:
            hid_dim = int(model_cfg.get("hidden_dim", 512))

        if "residual_proj.weight" in state_dict:
            out_dim = int(state_dict["residual_proj.weight"].shape[0])
        elif "residual_skip.weight" in state_dict:
            out_dim = int(state_dict["residual_skip.weight"].shape[0])
        else:
            reg_weights = [k for k in state_dict if k.startswith("regressor.") and k.endswith(".weight")]
            if reg_weights:
                last_reg = sorted(reg_weights, key=lambda s: int(s.split(".")[1]))[-1]
                out_dim = int(state_dict[last_reg].shape[0])
            else:
                out_dim = int(model_cfg.get("output_dim", 1000))

        model = MILRegressor(
            input_dim=int(model_cfg.get("input_dim", in_dim)),
            hidden_dim=int(model_cfg.get("hidden_dim", hid_dim)),
            output_dim=int(model_cfg.get("output_dim", out_dim)),
            dropout=float(model_cfg.get("dropout", 0.5)),
        )
    elif model_name == "foundation_lora_adapter":
        in_dim = int(state_dict["adapter_down.weight"].shape[1]) if "adapter_down.weight" in state_dict else int(model_cfg.get("foundation_dim", 2048))
        rank = int(state_dict["adapter_down.weight"].shape[0]) if "adapter_down.weight" in state_dict else int(model_cfg.get("adapter_rank", 32))
        if "residual_proj.weight" in state_dict:
            out_dim = int(state_dict["residual_proj.weight"].shape[0])
        elif "gene_head.4.weight" in state_dict:
            out_dim = int(state_dict["gene_head.4.weight"].shape[0])
        else:
            out_dim = int(model_cfg.get("n_genes", 1000))

        model = FoundationModelAdapter(
            foundation_dim=int(model_cfg.get("foundation_dim", in_dim)),
            n_genes=int(model_cfg.get("n_genes", out_dim)),
            adapter_rank=int(model_cfg.get("adapter_rank", rank)),
            dropout=float(model_cfg.get("dropout", 0.1)),
        )
    elif model_name == "patch_gcn_network":
        in_dim = int(state_dict["input_proj.0.weight"].shape[1]) if "input_proj.0.weight" in state_dict else int(model_cfg.get("input_dim", 2048))
        hid_dim = int(state_dict["input_proj.0.weight"].shape[0]) if "input_proj.0.weight" in state_dict else int(model_cfg.get("hidden_dim", 256))
        out_dim = int(state_dict["gene_head.6.weight"].shape[0]) if "gene_head.6.weight" in state_dict else int(model_cfg.get("n_genes", 1000))
        model = PatchGCNRegressor(
            input_dim=int(model_cfg.get("input_dim", in_dim)),
            hidden_dim=int(model_cfg.get("hidden_dim", hid_dim)),
            n_genes=int(model_cfg.get("n_genes", out_dim)),
            n_layers=int(model_cfg.get("n_layers", 3)),
            k_neighbors=int(model_cfg.get("k_neighbors", 8)),
            dropout=float(model_cfg.get("dropout", 0.2)),
        )
    elif model_name == "edge_aware_transformer":
        in_dim = int(state_dict["input_proj.0.weight"].shape[1]) if "input_proj.0.weight" in state_dict else int(model_cfg.get("input_dim", 2048))
        d_model = int(state_dict["input_proj.0.weight"].shape[0]) if "input_proj.0.weight" in state_dict else int(model_cfg.get("d_model", 256))
        n_heads = int(state_dict["spatial_bias_net.2.weight"].shape[0]) if "spatial_bias_net.2.weight" in state_dict else int(model_cfg.get("n_heads", 8))
        layer_indices = {
            int(k.split(".")[1])
            for k in state_dict
            if k.startswith("layers.") and len(k.split(".")) > 2 and k.split(".")[1].isdigit()
        }
        n_layers = len(layer_indices) if layer_indices else int(model_cfg.get("n_layers", 3))
        head_weights = [k for k in state_dict if k.startswith("head.") and k.endswith(".weight")]
        if head_weights:
            last_head = sorted(head_weights, key=lambda s: int(s.split(".")[1]))[-1]
            out_dim = int(state_dict[last_head].shape[0])
        else:
            out_dim = int(model_cfg.get("n_genes", 1000))
        model = EdgeAwareSpatialTransformer(
            input_dim=int(model_cfg.get("input_dim", in_dim)),
            d_model=int(model_cfg.get("d_model", d_model)),
            n_heads=int(model_cfg.get("n_heads", n_heads)),
            n_layers=int(model_cfg.get("n_layers", n_layers)),
            n_genes=int(model_cfg.get("n_genes", out_dim)),
            dropout=float(model_cfg.get("dropout", 0.15)),
        )
    else:
        return None

    model.load_state_dict(state_dict, strict=True)
    model = model.to(device).eval()
    return model, feat_mean, feat_std, (ckpt if isinstance(ckpt, dict) else {})


def _standardize_features_np(
    feats_np: np.ndarray,
    feat_mean: Optional[np.ndarray],
    feat_std: Optional[np.ndarray],
) -> np.ndarray:
    """Apply zero-leakage train-only patch normalization."""
    x = feats_np.astype(np.float32)
    if feat_mean is not None and feat_std is not None:
        mean_arr = feat_mean.reshape(1, -1)
        std_arr = np.maximum(feat_std.reshape(1, -1), 1e-6)
        x = (x - mean_arr) / std_arr
    return x


def _infer_slide_with_attention(
    model: torch.nn.Module,
    model_name: str,
    feats_np: np.ndarray,
    coords_np: np.ndarray,
    feat_mean: Optional[np.ndarray],
    feat_std: Optional[np.ndarray],
    device: torch.device,
    tile_size: int = 512,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Run standardized bag forward pass and extract per-patch attention weights + gene predictions."""
    x = _standardize_features_np(feats_np, feat_mean, feat_std)
    feats_t = torch.tensor(x, dtype=torch.float32, device=device)
    coords_t = torch.tensor(coords_np.astype(np.float32), dtype=torch.float32, device=device)
    slide_ids_t = torch.zeros(feats_t.size(0), dtype=torch.long, device=device)

    with torch.no_grad():
        if model_name == "gated_attention_mil":
            preds, attn_list = model([feats_t])
            attn = attn_list[0] if isinstance(attn_list, (list, tuple)) else attn_list
        elif model_name == "foundation_lora_adapter":
            sig = inspect.signature(model.forward)
            if "return_attention" not in sig.parameters:
                return None
            out = model(feats_t.unsqueeze(0), return_attention=True)
            if not isinstance(out, tuple) or len(out) < 2 or out[1] is None:
                return None
            preds, attn = out[0], out[1]
        elif model_name == "patch_gcn_network":
            norm_coords_t = coords_t / float(max(tile_size, 1))
            preds, attn = model(feats_t, coords=norm_coords_t, slide_ids=slide_ids_t, return_attention=True)
        elif model_name == "edge_aware_transformer":
            preds, attn = model(feats_t, coords=coords_t, slide_ids=slide_ids_t, return_attention=True)
        else:
            return None

    preds_np = preds.squeeze(0).detach().cpu().numpy().astype(float)
    attn_np = attn.reshape(-1).detach().cpu().numpy().astype(float)
    # Ensure non-negative normalized probability distribution
    attn_np = np.maximum(attn_np, 0.0)
    attn_sum = attn_np.sum()
    if attn_sum > 0:
        attn_np = attn_np / attn_sum
    return preds_np, attn_np


def _compute_gene_specific_attribution(
    model: torch.nn.Module,
    model_name: str,
    feats_t: torch.Tensor,
    coords_t: Optional[torch.Tensor],
    slide_ids_t: Optional[torch.Tensor],
    gene_idx: int,
    tile_size: int = 512,
) -> Optional[np.ndarray]:
    """
    Compute per-patch positive Input*Grad attribution for a single target gene index,
    falling back to |Grad| if all ReLU(Input*Grad) <= 0, normalized to sum to 1.0.
    """
    if feats_t.numel() == 0:
        return None

    model.eval()
    model.zero_grad(set_to_none=True)
    model_device = next(model.parameters()).device

    feats_in = feats_t.clone().detach().to(device=model_device, dtype=torch.float32).requires_grad_(True)
    coords_dev = coords_t.to(device=model_device, dtype=torch.float32) if coords_t is not None else None
    slide_ids_dev = slide_ids_t.to(device=model_device, dtype=torch.long) if slide_ids_t is not None else None

    if model_name == "edge_aware_transformer":
        preds = model(feats_in, coords=coords_dev, slide_ids=slide_ids_dev, return_attention=False)
    elif model_name == "patch_gcn_network":
        norm_coords = coords_dev / float(max(tile_size, 1)) if coords_dev is not None else None
        preds = model(feats_in, coords=norm_coords, slide_ids=slide_ids_dev, return_attention=False)
    elif model_name == "gated_attention_mil":
        preds, _ = model([feats_in])
    elif model_name == "foundation_lora_adapter":
        out = model(feats_in.unsqueeze(0), return_attention=False)
        preds = out[0] if isinstance(out, tuple) else out
    else:
        return None

    if isinstance(preds, tuple):
        preds = preds[0]
    if preds.dim() == 1:
        preds = preds.unsqueeze(0)
    if gene_idx < 0 or gene_idx >= preds.size(-1):
        return None

    target_scalar = preds[0, int(gene_idx)]
    target_scalar.backward()

    grad = feats_in.grad
    if grad is None:
        model.zero_grad(set_to_none=True)
        return None

    attr = (feats_in.detach() * grad.detach()).sum(dim=-1).relu()
    if float(attr.sum().item()) <= 1e-12:
        attr = grad.detach().abs().sum(dim=-1)

    attr_np = np.maximum(attr.reshape(-1).cpu().numpy().astype(np.float64), 0.0)
    total = float(attr_np.sum())
    if total > 0.0:
        attr_np = attr_np / total
    else:
        attr_np = np.full(len(attr_np), 1.0 / max(1, len(attr_np)), dtype=np.float64)

    model.zero_grad(set_to_none=True)
    return attr_np


def _select_representative_test_slides(
    test_npz: Dict[str, np.ndarray],
    mappings_dir: Path,
    wsi_dir: Path,
    features_dir: Path,
    n_slides: int,
    logger: logging.Logger,
    tile_size: int = 512,
) -> List[Dict[str, Any]]:
    """Select diverse representative test-set Primary Tumor diagnostic slides with valid .svs and .h5 files."""
    patients = test_npz["patients"].astype(str).tolist()
    targets = np.asarray(test_npz["targets"], dtype=float)
    gene_names = test_npz["gene_names"].astype(str).tolist() if "gene_names" in test_npz else []
    slide_stems_npz = test_npz["slide_stems"].astype(str).tolist() if "slide_stems" in test_npz else []
    all_slides_npz = test_npz["patient_all_slides"].astype(str).tolist() if "patient_all_slides" in test_npz else []

    gene_to_idx = {str(g).upper(): i for i, g in enumerate(gene_names)}

    paired_csv = mappings_dir / "paired_samples_full_cohort.csv"
    paired_df = pd.read_csv(paired_csv)
    if "sample_type_wsi" in paired_df.columns and "sample_type_rna" in paired_df.columns:
        paired_df = paired_df[paired_df["sample_type_wsi"] == paired_df["sample_type_rna"]]

    # Build map patient -> best diagnostic slide (.svs + .h5)
    patient_to_slide: Dict[str, Dict[str, Any]] = {}
    for idx, p in enumerate(patients):
        candidates: List[str] = []
        if idx < len(slide_stems_npz) and slide_stems_npz[idx]:
            # slide_stems in npz might be comma/semicolon-joined if multi-slide
            for part in str(slide_stems_npz[idx]).replace(";", ",").split(","):
                part_clean = Path(part.strip()).stem
                if part_clean:
                    candidates.append(part_clean)

        sub_df = paired_df[paired_df["patient_barcode"] == p]
        # Prefer Primary Tumor slides first
        if "sample_type_wsi" in sub_df.columns:
            sub_df = sub_df.sort_values(
                by="sample_type_wsi",
                key=lambda s: (s != "Primary Tumor").astype(int),
            )
        for wsi_fname in sub_df["wsi_filename"].astype(str):
            stem = Path(wsi_fname).stem
            if stem not in candidates:
                candidates.append(stem)

        patient_slide_count = len(
            [s for s in str(all_slides_npz[idx]).split(";") if s.strip()]
        ) if idx < len(all_slides_npz) and all_slides_npz[idx] else max(1, len(sub_df["wsi_filename"].unique()))

        best_candidate = None
        best_n_patches = -1
        for stem in candidates:
            svs_path = wsi_dir / f"{stem}.svs"
            h5_path = features_dir / f"{stem}.h5"
            if not h5_path.exists() and (features_dir / "slide_features").is_dir():
                h5_path = features_dir / "slide_features" / f"{stem}.h5"
            if not (svs_path.exists() and h5_path.exists()):
                continue
            try:
                with h5py.File(h5_path, "r") as hf:
                    n_p = int(hf["features"].shape[0])
                    has_coords = "coordinates" in hf or "coords" in hf
                    geom = resolve_slide_level0_tile_geometry(hf.attrs, tile_size=tile_size)
                if not has_coords or n_p < 50:
                    continue
                if n_p > best_n_patches:
                    best_n_patches = n_p
                    best_candidate = {
                        "patient_barcode": p,
                        "patient_idx": idx,
                        "slide_id": stem,
                        "svs_path": str(svs_path),
                        "h5_path": str(h5_path),
                        "n_patches": n_p,
                        "patient_slide_count": int(patient_slide_count),
                        "tile_size_level0": geom["tile_size_level0"],
                        "target_mpp": geom["target_mpp"],
                        "mpp_x": geom["mpp_x"],
                    }
            except Exception:
                continue

        if best_candidate is not None:
            patient_to_slide[p] = best_candidate

    eligible = list(patient_to_slide.values())
    if not eligible:
        logger.warning("No eligible test slides with both .svs and .h5 found.")
        return []

    # Filter to well-populated diagnostic slides (>= 300 patches if available)
    dense_eligible = [s for s in eligible if s["n_patches"] >= 300]
    pool = dense_eligible if len(dense_eligible) >= n_slides else eligible

    selected: List[Dict[str, Any]] = []
    used_patients = set()

    def _pick_by_gene(gene_sym: str, highest: bool = True, rationale: str = "") -> None:
        if len(selected) >= n_slides:
            return
        g_idx = gene_to_idx.get(gene_sym.upper())
        if g_idx is None:
            return
        remaining = [s for s in pool if s["patient_barcode"] not in used_patients]
        if not remaining:
            return
        chosen = sorted(
            remaining,
            key=lambda s: float(targets[s["patient_idx"], g_idx]),
            reverse=highest,
        )[0]
        chosen["selection_rationale"] = rationale
        selected.append(chosen)
        used_patients.add(chosen["patient_barcode"])

    _pick_by_gene("CD8A", highest=True, rationale="High CD8A (Immune-Infiltrated / TIL-Rich)")
    _pick_by_gene("MKI67", highest=True, rationale="High MKI67 (Proliferative Invasive Front)")
    _pick_by_gene("COL1A1", highest=True, rationale="High COL1A1 (Desmoplastic Fibrotic Stroma)")
    _pick_by_gene("IGKC", highest=True, rationale="High IGKC (Plasma Cell / TLS Aggregate)")
    _pick_by_gene("CD8A", highest=False, rationale="Low CD8A (Immune-Excluded Contrast)")

    # Fill any remaining slots deterministically by patch count
    for s in sorted(pool, key=lambda x: x["n_patches"], reverse=True):
        if len(selected) >= n_slides:
            break
        if s["patient_barcode"] not in used_patients:
            s["selection_rationale"] = "High-Coverage Diagnostic Test Slide"
            selected.append(s)
            used_patients.add(s["patient_barcode"])

    return selected[:n_slides]


def compute_adaptive_heatmap_surface(
    thumb_np: np.ndarray,
    coords_np: np.ndarray,
    attn_weights: np.ndarray,
    w0: int,
    h0: int,
    tile_size: int,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    """Compute a smooth, gap-free spatial attention surface and true H&E tissue contour mask."""
    thumb_h, thumb_w = thumb_np.shape[:2]
    coords = np.asarray(coords_np, dtype=np.float64)
    weights = np.asarray(attn_weights, dtype=np.float64)

    if len(coords) == 0 or len(weights) == 0 or w0 <= 0 or h0 <= 0:
        empty_f = np.zeros((thumb_h, thumb_w), dtype=np.float64)
        empty_b = np.zeros((thumb_h, thumb_w), dtype=bool)
        return empty_f, empty_b, {
            "p2": 0.0,
            "p99_5": 0.0,
            "p99": 0.0,
            "max": 0.0,
            "sigma": 2.0,
            "nn_dist": 0.0,
            "tile_px": 0.0,
            "valid_fraction": 0.0,
        }

    scale_x = thumb_w / float(w0)
    scale_y = thumb_h / float(h0)
    tile_px = max(float(tile_size) * scale_x, float(tile_size) * scale_y)

    centers_x = (coords[:, 0] + float(tile_size) * 0.5) * scale_x
    centers_y = (coords[:, 1] + float(tile_size) * 0.5) * scale_y
    centers = np.column_stack([centers_x, centers_y])

    if len(centers) >= 2:
        tree = cKDTree(centers)
        dists, _ = tree.query(centers, k=2)
        pos_dists = dists[:, 1]
        pos_dists = pos_dists[np.isfinite(pos_dists) & (pos_dists > 0.0)]
        nn_dist = float(np.median(pos_dists)) if len(pos_dists) > 0 else float(tile_px)
    else:
        nn_dist = float(tile_px)

    sigma = max(2.0, 0.45 * tile_px, 0.90 * nn_dist)

    attn_accum = np.zeros((thumb_h, thumb_w), dtype=np.float64)
    count_accum = np.zeros((thumb_h, thumb_w), dtype=np.float64)
    for (x, y), weight in zip(coords, weights):
        px1 = max(0, int(round(float(x) * scale_x)))
        py1 = max(0, int(round(float(y) * scale_y)))
        px2 = min(thumb_w, max(px1 + 1, int(round((float(x) + float(tile_size)) * scale_x))))
        py2 = min(thumb_h, max(py1 + 1, int(round((float(y) + float(tile_size)) * scale_y))))
        if px2 > px1 and py2 > py1:
            attn_accum[py1:py2, px1:px2] += float(weight)
            count_accum[py1:py2, px1:px2] += 1.0

    num_smooth = gaussian_filter(attn_accum, sigma=sigma)
    den_smooth = gaussian_filter(count_accum, sigma=sigma)

    t_min = thumb_np.min(axis=2).astype(np.int16)
    t_max = thumb_np.max(axis=2).astype(np.int16)
    he_raw = (t_min < 228) | ((t_max - t_min) > 16)
    he_mask = binary_closing(he_raw, structure=np.ones((5, 5), dtype=bool))
    he_mask = binary_fill_holes(he_mask)
    he_mask = binary_opening(he_mask, structure=np.ones((3, 3), dtype=bool))

    cov_sigma = max(sigma * 1.25, nn_dist * 1.25)
    cov_smooth = gaussian_filter((count_accum > 0).astype(np.float64), sigma=cov_sigma)
    cov_unit = min(1.0, max(1.0, tile_px * tile_px) / (2.0 * np.pi * cov_sigma * cov_sigma))
    coverage_envelope = cov_smooth > (0.04 * cov_unit)
    valid_mask = he_mask & coverage_envelope & (den_smooth > 1e-8)

    raw_attn_map = np.zeros((thumb_h, thumb_w), dtype=np.float64)
    raw_attn_map[valid_mask] = num_smooth[valid_mask] / den_smooth[valid_mask]

    if valid_mask.any():
        vals = raw_attn_map[valid_mask]
        lo = float(np.percentile(vals, 2.0))
        hi = float(np.percentile(vals, 99.5))
        if hi <= lo:
            hi = lo + 1e-8
        norm_attn = np.where(valid_mask, np.clip((raw_attn_map - lo) / (hi - lo), 0.0, 1.0), 0.0)
        stats = {
            "p2": lo,
            "p99_5": hi,
            "p99": float(np.percentile(vals, 99.0)),
            "max": float(vals.max()),
            "sigma": float(sigma),
            "nn_dist": float(nn_dist),
            "tile_px": float(tile_px),
            "valid_fraction": float(valid_mask.mean()),
        }
    else:
        norm_attn = np.zeros((thumb_h, thumb_w), dtype=np.float64)
        stats = {
            "p2": 0.0,
            "p99_5": 0.0,
            "p99": 0.0,
            "max": 0.0,
            "sigma": float(sigma),
            "nn_dist": float(nn_dist),
            "tile_px": float(tile_px),
            "valid_fraction": 0.0,
        }

    return norm_attn, valid_mask, stats


def _render_attention_triptych(
    slide_info: Dict[str, Any],
    attn_weights: np.ndarray,
    coords_np: np.ndarray,
    preds_np: np.ndarray,
    targets_np: np.ndarray,
    gene_names: List[str],
    model_name: str,
    tile_size: int,
    out_png_path: Path,
    slide_only_preds_np: Optional[np.ndarray] = None,
    patient_npz_preds_np: Optional[np.ndarray] = None,
    target_gene: Optional[str] = None,
    tile_size_level0: Optional[int] = None,
    target_mpp: Optional[float] = None,
    mpp_x: Optional[float] = None,
) -> Dict[str, Any]:
    """Render [Raw H&E Thumbnail | Spatial Attention/Attribution Heatmap | Blended Overlay] PNG and return metadata."""
    effective_tile_size = max(
        1,
        int(
            tile_size_level0
            if tile_size_level0 is not None
            else slide_info.get("tile_size_level0", tile_size)
        ),
    )
    eff_target_mpp = _parse_positive_float(
        target_mpp if target_mpp is not None else slide_info.get("target_mpp")
    )
    eff_mpp_x = _parse_positive_float(
        mpp_x if mpp_x is not None else slide_info.get("mpp_x")
    )

    slide = openslide.OpenSlide(slide_info["svs_path"])
    try:
        w0, h0 = slide.dimensions
        thumb = slide.get_thumbnail((1400, 1400)).convert("RGB")
    finally:
        slide.close()

    thumb_np = np.asarray(thumb, dtype=np.uint8)
    thumb_h, thumb_w = thumb_np.shape[:2]
    scale_x = thumb_w / float(w0)
    scale_y = thumb_h / float(h0)

    norm_attn, valid, _ = compute_adaptive_heatmap_surface(
        thumb_np=thumb_np,
        coords_np=coords_np,
        attn_weights=attn_weights,
        w0=w0,
        h0=h0,
        tile_size=effective_tile_size,
    )

    cmap = plt.get_cmap("YlOrRd")
    heat_rgba = cmap(norm_attn)
    heat_rgb = (heat_rgba[:, :, :3] * 255.0).astype(np.float32)

    # Standalone spatial heatmap on clean light #F7F8FA canvas
    heatmap_panel = np.full((thumb_h, thumb_w, 3), np.array([247.0, 248.0, 250.0]), dtype=np.float32)
    heatmap_panel[valid] = heat_rgb[valid]

    # Blended overlay: modulate alpha by attention intensity so low-attention tissue remains crisp pink/purple H&E
    alpha_map = np.zeros((thumb_h, thumb_w, 1), dtype=np.float32)
    alpha_map[valid, 0] = (0.15 + 0.70 * norm_attn[valid]).astype(np.float32)
    blended_panel = (
        thumb_np.astype(np.float32) * (1.0 - alpha_map) + heat_rgb * alpha_map
    ).clip(0, 255).astype(np.uint8)

    # Top attended/attributed patches
    top_order = np.argsort(attn_weights)[::-1]
    top_patches: List[Dict[str, Any]] = []
    for rank_idx, p_idx in enumerate(top_order[:10], start=1):
        top_patches.append({
            "rank": int(rank_idx),
            "patch_idx": int(p_idx),
            "x": int(coords_np[p_idx, 0]),
            "y": int(coords_np[p_idx, 1]),
            "tile_size": int(effective_tile_size),
            "tile_size_level0": int(effective_tile_size),
            "attention_weight": float(attn_weights[p_idx]),
        })

    effective_slide_preds = slide_only_preds_np if slide_only_preds_np is not None else preds_np
    effective_patient_preds = patient_npz_preds_np
    patient_slide_count = int(slide_info.get("patient_slide_count", 1))
    is_multi_slide = patient_slide_count > 1

    # Key gene expression summary reporting BOTH slide-only and patient multi-slide bag predictions
    gene_to_idx = {str(g).upper(): i for i, g in enumerate(gene_names)}
    key_genes_summary: Dict[str, Dict[str, Any]] = {}
    slide_only_predictions: Dict[str, float] = {}
    patient_multi_slide_npz_predictions: Dict[str, float] = {}

    for g_sym in KEY_BIOLOGICAL_GENES:
        g_idx = gene_to_idx.get(g_sym)
        if g_idx is None or g_idx >= len(targets_np):
            continue
        if g_idx < len(effective_slide_preds):
            slide_only_predictions[g_sym] = float(effective_slide_preds[g_idx])
        if effective_patient_preds is not None and g_idx < len(effective_patient_preds):
            patient_multi_slide_npz_predictions[g_sym] = float(effective_patient_preds[g_idx])

    display_genes = (
        [target_gene] + [g for g in ["CD8A", "IGKC", "MKI67", "COL1A1"] if g != target_gene]
        if target_gene
        else ["CD8A", "IGKC", "MKI67", "TOP2A", "COL1A1", "ACTA2", "VEGFA", "TP53", "PDCD1"]
    )
    for g_sym in display_genes:
        g_idx = gene_to_idx.get(str(g_sym).upper())
        if g_idx is not None and g_idx < len(preds_np) and g_idx < len(targets_np):
            slide_pred_val = (
                float(effective_slide_preds[g_idx])
                if g_idx < len(effective_slide_preds)
                else float(preds_np[g_idx])
            )
            bag_pred_val = (
                float(effective_patient_preds[g_idx])
                if effective_patient_preds is not None and g_idx < len(effective_patient_preds)
                else None
            )
            true_val = float(targets_np[g_idx])
            entry: Dict[str, Any] = {
                "true_expr": true_val,
                "true_expression": true_val,
                "pred_expr": slide_pred_val,
                "slide_only_pred_expr": slide_pred_val,
                "slide_pred_expression": slide_pred_val,
                "patient_bag_pred_expression": bag_pred_val,
            }
            if bag_pred_val is not None:
                entry["patient_multi_slide_npz_pred_expr"] = bag_pred_val
            key_genes_summary[g_sym] = entry

    if target_gene:
        attribution_type = f"Gene-Specific Attribution (Input\u00d7Grad: {target_gene})"
        panel1_title = (
            f"Gene-Specific Attribution (Input\u00d7Grad: {target_gene})\n"
            f"{model_name} | Focus Ratio: {float(attn_weights.max() / max(attn_weights.mean(), 1e-12)):.2f}x"
        )
        panel2_title = f"Blended H&E + {target_gene} Attribution Overlay\nTop-3 Attributed Regions (#1-#3)"
        cbar_label = f"Normalized Input\u00d7Grad Attribution ({target_gene})"
    else:
        attribution_type = "Global Bag Attention (Pan-Transcriptome Pooling)"
        panel1_title = (
            f"Global Bag Attention (Pan-Transcriptome Pooling)\n"
            f"{model_name} | Focus Ratio: {float(attn_weights.max() / max(attn_weights.mean(), 1e-12)):.2f}x"
        )
        panel2_title = "Blended H&E + Bag Attention Overlay\nTop-3 Attended Tissue Regions (#1-#3)"
        cbar_label = "Normalized Global Bag Attention Weight"

    # Plot 3-panel side-by-side figure
    aspect = thumb_w / max(1.0, float(thumb_h))
    panel_w = max(4.2, min(6.2, 4.5 * aspect))
    fig, axes = plt.subplots(1, 3, figsize=(panel_w * 3.0 + 1.1, 5.4), dpi=180)

    axes[0].imshow(thumb_np)
    axes[0].set_title(
        f"Raw H&E Slide ({w0:,} x {h0:,} px)\n{len(coords_np):,} QC Tissue Patches",
        fontsize=10,
        fontweight="bold",
    )
    axes[0].axis("off")

    axes[1].imshow(heatmap_panel.astype(np.uint8))
    axes[1].set_title(panel1_title, fontsize=10, fontweight="bold")
    axes[1].axis("off")

    axes[2].imshow(blended_panel)
    axes[2].set_title(panel2_title, fontsize=10, fontweight="bold")
    axes[2].axis("off")

    # Mark Top-3 highest-attention/attribution patches on overlay panel
    for tp in top_patches[:3]:
        rx = tp["x"] * scale_x
        ry = tp["y"] * scale_y
        rw = max(8.0, effective_tile_size * scale_x)
        rh = max(8.0, effective_tile_size * scale_y)
        rect = mpatches.Rectangle(
            (rx, ry), rw, rh,
            linewidth=1.8, edgecolor="#00F5D4", facecolor="none", linestyle="--",
        )
        axes[2].add_patch(rect)
        axes[2].text(
            rx, max(12.0, ry - 4.0), f"#{tp['rank']}",
            color="#00F5D4", fontsize=8, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.15", facecolor="#1D1E2C", alpha=0.8, edgecolor="none"),
        )

    # Colorbar
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=0.0, vmax=1.0))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=axes.ravel().tolist(), fraction=0.018, pad=0.02)
    cbar.set_label(cbar_label, fontsize=9)

    if target_gene and target_gene in key_genes_summary:
        kv = key_genes_summary[target_gene]
        bag_str = (
            f", Bag({patient_slide_count} slides)={kv['patient_multi_slide_npz_pred_expr']:.2f}"
            if "patient_multi_slide_npz_pred_expr" in kv
            else ""
        )
        gene_line = (
            f"{target_gene}: True={kv['true_expr']:.2f}, "
            f"Slide-Only={kv['slide_only_pred_expr']:.2f}{bag_str}"
        )
    else:
        gene_parts = []
        for g, v in list(key_genes_summary.items())[:4]:
            bag_s = (
                f", Bag={v['patient_multi_slide_npz_pred_expr']:.2f}"
                if is_multi_slide and "patient_multi_slide_npz_pred_expr" in v
                else ""
            )
            gene_parts.append(f"{g}: True={v['true_expr']:.2f}, Slide={v['slide_only_pred_expr']:.2f}{bag_s}")
        gene_line = " | ".join(gene_parts)

    fig.suptitle(
        f"{slide_info['patient_barcode']} ({patient_slide_count} slide{'s' if patient_slide_count != 1 else ''}) | {slide_info['slide_id']}\n"
        f"{attribution_type} | {slide_info.get('selection_rationale', '')}  —  [{gene_line}]",
        fontsize=10.5,
        fontweight="bold",
        y=0.98,
    )
    plt.subplots_adjust(top=0.83, bottom=0.04, left=0.02, right=0.91, wspace=0.06)
    out_png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    try:
        png_relpath = str(out_png_path.relative_to(out_png_path.parent.parent.parent))
    except ValueError:
        png_relpath = out_png_path.name

    entropy = float(-np.sum(attn_weights * np.log(attn_weights + 1e-12)))
    meta_out: Dict[str, Any] = {
        "slide_id": slide_info["slide_id"],
        "patient_barcode": slide_info["patient_barcode"],
        "patient_slide_count": patient_slide_count,
        "is_multi_slide_patient": is_multi_slide,
        "selection_rationale": slide_info.get("selection_rationale", ""),
        "model_name": model_name,
        "attribution_type": attribution_type,
        "target_gene": target_gene,
        "png_filename": out_png_path.name,
        "png_relpath": png_relpath,
        "n_patches": int(len(coords_np)),
        "wsi_dimensions": [int(w0), int(h0)],
        "tile_size_level0": int(effective_tile_size),
        "target_mpp": eff_target_mpp,
        "mpp_x": eff_mpp_x,
        "attention_stats": {
            "min": float(attn_weights.min()),
            "max": float(attn_weights.max()),
            "mean": float(attn_weights.mean()),
            "std": float(attn_weights.std()),
            "entropy": entropy,
            "focus_ratio": float(attn_weights.max() / max(attn_weights.mean(), 1e-12)),
        },
        "top_patches": top_patches,
        "key_genes": key_genes_summary,
        "slide_only_predictions": slide_only_predictions,
        "patient_multi_slide_npz_predictions": patient_multi_slide_npz_predictions if effective_patient_preds is not None else None,
        "patch_x": [int(v) for v in coords_np[:, 0]],
        "patch_y": [int(v) for v in coords_np[:, 1]],
        "patch_attn": [round(float(v), 7) for v in attn_weights],
    }
    if target_gene:
        tg_idx = gene_to_idx.get(str(target_gene).upper())
        if tg_idx is not None and tg_idx < len(targets_np):
            meta_out["true_expression"] = float(targets_np[tg_idx])
            meta_out["slide_pred_expression"] = (
                float(effective_slide_preds[tg_idx])
                if tg_idx < len(effective_slide_preds)
                else float(preds_np[tg_idx])
            )
            meta_out["patient_bag_pred_expression"] = (
                float(effective_patient_preds[tg_idx])
                if effective_patient_preds is not None and tg_idx < len(effective_patient_preds)
                else None
            )
    return meta_out


def generate_wsi_attention_heatmaps(
    results_dir: Path,
    wsi_dir: Path,
    features_dir: Path,
    mappings_dir: Path,
    n_slides: int,
    tile_size: int,
    device: torch.device,
    logger: logging.Logger,
) -> Dict[str, Any]:
    """Generate real WSI global bag attention and gene-specific Input*Grad heatmap PNGs and metadata JSON."""
    heatmap_dir = results_dir / "attention_heatmaps"
    heatmap_dir.mkdir(parents=True, exist_ok=True)

    npz_path = results_dir / "test_predictions.npz"
    with np.load(npz_path, allow_pickle=True) as npz:
        test_npz = {k: npz[k] for k in npz.files}

    gene_names = test_npz["gene_names"].astype(str).tolist() if "gene_names" in test_npz else []
    gene_to_idx = {str(g).upper(): i for i, g in enumerate(gene_names)}
    targets_all = np.asarray(test_npz["targets"], dtype=float)

    selected_slides = _select_representative_test_slides(
        test_npz=test_npz,
        mappings_dir=mappings_dir,
        wsi_dir=wsi_dir,
        features_dir=features_dir,
        n_slides=n_slides,
        logger=logger,
        tile_size=tile_size,
    )
    if not selected_slides:
        raise RuntimeError("Could not find any test-set slides with both .svs and .h5 files.")

    logger.info("Selected %d test slides for WSI attention visualization:", len(selected_slides))
    for s in selected_slides:
        logger.info(
            "  - %s (%s, %d patches, tile_size_level0=%s, mpp_x=%s, target_mpp=%s): %s",
            s["patient_barcode"],
            s["slide_id"],
            s["n_patches"],
            s.get("tile_size_level0", tile_size),
            s.get("mpp_x"),
            s.get("target_mpp"),
            s.get("selection_rationale"),
        )

    ckpt_dir = results_dir / "checkpoints"
    candidate_models = [
        "edge_aware_transformer",
        "patch_gcn_network",
        "gated_attention_mil",
        "foundation_lora_adapter",
    ]

    # Order models by test median Pearson r if available
    report_path = results_dir / "final_benchmark_report.json"
    if report_path.exists():
        report = json.loads(report_path.read_text())
        deep_rep = report.get("deep_architectures", {})
        candidate_models.sort(
            key=lambda m: float(deep_rep.get(m, {}).get("median_pearson_r", -1.0)),
            reverse=True,
        )

    loaded_models: List[Tuple[str, Optional[torch.nn.Module], Optional[np.ndarray], Optional[np.ndarray]]] = []
    for m_name in candidate_models:
        ckpt_path = ckpt_dir / f"{m_name}.pt"
        loaded = _load_attention_checkpoint(ckpt_path, m_name, device)
        if loaded is None:
            continue
        model, f_mean, f_std, _ = loaded
        # Probe whether this model actually yields attention weights
        test_feats = np.zeros((4, getattr(model, "input_dim", getattr(model, "foundation_dim", 2048))), dtype=np.float32)
        test_coords = np.zeros((4, 2), dtype=np.float32)
        probe = _infer_slide_with_attention(model, m_name, test_feats, test_coords, f_mean, f_std, device, tile_size=tile_size)
        if probe is not None:
            loaded_models.append((m_name, model, f_mean, f_std))
            logger.info("Loaded attention checkpoint: %s", ckpt_path)
        else:
            del model

    if not loaded_models:
        raise RuntimeError(f"No attention-capable checkpoints found in {ckpt_dir}")

    slide_records: List[Dict[str, Any]] = []
    gene_specific_records: List[Dict[str, Any]] = []
    models_generated = [m[0] for m in loaded_models]
    primary_model, primary_model_obj, primary_f_mean, primary_f_std = loaded_models[0]

    try:
        for m_idx, (m_name, model, f_mean, f_std) in enumerate(loaded_models):
            if model is None:
                continue
            test_preds_key = f"{m_name}_preds"
            npz_preds_all = np.asarray(test_npz[test_preds_key], dtype=float) if test_preds_key in test_npz else None

            for s_info in selected_slides:
                with h5py.File(s_info["h5_path"], "r") as hf:
                    feats_np = hf["features"][:]
                    coords_np = hf["coordinates"][:] if "coordinates" in hf else hf["coords"][:]
                    geom = resolve_slide_level0_tile_geometry(hf.attrs, tile_size=tile_size)

                res = _infer_slide_with_attention(model, m_name, feats_np, coords_np, f_mean, f_std, device, tile_size=tile_size)
                if res is None:
                    continue
                slide_preds_np, attn_np = res

                p_idx = s_info["patient_idx"]
                targets_patient = targets_all[p_idx]
                patient_npz_preds = npz_preds_all[p_idx] if npz_preds_all is not None else None
                preds_to_show = patient_npz_preds if patient_npz_preds is not None else slide_preds_np

                out_png = heatmap_dir / f"{s_info['slide_id']}__{m_name}_attention.png"
                meta = _render_attention_triptych(
                    slide_info=s_info,
                    attn_weights=attn_np,
                    coords_np=coords_np,
                    preds_np=preds_to_show,
                    targets_np=targets_patient,
                    gene_names=gene_names,
                    model_name=m_name,
                    tile_size=geom["tile_size_level0"],
                    out_png_path=out_png,
                    slide_only_preds_np=slide_preds_np,
                    patient_npz_preds_np=patient_npz_preds,
                    target_gene=None,
                    tile_size_level0=geom["tile_size_level0"],
                    target_mpp=geom["target_mpp"],
                    mpp_x=geom["mpp_x"],
                )
                meta["slide_only_pred_cd8a"] = (
                    float(slide_preds_np[gene_to_idx["CD8A"]]) if "CD8A" in gene_to_idx else None
                )
                slide_records.append(meta)
                logger.info("  Saved global bag attention overlay PNG: %s", out_png.name)

                # Render gene-specific Input*Grad attribution triptychs on the primary top-ranked model
                if m_name == primary_model and primary_model_obj is not None:
                    x_std = _standardize_features_np(feats_np, primary_f_mean, primary_f_std)
                    feats_t = torch.tensor(x_std, dtype=torch.float32, device=device)
                    coords_t = torch.tensor(coords_np.astype(np.float32), dtype=torch.float32, device=device)
                    slide_ids_t = torch.zeros(feats_t.size(0), dtype=torch.long, device=device)

                    try:
                        for g_sym in SHOWCASE_ATTRIBUTION_GENES:
                            g_idx = gene_to_idx.get(g_sym.upper())
                            if g_idx is None:
                                continue
                            attr_np = _compute_gene_specific_attribution(
                                model=primary_model_obj,
                                model_name=primary_model,
                                feats_t=feats_t,
                                coords_t=coords_t,
                                slide_ids_t=slide_ids_t,
                                gene_idx=g_idx,
                                tile_size=tile_size,
                            )
                            if attr_np is None:
                                continue
                            gene_png = heatmap_dir / f"{s_info['slide_id']}__{primary_model}__gene_{g_sym}_attribution.png"
                            gene_meta = _render_attention_triptych(
                                slide_info=s_info,
                                attn_weights=attr_np,
                                coords_np=coords_np,
                                preds_np=preds_to_show,
                                targets_np=targets_patient,
                                gene_names=gene_names,
                                model_name=primary_model,
                                tile_size=geom["tile_size_level0"],
                                out_png_path=gene_png,
                                slide_only_preds_np=slide_preds_np,
                                patient_npz_preds_np=patient_npz_preds,
                                target_gene=g_sym,
                                tile_size_level0=geom["tile_size_level0"],
                                target_mpp=geom["target_mpp"],
                                mpp_x=geom["mpp_x"],
                            )
                            gene_specific_records.append(gene_meta)
                            logger.info("  Saved gene-specific Input*Grad PNG (%s): %s", g_sym, gene_png.name)
                    finally:
                        del feats_t, coords_t, slide_ids_t

            loaded_models[m_idx] = (m_name, None, f_mean, f_std)
            del model
            if m_name == primary_model:
                primary_model_obj = None
            gc.collect()
            if device.type == "cuda" or torch.cuda.is_available():
                torch.cuda.empty_cache()
    finally:
        loaded_models.clear()
        primary_model_obj = None
        gc.collect()
        if device.type == "cuda" or torch.cuda.is_available():
            torch.cuda.empty_cache()

    metadata_payload = {
        "primary_model": primary_model,
        "models_generated": models_generated,
        "showcase_genes": list(SHOWCASE_ATTRIBUTION_GENES),
        "n_slides": len(selected_slides),
        "slides": slide_records,
        "gene_specific_attributions": gene_specific_records,
    }

    meta_json_path = heatmap_dir / "attention_metadata.json"
    _atomic_write_json(meta_json_path, metadata_payload)
    logger.info("Saved attention metadata JSON to %s", meta_json_path)

    return metadata_payload


def rerender_heatmaps_from_metadata(
    results_dir: Path,
    wsi_dir: Path,
    tile_size: int = 512,
    logger: Optional[logging.Logger] = None,
) -> Dict[str, Any]:
    """Re-render all attention & gene-attribution PNGs using saved attention_metadata.json + .svs slides."""
    heatmap_dir = Path(results_dir) / "attention_heatmaps"
    meta_path = heatmap_dir / "attention_metadata.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"Missing attention metadata JSON: {meta_path}")

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    svs_lookup = {p.stem: str(p) for p in Path(wsi_dir).glob("*.svs")}
    if not svs_lookup:
        raise FileNotFoundError(f"No .svs files found in {wsi_dir}")

    rendered_files: List[str] = []
    for group_key in ("slides", "gene_specific_attributions"):
        for rec in meta.get(group_key, []):
            slide_id = str(rec["slide_id"])
            svs_path = svs_lookup.get(slide_id)
            if svs_path is None:
                raise FileNotFoundError(f"Missing .svs file for slide_id={slide_id} under {wsi_dir}")

            coords_np = np.column_stack([rec["patch_x"], rec["patch_y"]]).astype(np.float32)
            attn_weights = np.asarray(rec["patch_attn"], dtype=np.float64)
            key_genes = rec.get("key_genes", {})
            gene_names = list(key_genes.keys())
            targets_np = np.asarray(
                [float(key_genes[g].get("true_expr", key_genes[g].get("true_expression"))) for g in gene_names],
                dtype=np.float64,
            )
            slide_only_preds_np = np.asarray(
                [
                    float(
                        key_genes[g].get(
                            "slide_only_pred_expr",
                            key_genes[g].get("slide_pred_expression", key_genes[g]["pred_expr"]),
                        )
                    )
                    for g in gene_names
                ],
                dtype=np.float64,
            )
            has_patient_bag = any(
                (
                    key_genes[g].get("patient_multi_slide_npz_pred_expr") is not None
                    or key_genes[g].get("patient_bag_pred_expression") is not None
                )
                for g in gene_names
            )
            patient_npz_preds_np = (
                np.asarray(
                    [
                        float(
                            key_genes[g]["patient_multi_slide_npz_pred_expr"]
                            if key_genes[g].get("patient_multi_slide_npz_pred_expr") is not None
                            else (
                                key_genes[g]["patient_bag_pred_expression"]
                                if key_genes[g].get("patient_bag_pred_expression") is not None
                                else key_genes[g]["pred_expr"]
                            )
                        )
                        for g in gene_names
                    ],
                    dtype=np.float64,
                )
                if has_patient_bag
                else None
            )
            preds_np = patient_npz_preds_np if patient_npz_preds_np is not None else slide_only_preds_np

            rec_tile_size = int(
                rec.get("tile_size_level0")
                or (
                    rec.get("top_patches", [{}])[0].get("tile_size", tile_size)
                    if rec.get("top_patches")
                    else tile_size
                )
            )
            slide_info = {
                "slide_id": slide_id,
                "patient_barcode": rec["patient_barcode"],
                "patient_slide_count": int(rec.get("patient_slide_count", 1)),
                "selection_rationale": rec.get("selection_rationale", ""),
                "svs_path": svs_path,
                "tile_size_level0": rec_tile_size,
                "target_mpp": rec.get("target_mpp"),
                "mpp_x": rec.get("mpp_x"),
            }
            out_png = heatmap_dir / str(rec["png_filename"])
            _render_attention_triptych(
                slide_info=slide_info,
                attn_weights=attn_weights,
                coords_np=coords_np,
                preds_np=preds_np,
                targets_np=targets_np,
                gene_names=gene_names,
                model_name=str(rec["model_name"]),
                tile_size=rec_tile_size,
                out_png_path=out_png,
                slide_only_preds_np=slide_only_preds_np,
                patient_npz_preds_np=patient_npz_preds_np,
                target_gene=rec.get("target_gene"),
                tile_size_level0=rec_tile_size,
                target_mpp=rec.get("target_mpp"),
                mpp_x=rec.get("mpp_x"),
            )
            rendered_files.append(out_png.name)
            if logger is not None:
                logger.info("Re-rendered smooth heatmap PNG: %s", out_png.name)

    return {
        "n_rendered": len(rendered_files),
        "rendered_files": rendered_files,
        "metadata_path": str(meta_path),
    }


def main() -> int:
    """CLI entrypoint."""
    parser = argparse.ArgumentParser(description="Run Cohort v3 Biology Validation and WSI Attention Heatmaps")
    parser.add_argument("--results-dir", default="results/full_cohort_v3", help="Cohort v3 results directory")
    parser.add_argument("--wsi-dir", default="data/wsi", help="Directory with .svs WSIs")
    parser.add_argument("--features-dir", default="data/features/slide_features", help="Directory with .h5 slide bags")
    parser.add_argument("--mappings-dir", default="data/mappings", help="Directory with patient/slide mappings")
    parser.add_argument("--n-heatmaps", type=int, default=5, help="Number of representative test WSIs")
    parser.add_argument("--tile-size", type=int, default=512, help="Level-0 patch size in pixels")
    parser.add_argument("--device", default="auto", help="Execution device (auto, cuda, cpu)")
    parser.add_argument(
        "--rerender-from-metadata",
        action="store_true",
        help="Re-render existing attention heatmap PNGs from saved attention_metadata.json + .svs thumbnails only",
    )
    args = parser.parse_args()

    logger = setup_logging()
    results_dir = Path(args.results_dir)
    if args.rerender_from_metadata:
        summary = rerender_heatmaps_from_metadata(
            results_dir=results_dir,
            wsi_dir=Path(args.wsi_dir),
            tile_size=args.tile_size,
            logger=logger,
        )
        logger.info("Re-rendered %d heatmap PNGs from metadata.", summary["n_rendered"])
        return 0

    device = torch.device(
        "cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device)
    )
    logger.info("Running biology validation & heatmaps on device=%s", device)

    if not (results_dir / "test_predictions.npz").exists():
        logger.error("Missing %s; wait for cohort-trainer to finish.", results_dir / "test_predictions.npz")
        return 1

    run_biological_validation(results_dir, logger)
    generate_wsi_attention_heatmaps(
        results_dir=results_dir,
        wsi_dir=Path(args.wsi_dir),
        features_dir=Path(args.features_dir),
        mappings_dir=Path(args.mappings_dir),
        n_slides=args.n_heatmaps,
        tile_size=args.tile_size,
        device=device,
        logger=logger,
    )

    logger.info("Completed Cohort v3 biological validation and WSI attention heatmap generation.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
