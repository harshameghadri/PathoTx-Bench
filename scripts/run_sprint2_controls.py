#!/usr/bin/env python3
"""
Sprint 2 Controlled Experiments & Statistical/Forensics Audit for PathoTx-Bench.

Implements:
  1. loss_controls: Matched-loss MeanPoolLinear / MeanPoolMLP (HybridMSEPearsonLoss)
     and pure MSELoss deep controls (EdgeAwareSpatialTransformer, GatedMIL), plus full
     calibration metrics (R^2, MSE, Cox OLS slope) across all models.
  2. multiseed: Deterministic multi-seed (42, 123, 456) evaluation across all 6 deep
     architectures + MeanPool controls with per-seed atomic caching.
  3. group_kfold: Strictly hospital-disjoint 5-fold GroupKFold across RidgeCV,
     MeanPoolLinear, GatedMIL, Patch-GCN, and Edge-Aware Transformer with inner-train
     only gene selection & patch standardization.
  4. bootstrap: Patient-level 2,000-iteration bootstrap 95% CIs and paired patient-swap
     permutation tests across v4 (20x), v3 (native), and multi-tissue arms.
  5. forensics: Pure top-1000 vs forced 65-gene breakdown, CD68/MPDU1 STAR strand &
     count audit, autosomal + z-scored target sensitivity, and CAMERA VIF enrichment.
"""

import argparse
import gc
import json
import logging
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import requests
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import GroupKFold
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from scripts.run_full_cohort_training import (
    CURATED_BIOLOGICAL_PANEL,
    SlideFeatureDataset,
    _unpack_bag_batch,
    build_patient_records,
    collate_bag,
    compute_fast_median_pearson,
    compute_patch_normalization_stats,
    compute_weighted_mean_features_and_targets,
    evaluate_model_predictions,
    extract_tss_code,
    forward_deep_batch,
    initialize_output_bias,
    instantiate_deep_model,
    load_candidate_expression_matrix,
    select_target_genes_zero_leakage,
    summarize_eval_df,
)
from src.hypothesis_test import BIOLOGICAL_HYPOTHESES, HALLMARK_PATHWAYS
from src.models.linear_baselines import LinearBaseline
from src.models.loss_functions import HybridMSEPearsonLoss
from src.models.mean_pool_controls import MeanPoolLinearRegressor, MeanPoolMLPRegressor
from src.models.spatial_graph_models import EdgeAwareSpatialTransformer, PatchGCNRegressor
from src.stats_eval import (
    compute_calibration_metrics,
    compute_camera_vif_enrichment,
    paired_patient_bootstrap_and_swap,
    patient_bootstrap_ci,
)
from src.utils import set_random_seeds

DEEP_MODELS_6 = [
    "foundation_lora_adapter",
    "gated_attention_mil",
    "cross_modal_transformer",
    "m2ost_transformer",
    "edge_aware_transformer",
    "patch_gcn_network",
]

GROUP_KFOLD_MODELS = [
    "ridge_cv_tuned",
    "mean_pool_linear_hybrid",
    "gated_attention_mil",
    "patch_gcn_network",
    "edge_aware_transformer",
]

DEFAULT_SEEDS = [42, 123, 456]


def setup_logging() -> logging.Logger:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - [%(levelname)s] - %(message)s",
    )
    return logging.getLogger("PathoTx-Sprint2Controls")


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp, path)


def _atomic_write_csv(path: Path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def _atomic_write_npz(path: Path, arrays: Dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def _cleanup_gpu() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _drop_last_for_batchnorm(n_train: int, batch_size: int) -> bool:
    return bool(n_train > batch_size and (n_train % batch_size == 1))


def build_control_or_deep_model(
    model_name: str,
    feature_dim: int,
    n_genes: int,
    y_train_mean: np.ndarray,
) -> nn.Module:
    """Instantiate any of the 6 canonical deep models or MeanPool controls cleanly."""
    if model_name in ("mean_pool_linear_hybrid", "mean_pool_linear_mse", "mean_pool_linear"):
        model: nn.Module = MeanPoolLinearRegressor(input_dim=feature_dim, output_dim=n_genes)
        model.init_output_bias(y_train_mean)
        return model
    if model_name in ("mean_pool_mlp_hybrid", "mean_pool_mlp"):
        model = MeanPoolMLPRegressor(input_dim=feature_dim, output_dim=n_genes, hidden_dim=512, dropout=0.25)
        model.init_output_bias(y_train_mean)
        return model
    base_name = model_name[:-4] if model_name.endswith("_mse") else model_name
    model, _ = instantiate_deep_model(base_name, feature_dim, n_genes)
    initialize_output_bias(model, y_train_mean)
    return model


def forward_any_batch(
    model: nn.Module,
    feats_list: List[torch.Tensor],
    coords_list: List[torch.Tensor],
    device: torch.device,
    use_checkpoint: bool = False,
    slide_ids_list: Optional[List[torch.Tensor]] = None,
) -> torch.Tensor:
    """Unified forward pass supporting MeanPool controls and all 6 canonical MIL models."""
    if isinstance(model, (MeanPoolLinearRegressor, MeanPoolMLPRegressor)):
        return model(feats_list)
    return forward_deep_batch(
        model,
        feats_list,
        coords_list,
        device,
        use_checkpoint=use_checkpoint,
        slide_ids_list=slide_ids_list,
    )


def predict_any_loader(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    """Run deterministic inference across a bag DataLoader."""
    model.eval()
    all_preds, all_targets = [], []
    with torch.no_grad():
        for batch in loader:
            feats_list, targets, _, coords_list, slide_ids_list = _unpack_bag_batch(batch)
            preds = forward_any_batch(
                model,
                feats_list,
                coords_list,
                device,
                use_checkpoint=False,
                slide_ids_list=slide_ids_list,
            )
            all_preds.append(preds.detach().cpu().numpy())
            all_targets.append(targets.numpy())
    return np.vstack(all_preds), np.vstack(all_targets)


def train_model_with_dual_selection(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    epochs: int = 45,
    lr: float = 3e-4,
    weight_decay: float = 1e-3,
    loss_mode: str = "hybrid",
    model_label: str = "Model",
) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor], Dict[str, Any]]:
    """
    Train model under HybridMSEPearsonLoss or pure MSELoss, retaining CPU copies
    of BOTH best validation median Pearson r and best validation loss checkpoints.
    """
    model = model.to(device)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    if loss_mode == "hybrid":
        criterion: nn.Module = HybridMSEPearsonLoss(lambda_mse=0.25, lambda_corr=0.75)
    elif loss_mode == "mse":
        criterion = nn.MSELoss()
    else:
        raise ValueError(f"Unsupported loss_mode: {loss_mode}")

    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=1e-6)
    use_ckpt = isinstance(model, (EdgeAwareSpatialTransformer, PatchGCNRegressor))

    best_r = -float("inf")
    best_r_epoch = 0
    best_r_val_loss = float("inf")
    best_r_state: Dict[str, torch.Tensor] = {}

    best_loss = float("inf")
    best_loss_epoch = 0
    best_loss_val_r = -float("inf")
    best_loss_state: Dict[str, torch.Tensor] = {}

    t0 = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        train_losses: List[float] = []
        for batch in train_loader:
            feats_list, targets, _, coords_list, slide_ids_list = _unpack_bag_batch(batch)
            targets = targets.to(device)
            optimizer.zero_grad()
            preds = forward_any_batch(
                model,
                feats_list,
                coords_list,
                device,
                use_checkpoint=use_ckpt,
                slide_ids_list=slide_ids_list,
            )
            loss = criterion(preds, targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_losses.append(float(loss.item()))
        scheduler.step()

        val_preds, val_targets = predict_any_loader(model, val_loader, device)
        val_r = compute_fast_median_pearson(val_preds, val_targets)
        with torch.no_grad():
            val_loss = float(criterion(torch.from_numpy(val_preds).float(), torch.from_numpy(val_targets).float()).item())

        if val_r > best_r:
            best_r = float(val_r)
            best_r_epoch = int(epoch)
            best_r_val_loss = float(val_loss)
            best_r_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if val_loss < best_loss:
            best_loss = float(val_loss)
            best_loss_epoch = int(epoch)
            best_loss_val_r = float(val_r)
            best_loss_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if epoch == 1 or epoch % 15 == 0 or epoch == epochs:
            avg_tr = float(np.mean(train_losses)) if train_losses else 0.0
            print(
                f"   [{model_label} | {loss_mode}] Ep {epoch:02d}/{epochs:02d} | "
                f"Tr={avg_tr:.4f} | ValLoss={val_loss:.4f} | ValR={val_r:.4f}"
            )

    meta = {
        "loss_mode": loss_mode,
        "epochs": int(epochs),
        "best_val_median_r": float(best_r),
        "best_val_r_epoch": int(best_r_epoch),
        "best_val_loss_at_r_epoch": float(best_r_val_loss),
        "best_val_loss": float(best_loss),
        "best_val_loss_epoch": int(best_loss_epoch),
        "best_val_r_at_loss_epoch": float(best_loss_val_r),
        "training_seconds": round(time.time() - t0, 2),
    }
    return best_r_state, best_loss_state, meta


def _summarize_full_metrics(
    preds: np.ndarray,
    targets: np.ndarray,
    genes: List[str],
    gene_names: List[str],
    gene_types: List[str],
) -> Tuple[Dict[str, Any], pd.DataFrame]:
    df_eval = evaluate_model_predictions(preds, targets, genes, gene_names, gene_types)
    summ = summarize_eval_df(df_eval)
    calib = compute_calibration_metrics(preds, targets)
    merged = {
        "mean_pearson_r": float(summ["mean_pearson_r"]),
        "median_pearson_r": float(summ["median_pearson_r"]),
        "mean_spearman_rho": float(summ["mean_spearman_rho"]),
        "median_spearman_rho": float(summ["median_spearman_rho"]),
        "significant_genes_fdr05": int(summ["significant_genes_fdr05"]),
        "significant_genes_pearson_fdr05": int(summ["significant_genes_pearson_fdr05"]),
        "mean_r2": float(calib["mean_r2"]),
        "median_r2": float(calib["median_r2"]),
        "pct_r2_gt_0": float(calib["pct_r2_gt_0"]),
        "mean_mse": float(calib["mean_mse"]),
        "median_mse": float(calib["median_mse"]),
        "median_ols_slope": float(calib["median_ols_slope"]),
        "mean_ols_slope": float(calib["mean_ols_slope"]),
    }
    return merged, df_eval


def prepare_fixed_split_context(
    args: argparse.Namespace,
    logger: logging.Logger,
) -> Dict[str, Any]:
    """Load matched COAD records, expression matrix, and zero-leakage train/val/test bags."""
    patient_to_record = build_patient_records(
        Path(args.mappings_dir),
        Path(args.features_dir),
        Path(args.expression_dir),
        logger,
    )
    if args.max_patients is not None:
        keep_pts = sorted(patient_to_record.keys())[: args.max_patients]
        patient_to_record = {p: patient_to_record[p] for p in keep_pts}

    cohort_patients = sorted(patient_to_record.keys())
    candidate_expr_df, gene_meta = load_candidate_expression_matrix(
        patient_to_record, Path(args.expression_dir), logger
    )

    with open(Path(args.splits_dir) / "train_patients.json", encoding="utf-8") as f:
        train_pids = set(json.load(f))
    with open(Path(args.splits_dir) / "val_patients.json", encoding="utf-8") as f:
        val_pids = set(json.load(f))
    with open(Path(args.splits_dir) / "test_patients.json", encoding="utf-8") as f:
        test_pids = set(json.load(f))

    train_records = [patient_to_record[p] for p in cohort_patients if p in train_pids and p in candidate_expr_df.columns]
    val_records = [patient_to_record[p] for p in cohort_patients if p in val_pids and p in candidate_expr_df.columns]
    test_records = [patient_to_record[p] for p in cohort_patients if p in test_pids and p in candidate_expr_df.columns]

    if args.max_patients is not None and (len(val_records) < 3 or len(test_records) < 3 or len(train_records) < 4):
        n_tot = len(cohort_patients)
        n_tr = max(6, int(0.6 * n_tot))
        n_va = max(3, int(0.2 * n_tot))
        tr_p = cohort_patients[:n_tr]
        va_p = cohort_patients[n_tr : n_tr + n_va]
        te_p = cohort_patients[n_tr + n_va :]
        train_pids = set(tr_p)
        train_records = [patient_to_record[p] for p in tr_p]
        val_records = [patient_to_record[p] for p in va_p]
        test_records = [patient_to_record[p] for p in te_p]

    target_genes, target_gene_names, target_gene_types = select_target_genes_zero_leakage(
        candidate_expr_df, gene_meta, train_pids, args.n_genes, logger
    )
    full_expr_df = candidate_expr_df.loc[target_genes]
    feat_mean, feat_std = compute_patch_normalization_stats(train_records)
    X_train, Y_train = compute_weighted_mean_features_and_targets(train_records, full_expr_df)
    y_train_mean = Y_train.mean(axis=0).astype(np.float32)

    return {
        "patient_to_record": patient_to_record,
        "cohort_patients": cohort_patients,
        "candidate_expr_df": candidate_expr_df,
        "gene_meta": gene_meta,
        "train_pids": train_pids,
        "train_records": train_records,
        "val_records": val_records,
        "test_records": test_records,
        "target_genes": target_genes,
        "target_gene_names": target_gene_names,
        "target_gene_types": target_gene_types,
        "full_expr_df": full_expr_df,
        "feat_mean": feat_mean,
        "feat_std": feat_std,
        "feature_dim": int(X_train.shape[1]),
        "y_train_mean": y_train_mean,
    }


def _make_fixed_datasets(ctx: Dict[str, Any], max_patches: int, seed: int):
    train_ds = SlideFeatureDataset(
        ctx["train_records"], ctx["full_expr_df"], max_patches=max_patches,
        feat_mean=ctx["feat_mean"], feat_std=ctx["feat_std"], cache_in_memory=True,
        is_train=True, seed=seed,
    )
    val_ds = SlideFeatureDataset(
        ctx["val_records"], ctx["full_expr_df"], max_patches=max_patches,
        feat_mean=ctx["feat_mean"], feat_std=ctx["feat_std"], cache_in_memory=True,
        is_train=False, seed=seed,
    )
    test_ds = SlideFeatureDataset(
        ctx["test_records"], ctx["full_expr_df"], max_patches=max_patches,
        feat_mean=ctx["feat_mean"], feat_std=ctx["feat_std"], cache_in_memory=True,
        is_train=False, seed=seed,
    )
    return train_ds, val_ds, test_ds


def run_loss_controls_stage(
    ctx: Dict[str, Any],
    args: argparse.Namespace,
    out_dir: Path,
    device: torch.device,
    logger: logging.Logger,
) -> Dict[str, Any]:
    """Train matched-loss linear/MLP & pure-MSE deep controls and audit calibration."""
    cache_dir = out_dir / "loss_controls_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    train_ds, val_ds, test_ds = _make_fixed_datasets(ctx, args.max_patches, args.seed)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=_drop_last_for_batchnorm(len(train_ds), args.batch_size),
        collate_fn=collate_bag,
    )
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_bag)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_bag)

    control_specs = [
        {
            "run_id": "mean_pool_linear_hybrid",
            "arch": "mean_pool_linear",
            "loss_mode": "hybrid",
            "eval_ckpts": {"mean_pool_linear_hybrid": "best_r"},
        },
        {
            "run_id": "mean_pool_mlp_hybrid",
            "arch": "mean_pool_mlp",
            "loss_mode": "hybrid",
            "eval_ckpts": {"mean_pool_mlp_hybrid": "best_r"},
        },
        {
            "run_id": "mean_pool_linear_mse",
            "arch": "mean_pool_linear",
            "loss_mode": "mse",
            "eval_ckpts": {"mean_pool_linear_mse": "best_loss"},
        },
        {
            "run_id": "edge_aware_transformer_mse",
            "arch": "edge_aware_transformer",
            "loss_mode": "mse",
            "eval_ckpts": {
                "edge_aware_transformer_mse_val_loss": "best_loss",
                "edge_aware_transformer_mse_val_r": "best_r",
            },
        },
        {
            "run_id": "gated_attention_mil_mse",
            "arch": "gated_attention_mil",
            "loss_mode": "mse",
            "eval_ckpts": {
                "gated_attention_mil_mse_val_loss": "best_loss",
                "gated_attention_mil_mse_val_r": "best_r",
            },
        },
    ]

    genes = ctx["target_genes"]
    gene_names = ctx["target_gene_names"]
    gene_types = ctx["target_gene_types"]
    test_patients = np.array([r["patient_barcode"] for r in ctx["test_records"]])

    pred_store: Dict[str, np.ndarray] = {
        "patients": test_patients,
        "genes": np.array(genes),
        "gene_names": np.array(gene_names),
        "gene_types": np.array(gene_types),
    }
    models_summary: Dict[str, Dict[str, Any]] = {}

    for spec in control_specs:
        run_id = spec["run_id"]
        meta_file = cache_dir / f"{run_id}.json"
        npz_file = cache_dir / f"{run_id}.npz"

        if not args.no_resume and meta_file.is_file() and npz_file.is_file():
            logger.info("[loss_controls] Resuming cached %s", run_id)
            cached_meta = json.loads(meta_file.read_text(encoding="utf-8"))
            with np.load(npz_file, allow_pickle=False) as nf:
                pred_store["targets"] = nf["targets"]
                for out_key in spec["eval_ckpts"]:
                    pred_store[f"{out_key}_preds"] = nf[f"{out_key}_preds"]
            models_summary.update(cached_meta["models"])
            continue

        logger.info("[loss_controls] Training %s (%s)...", run_id, spec["loss_mode"])
        set_random_seeds(args.seed)
        train_ds.rng = np.random.default_rng(args.seed)
        _cleanup_gpu()

        model = build_control_or_deep_model(
            spec["arch"], ctx["feature_dim"], len(genes), ctx["y_train_mean"]
        )
        best_r_state, best_loss_state, train_meta = train_model_with_dual_selection(
            model,
            train_loader,
            val_loader,
            device,
            epochs=args.epochs,
            lr=args.lr,
            weight_decay=args.weight_decay,
            loss_mode=spec["loss_mode"],
            model_label=run_id,
        )

        local_npz: Dict[str, np.ndarray] = {}
        local_models: Dict[str, Dict[str, Any]] = {}
        targets_ref: Optional[np.ndarray] = None

        for out_key, ckpt_kind in spec["eval_ckpts"].items():
            state = best_r_state if ckpt_kind == "best_r" else best_loss_state
            model.load_state_dict(state)
            preds_np, targets_np = predict_any_loader(model, test_loader, device)
            targets_ref = targets_np.astype(np.float32)
            local_npz[f"{out_key}_preds"] = preds_np.astype(np.float32)
            pred_store[f"{out_key}_preds"] = preds_np.astype(np.float32)

            metrics_dict, _ = _summarize_full_metrics(preds_np, targets_np, genes, gene_names, gene_types)
            metrics_dict.update({
                "source": "sprint2_loss_control",
                "architecture": spec["arch"],
                "loss_function": "HybridMSEPearsonLoss(0.25,0.75)" if spec["loss_mode"] == "hybrid" else "MSELoss()",
                "checkpoint_criterion": ckpt_kind,
                "best_val_median_r": train_meta["best_val_median_r"],
                "best_val_r_epoch": train_meta["best_val_r_epoch"],
                "best_val_loss": train_meta["best_val_loss"],
                "best_val_loss_epoch": train_meta["best_val_loss_epoch"],
                "training_seconds": train_meta["training_seconds"],
            })
            local_models[out_key] = metrics_dict
            models_summary[out_key] = metrics_dict
            logger.info(
                "   [%s] Med r=%.4f | Mean R2=%.4f | R2>0=%.1f%% | Med MSE=%.4f | Med Slope=%.3f",
                out_key,
                metrics_dict["median_pearson_r"],
                metrics_dict["mean_r2"],
                metrics_dict["pct_r2_gt_0"],
                metrics_dict["median_mse"],
                metrics_dict["median_ols_slope"],
            )

        if targets_ref is not None:
            local_npz["targets"] = targets_ref
            pred_store["targets"] = targets_ref
        _atomic_write_npz(npz_file, local_npz)
        _atomic_write_json(meta_file, {"models": local_models})

        del model, best_r_state, best_loss_state
        _cleanup_gpu()

    _atomic_write_npz(out_dir / "loss_controls_predictions.npz", pred_store)

    # Audit calibration & accuracy of all models in --v4-dir (and optional --v3-dir)
    table_rows: List[Dict[str, Any]] = []
    for k, m in models_summary.items():
        table_rows.append({"cohort_arm": "coad_20x_controls", "model": k, **m})

    for arm_name, npz_parent in (("coad_20x_v4", args.v4_dir), ("coad_native_v3", args.v3_dir)):
        if not npz_parent:
            continue
        p_npz = Path(npz_parent) / "test_predictions.npz"
        if not p_npz.is_file():
            continue
        with np.load(p_npz, allow_pickle=False) as nf:
            y_arm = nf["targets"]
            g_arm = [str(x) for x in nf["genes"]]
            gn_arm = [str(x) for x in nf["gene_names"]]
            gt_arm = [str(x) for x in nf["gene_types"]]
            for key in sorted(k for k in nf.files if k.endswith("_preds")):
                m_name = key[: -len("_preds")]
                metrics_arm, _ = _summarize_full_metrics(nf[key], y_arm, g_arm, gn_arm, gt_arm)
                table_rows.append({
                    "cohort_arm": arm_name,
                    "model": m_name,
                    "source": arm_name,
                    "architecture": m_name,
                    "loss_function": (
                        "Linear/Tree L2/EN" if any(t in m_name for t in ("ridge", "elastic", "random", "mean_predictor"))
                        else "HybridMSEPearsonLoss(0.25,0.75)"
                    ),
                    "checkpoint_criterion": "cv_or_direct" if "ridge" in m_name or "mean" in m_name else "best_r",
                    **metrics_arm,
                })

    summary = {
        "n_train": len(ctx["train_records"]),
        "n_val": len(ctx["val_records"]),
        "n_test": len(ctx["test_records"]),
        "n_genes": len(genes),
        "feature_dim": ctx["feature_dim"],
        "control_models": models_summary,
        "all_rows": table_rows,
    }
    _atomic_write_json(out_dir / "loss_controls_summary.json", summary)
    _atomic_write_csv(out_dir / "loss_controls_table.csv", pd.DataFrame(table_rows))
    return summary


def run_multiseed_stage(
    ctx: Dict[str, Any],
    args: argparse.Namespace,
    out_dir: Path,
    device: torch.device,
    logger: logging.Logger,
) -> Dict[str, Any]:
    """Run multi-seed reproducibility across all 6 deep models and MeanPool controls."""
    cache_dir = out_dir / "multiseed_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    seeds = [42, 123] if args.smoke_test else list(DEFAULT_SEEDS)
    models_to_eval = (
        ["mean_pool_linear_hybrid", "gated_attention_mil", "edge_aware_transformer"]
        if args.smoke_test
        else [*DEEP_MODELS_6, "mean_pool_linear_hybrid", "mean_pool_mlp_hybrid"]
    )

    train_ds, val_ds, test_ds = _make_fixed_datasets(ctx, args.max_patches, args.seed)
    genes = ctx["target_genes"]
    gene_names = ctx["target_gene_names"]
    gene_types = ctx["target_gene_types"]

    per_run_records: List[Dict[str, Any]] = []
    for seed in seeds:
        for model_name in models_to_eval:
            cache_file = cache_dir / f"{model_name}__seed{seed}.json"
            if not args.no_resume and cache_file.is_file():
                logger.info("[multiseed] Resuming %s seed=%d", model_name, seed)
                per_run_records.append(json.loads(cache_file.read_text(encoding="utf-8")))
                continue

            logger.info("[multiseed] Training %s (seed=%d)...", model_name, seed)
            set_random_seeds(seed)
            train_ds.rng = np.random.default_rng(seed)
            g = torch.Generator().manual_seed(seed)
            train_loader = DataLoader(
                train_ds,
                batch_size=args.batch_size,
                shuffle=True,
                drop_last=_drop_last_for_batchnorm(len(train_ds), args.batch_size),
                collate_fn=collate_bag,
                generator=g,
            )
            val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_bag)
            test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_bag)
            _cleanup_gpu()

            model = build_control_or_deep_model(
                model_name, ctx["feature_dim"], len(genes), ctx["y_train_mean"]
            )
            best_r_state, _, train_meta = train_model_with_dual_selection(
                model,
                train_loader,
                val_loader,
                device,
                epochs=args.epochs,
                lr=args.lr,
                weight_decay=args.weight_decay,
                loss_mode="hybrid",
                model_label=f"{model_name}_s{seed}",
            )
            model.load_state_dict(best_r_state)
            preds_np, targets_np = predict_any_loader(model, test_loader, device)
            metrics_dict, _ = _summarize_full_metrics(preds_np, targets_np, genes, gene_names, gene_types)

            rec = {
                "model": model_name,
                "seed": int(seed),
                "best_val_r_epoch": int(train_meta["best_val_r_epoch"]),
                "best_val_median_r": float(train_meta["best_val_median_r"]),
                "training_seconds": float(train_meta["training_seconds"]),
                **metrics_dict,
            }
            _atomic_write_json(cache_file, rec)
            per_run_records.append(rec)

            del model, best_r_state
            _cleanup_gpu()

    df_runs = pd.DataFrame(per_run_records)
    agg_rows: List[Dict[str, Any]] = []
    agg_dict: Dict[str, Any] = {}
    for model_name in models_to_eval:
        sub = df_runs[df_runs["model"] == model_name].sort_values("seed")
        if sub.empty:
            continue
        med_rs = sub["median_pearson_r"].to_numpy(dtype=np.float64)
        mean_rs = sub["mean_pearson_r"].to_numpy(dtype=np.float64)
        med_rhos = sub["median_spearman_rho"].to_numpy(dtype=np.float64)
        fdrs = sub["significant_genes_fdr05"].to_numpy(dtype=np.float64)
        r2s = sub["mean_r2"].to_numpy(dtype=np.float64)
        row = {
            "model": model_name,
            "n_seeds": int(len(sub)),
            "seeds": [int(s) for s in sub["seed"].tolist()],
            "median_pearson_r_mean": float(np.mean(med_rs)),
            "median_pearson_r_std": float(np.std(med_rs, ddof=1)) if len(med_rs) > 1 else 0.0,
            "median_pearson_r_min": float(np.min(med_rs)),
            "median_pearson_r_max": float(np.max(med_rs)),
            "mean_pearson_r_mean": float(np.mean(mean_rs)),
            "mean_pearson_r_std": float(np.std(mean_rs, ddof=1)) if len(mean_rs) > 1 else 0.0,
            "median_spearman_rho_mean": float(np.mean(med_rhos)),
            "median_spearman_rho_std": float(np.std(med_rhos, ddof=1)) if len(med_rhos) > 1 else 0.0,
            "significant_genes_fdr05_mean": float(np.mean(fdrs)),
            "significant_genes_fdr05_std": float(np.std(fdrs, ddof=1)) if len(fdrs) > 1 else 0.0,
            "mean_r2_mean": float(np.mean(r2s)),
            "mean_r2_std": float(np.std(r2s, ddof=1)) if len(r2s) > 1 else 0.0,
            "per_seed_median_r": [float(x) for x in med_rs],
        }
        agg_rows.append(row)
        agg_dict[model_name] = row

    summary = {"seeds": seeds, "models": agg_dict, "runs": per_run_records}
    _atomic_write_json(out_dir / "multiseed_summary.json", summary)
    _atomic_write_csv(out_dir / "multiseed_table.csv", pd.DataFrame(agg_rows))
    return summary


def _split_outer_train_by_hospital(
    outer_train_recs: List[Dict[str, Any]],
    val_fraction: float = 0.15,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Partition outer-train records into hospital-disjoint inner_train and inner_val.
    Never leaks any hospital code across inner_train / inner_val when >= 2 hospitals exist.
    """
    tss_to_recs: Dict[str, List[Dict[str, Any]]] = {}
    for rec in outer_train_recs:
        tss = extract_tss_code(rec["patient_barcode"])
        tss_to_recs.setdefault(tss, []).append(rec)

    if len(tss_to_recs) < 2:
        n_val = max(1, int(round(len(outer_train_recs) * val_fraction)))
        return outer_train_recs[:-n_val], outer_train_recs[-n_val:]

    # Choose held-out inner validation hospitals to land cleanly near target val_fraction
    target_val_n = max(2, int(round(len(outer_train_recs) * val_fraction)))
    sorted_sites = sorted(tss_to_recs.items(), key=lambda kv: (len(kv[1]), kv[0]))
    inner_val_tss: set = set()
    val_count = 0
    for site, recs in sorted_sites:
        if val_count >= target_val_n:
            break
        # Leave at least 1 hospital for inner_train
        if len(inner_val_tss) + 1 >= len(tss_to_recs):
            break
        if len(outer_train_recs) - (val_count + len(recs)) < 4:
            continue
        inner_val_tss.add(site)
        val_count += len(recs)

    if not inner_val_tss:
        inner_val_tss.add(sorted_sites[0][0])

    inner_tr = [r for r in outer_train_recs if extract_tss_code(r["patient_barcode"]) not in inner_val_tss]
    inner_va = [r for r in outer_train_recs if extract_tss_code(r["patient_barcode"]) in inner_val_tss]
    return inner_tr, inner_va


def run_group_kfold_stage(
    ctx: Dict[str, Any],
    args: argparse.Namespace,
    out_dir: Path,
    device: torch.device,
    logger: logging.Logger,
) -> Dict[str, Any]:
    """Run hospital-disjoint 5-fold GroupKFold across RidgeCV, MeanPoolLinear, GatedMIL, Patch-GCN, Edge-Aware."""
    cache_dir = out_dir / "group_kfold_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    cohort_patients = ctx["cohort_patients"]
    patient_to_record = ctx["patient_to_record"]
    candidate_expr_df = ctx["candidate_expr_df"]
    gene_meta = ctx["gene_meta"]

    aligned_patients = [p for p in cohort_patients if p in candidate_expr_df.columns]
    groups = np.array([extract_tss_code(p) for p in aligned_patients])
    n_unique_tss = len(set(groups.tolist()))
    if n_unique_tss < 3:
        raise ValueError(f"GroupKFold requires >= 3 unique TSS hospitals, found {n_unique_tss}")

    n_splits = min(3 if args.smoke_test else 5, n_unique_tss)
    models_to_run = (
        ["ridge_cv_tuned", "mean_pool_linear_hybrid", "edge_aware_transformer"]
        if args.smoke_test
        else list(GROUP_KFOLD_MODELS)
    )

    gkf = GroupKFold(n_splits=n_splits)
    dummy_x = np.arange(len(aligned_patients))

    fold_summaries: List[Dict[str, Any]] = []
    all_model_rows: List[Dict[str, Any]] = []

    for fold_idx, (tr_idx, te_idx) in enumerate(gkf.split(dummy_x, groups=groups), start=1):
        outer_train_pids = [aligned_patients[int(i)] for i in tr_idx]
        outer_test_pids = [aligned_patients[int(i)] for i in te_idx]
        outer_train_recs = [patient_to_record[p] for p in outer_train_pids]
        outer_test_recs = [patient_to_record[p] for p in outer_test_pids]

        inner_train_recs, inner_val_recs = _split_outer_train_by_hospital(outer_train_recs, val_fraction=0.15)
        inner_train_pids = {r["patient_barcode"] for r in inner_train_recs}
        inner_val_pids = {r["patient_barcode"] for r in inner_val_recs}
        outer_test_set = set(outer_test_pids)

        # Explicit leakage guards on patients and hospital TSS codes
        if not inner_train_pids.isdisjoint(inner_val_pids):
            raise AssertionError(f"Fold {fold_idx}: patient overlap between inner_train and inner_val")
        if not set(outer_train_pids).isdisjoint(outer_test_set):
            raise AssertionError(f"Fold {fold_idx}: patient overlap between outer_train and outer_test")

        tr_tss = {extract_tss_code(p) for p in inner_train_pids}
        va_tss = {extract_tss_code(p) for p in inner_val_pids}
        te_tss = {extract_tss_code(p) for p in outer_test_pids}
        if not set(outer_train_pids) == (inner_train_pids | inner_val_pids):
            raise AssertionError(f"Fold {fold_idx}: inner split must partition outer_train")
        if not (tr_tss | va_tss).isdisjoint(te_tss):
            raise AssertionError(f"Fold {fold_idx}: hospital TSS leak into outer_test")
        if len(tr_tss) >= 1 and len(va_tss) >= 1 and len(set(groups[tr_idx])) >= 2 and not tr_tss.isdisjoint(va_tss):
            raise AssertionError(f"Fold {fold_idx}: hospital TSS leak between inner_train and inner_val")

        target_genes, target_gene_names, target_gene_types = select_target_genes_zero_leakage(
            candidate_expr_df, gene_meta, inner_train_pids, args.n_genes, logger
        )
        fold_expr_df = candidate_expr_df.loc[target_genes]
        feat_mean, feat_std = compute_patch_normalization_stats(inner_train_recs)
        _, Y_inner_tr = compute_weighted_mean_features_and_targets(inner_train_recs, fold_expr_df)
        y_inner_mean = Y_inner_tr.mean(axis=0).astype(np.float32)

        inner_tr_ds = SlideFeatureDataset(
            inner_train_recs, fold_expr_df, max_patches=args.max_patches,
            feat_mean=feat_mean, feat_std=feat_std, cache_in_memory=True,
            is_train=True, seed=args.seed + fold_idx,
        )
        inner_va_ds = SlideFeatureDataset(
            inner_val_recs, fold_expr_df, max_patches=args.max_patches,
            feat_mean=feat_mean, feat_std=feat_std, cache_in_memory=True,
            is_train=False, seed=args.seed + fold_idx,
        )
        outer_te_ds = SlideFeatureDataset(
            outer_test_recs, fold_expr_df, max_patches=args.max_patches,
            feat_mean=feat_mean, feat_std=feat_std, cache_in_memory=True,
            is_train=False, seed=args.seed + fold_idx,
        )

        fold_results: Dict[str, Any] = {
            "fold": int(fold_idx),
            "n_inner_train": len(inner_train_recs),
            "n_inner_val": len(inner_val_recs),
            "n_outer_train": len(outer_train_recs),
            "n_outer_test": len(outer_test_recs),
            "n_genes": len(target_genes),
            "inner_train_tss": sorted(tr_tss),
            "inner_val_tss": sorted(va_tss),
            "held_out_tss": sorted(te_tss),
            "models": {},
        }

        for model_name in models_to_run:
            cache_file = cache_dir / f"fold{fold_idx}_{model_name}.json"
            if not args.no_resume and cache_file.is_file():
                logger.info("[group_kfold] Resuming fold=%d model=%s", fold_idx, model_name)
                cached_row = json.loads(cache_file.read_text(encoding="utf-8"))
                fold_results["models"][model_name] = cached_row
                all_model_rows.append({"fold": fold_idx, "model": model_name, **cached_row})
                continue

            logger.info(
                "[group_kfold] Fold %d/%d | %s | Tr=%d (%d TSS), Val=%d (%d TSS), Te=%d (%d TSS)",
                fold_idx, n_splits, model_name,
                len(inner_train_recs), len(tr_tss), len(inner_val_recs), len(va_tss), len(outer_test_recs), len(te_tss),
            )
            t0 = time.time()
            if model_name == "ridge_cv_tuned":
                X_tr_lin, Y_tr_lin = compute_weighted_mean_features_and_targets(outer_train_recs, fold_expr_df)
                X_te_lin, Y_te_lin = compute_weighted_mean_features_and_targets(outer_test_recs, fold_expr_df)
                lin_mdl = LinearBaseline(
                    model_type="ridge_cv",
                    alphas=np.logspace(-1, 5, 25),
                    normalize_features=True,
                )
                lin_mdl.fit(X_tr_lin, Y_tr_lin)
                preds_np = lin_mdl.predict(X_te_lin).astype(np.float32)
                targets_np = Y_te_lin.astype(np.float32)
                extra = {"training_seconds": round(time.time() - t0, 2), "fit_split": "outer_train"}
            else:
                set_random_seeds(args.seed + fold_idx)
                inner_tr_ds.rng = np.random.default_rng(args.seed + fold_idx)
                g = torch.Generator().manual_seed(args.seed + fold_idx)
                tr_loader = DataLoader(
                    inner_tr_ds,
                    batch_size=args.batch_size,
                    shuffle=True,
                    drop_last=_drop_last_for_batchnorm(len(inner_tr_ds), args.batch_size),
                    collate_fn=collate_bag,
                    generator=g,
                )
                va_loader = DataLoader(inner_va_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_bag)
                te_loader = DataLoader(outer_te_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_bag)
                _cleanup_gpu()

                model = build_control_or_deep_model(
                    model_name, ctx["feature_dim"], len(target_genes), y_inner_mean
                )
                best_r_state, _, train_meta = train_model_with_dual_selection(
                    model,
                    tr_loader,
                    va_loader,
                    device,
                    epochs=args.epochs,
                    lr=args.lr,
                    weight_decay=args.weight_decay,
                    loss_mode="hybrid",
                    model_label=f"gkf{fold_idx}_{model_name}",
                )
                model.load_state_dict(best_r_state)
                preds_np, targets_np = predict_any_loader(model, te_loader, device)
                extra = {
                    "training_seconds": float(train_meta["training_seconds"]),
                    "best_val_r_epoch": int(train_meta["best_val_r_epoch"]),
                    "best_val_median_r": float(train_meta["best_val_median_r"]),
                    "fit_split": "inner_train_early_stop_inner_val",
                }
                del model, best_r_state
                _cleanup_gpu()

            metrics_dict, _ = _summarize_full_metrics(
                preds_np, targets_np, target_genes, target_gene_names, target_gene_types
            )
            row = {**metrics_dict, **extra}
            _atomic_write_json(cache_file, row)
            fold_results["models"][model_name] = row
            all_model_rows.append({"fold": fold_idx, "model": model_name, **row})

        fold_summaries.append(fold_results)

    df_all = pd.DataFrame(all_model_rows)
    agg: Dict[str, Any] = {}
    for model_name in models_to_run:
        sub = df_all[df_all["model"] == model_name].sort_values("fold")
        if sub.empty:
            continue
        vals = sub["median_pearson_r"].to_numpy(dtype=np.float64)
        mean_rs = sub["mean_pearson_r"].to_numpy(dtype=np.float64)
        fdrs = sub["significant_genes_fdr05"].to_numpy(dtype=np.float64)
        r2s = sub["mean_r2"].to_numpy(dtype=np.float64)
        agg[model_name] = {
            "n_folds": int(len(sub)),
            "fold_median_r": [float(v) for v in vals],
            "mean_fold_median_r": float(np.mean(vals)),
            "std_fold_median_r": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
            "mean_fold_mean_r": float(np.mean(mean_rs)),
            "mean_fold_fdr05": float(np.mean(fdrs)),
            "mean_fold_r2": float(np.mean(r2s)),
        }

    # Fold-level comparison against RidgeCV
    paired_fold_deltas: Dict[str, Any] = {}
    if "ridge_cv_tuned" in agg:
        ridge_vals = np.asarray(agg["ridge_cv_tuned"]["fold_median_r"], dtype=np.float64)
        for m_name in models_to_run:
            if m_name == "ridge_cv_tuned" or m_name not in agg:
                continue
            m_vals = np.asarray(agg[m_name]["fold_median_r"], dtype=np.float64)
            deltas = m_vals - ridge_vals
            paired_fold_deltas[f"{m_name}_minus_ridge_cv_tuned"] = {
                "fold_deltas": [float(x) for x in deltas],
                "mean_delta": float(np.mean(deltas)),
                "std_delta": float(np.std(deltas, ddof=1)) if len(deltas) > 1 else 0.0,
                "folds_beating_ridge": int(np.sum(deltas > 0)),
                "n_folds": int(len(deltas)),
            }

    summary = {
        "n_unique_tss": int(n_unique_tss),
        "n_splits": int(n_splits),
        "models_summary": agg,
        "paired_vs_ridge": paired_fold_deltas,
        "folds": fold_summaries,
    }
    _atomic_write_json(out_dir / "deep_group_kfold.json", summary)
    _atomic_write_csv(out_dir / "deep_group_kfold.csv", df_all)
    return summary


def run_bootstrap_stage(
    args: argparse.Namespace,
    out_dir: Path,
    logger: logging.Logger,
) -> Dict[str, Any]:
    """Compute patient-level bootstrap 95% CIs and paired patient-swap permutation tests."""
    ci_rows: List[Dict[str, Any]] = []
    pairwise_comparisons: List[Dict[str, Any]] = []

    # 1. Standardized COAD 20x (v4 + Sprint 2 loss controls when aligned)
    v4_npz = Path(args.v4_dir) / "test_predictions.npz" if args.v4_dir else None
    ctrl_npz = out_dir / "loss_controls_predictions.npz"

    def _load_arm_npz(path: Optional[Path]):
        if path is None or not path.is_file():
            return None, None, None, {}
        with np.load(path, allow_pickle=False) as nf:
            pts = [str(x) for x in nf["patients"]] if "patients" in nf.files else []
            gns = [str(x) for x in nf["genes"]] if "genes" in nf.files else []
            y = nf["targets"].astype(np.float64) if "targets" in nf.files else None
            preds_map = {k[: -len("_preds")]: nf[k].astype(np.float64) for k in nf.files if k.endswith("_preds")}
        return pts, gns, y, preds_map

    pts_v4, gns_v4, y_v4, preds_v4 = _load_arm_npz(v4_npz)
    pts_ctrl, gns_ctrl, y_ctrl, preds_ctrl = _load_arm_npz(ctrl_npz)

    arm_bundles: List[Tuple[str, Optional[np.ndarray], Dict[str, np.ndarray]]] = []
    if (
        y_v4 is not None
        and y_ctrl is not None
        and bool(pts_v4)
        and bool(gns_v4)
        and y_v4.shape == y_ctrl.shape
        and pts_v4 == pts_ctrl
        and gns_v4 == gns_ctrl
        and np.allclose(y_v4, y_ctrl, atol=1e-4)
    ):
        combined = {**preds_v4, **preds_ctrl}
        arm_bundles.append(("coad_20x", y_v4, combined))
    else:
        if y_ctrl is not None and preds_ctrl:
            arm_bundles.append(("coad_20x_controls", y_ctrl, preds_ctrl))
        if y_v4 is not None and preds_v4:
            arm_bundles.append(("coad_20x_v4", y_v4, preds_v4))

    pairs = [
        ("edge_aware_transformer", "ridge_cv_tuned"),
        ("edge_aware_transformer", "mean_pool_linear_hybrid"),
        ("edge_aware_transformer", "mean_pool_mlp_hybrid"),
        ("edge_aware_transformer", "gated_attention_mil"),
        ("edge_aware_transformer", "patch_gcn_network"),
        ("edge_aware_transformer_mse_val_loss", "ridge_cv_tuned"),
        ("edge_aware_transformer_mse_val_r", "ridge_cv_tuned"),
        ("mean_pool_linear_hybrid", "ridge_cv_tuned"),
        ("mean_pool_mlp_hybrid", "ridge_cv_tuned"),
    ]
    for arm_label, targets_arm, preds_arm in arm_bundles:
        logger.info("[bootstrap] Computing patient CIs across %d %s models (N=%d)...", len(preds_arm), arm_label, len(targets_arm))
        for m_name, preds in sorted(preds_arm.items()):
            ci = patient_bootstrap_ci(preds, targets_arm, n_boot=args.n_boot, seed=args.seed)
            ci_rows.append({"cohort_arm": arm_label, "model": m_name, **ci})

        for model_a, model_b in pairs:
            if model_a in preds_arm and model_b in preds_arm:
                res = paired_patient_bootstrap_and_swap(
                    preds_arm[model_a],
                    preds_arm[model_b],
                    targets_arm,
                    n_boot=args.n_boot,
                    n_perm=args.n_perm,
                    seed=args.seed,
                )
                pairwise_comparisons.append({
                    "cohort_arm": arm_label,
                    "model_a": model_a,
                    "model_b": model_b,
                    **res,
                })

    # 2. Native v3 COAD comparison
    v3_npz = Path(args.v3_dir) / "test_predictions.npz" if args.v3_dir else None
    if v3_npz is not None and v3_npz.is_file():
        with np.load(v3_npz, allow_pickle=False) as nf:
            y_v3 = nf["targets"].astype(np.float64)
            v3_models = {k[: -len("_preds")]: nf[k].astype(np.float64) for k in nf.files if k.endswith("_preds")}
        for m_name in ("edge_aware_transformer", "ridge_cv_tuned", "gated_attention_mil", "patch_gcn_network"):
            if m_name in v3_models:
                ci = patient_bootstrap_ci(v3_models[m_name], y_v3, n_boot=args.n_boot, seed=args.seed)
                ci_rows.append({"cohort_arm": "coad_native_v3", "model": m_name, **ci})
        if "edge_aware_transformer" in v3_models and "ridge_cv_tuned" in v3_models:
            res = paired_patient_bootstrap_and_swap(
                v3_models["edge_aware_transformer"],
                v3_models["ridge_cv_tuned"],
                y_v3,
                n_boot=args.n_boot,
                n_perm=args.n_perm,
                seed=args.seed,
            )
            pairwise_comparisons.append({
                "cohort_arm": "coad_native_v3",
                "model_a": "edge_aware_transformer",
                "model_b": "ridge_cv_tuned",
                **res,
            })

    # 3. Existing LUAD / BRCA multitissue arms if present
    mt_root = Path(args.multitissue_dir) if args.multitissue_dir else None
    if mt_root is not None and mt_root.is_dir():
        for arm_dir in sorted(p for p in mt_root.iterdir() if p.is_dir()):
            cand_npz = arm_dir / "test_predictions.npz"
            preds_files = [cand_npz] if cand_npz.is_file() else sorted(arm_dir.glob("*test_predictions.npz"))
            if not preds_files:
                continue
            with np.load(preds_files[0], allow_pickle=False) as nf:
                y_mt = nf["targets"].astype(np.float64)
                mt_models = {k[: -len("_preds")]: nf[k].astype(np.float64) for k in nf.files if k.endswith("_preds")}
            for m_name in ("ridge_cv_tuned", "gated_attention_mil", "patch_gcn_network", "edge_aware_transformer"):
                if m_name in mt_models:
                    ci = patient_bootstrap_ci(mt_models[m_name], y_mt, n_boot=args.n_boot, seed=args.seed)
                    ci_rows.append({"cohort_arm": arm_dir.name, "model": m_name, **ci})
            if "ridge_cv_tuned" in mt_models:
                for deep_k in ("edge_aware_transformer", "patch_gcn_network", "gated_attention_mil"):
                    if deep_k in mt_models:
                        res = paired_patient_bootstrap_and_swap(
                            mt_models[deep_k],
                            mt_models["ridge_cv_tuned"],
                            y_mt,
                            n_boot=args.n_boot,
                            n_perm=args.n_perm,
                            seed=args.seed,
                        )
                        pairwise_comparisons.append({
                            "cohort_arm": arm_dir.name,
                            "model_a": deep_k,
                            "model_b": "ridge_cv_tuned",
                            **res,
                        })

    summary = {
        "n_boot": int(args.n_boot),
        "n_perm": int(args.n_perm),
        "model_cis": ci_rows,
        "pairwise_comparisons": pairwise_comparisons,
    }
    _atomic_write_json(out_dir / "patient_bootstrap_stats.json", summary)
    _atomic_write_csv(out_dir / "patient_bootstrap_table.csv", pd.DataFrame(ci_rows))
    if pairwise_comparisons:
        _atomic_write_csv(out_dir / "patient_pairwise_swap_table.csv", pd.DataFrame(pairwise_comparisons))
    return summary


def _lookup_ensembl_chromosomes(
    gene_ids: Sequence[str],
    cache_path: Path,
    logger: logging.Logger,
) -> Dict[str, Dict[str, Any]]:
    """
    Fetch authentic GRCh38 chromosome & strand metadata for Ensembl IDs from
    Ensembl REST (cached locally so subsequent runs stay offline-deterministic).
    """
    cached: Dict[str, Dict[str, Any]] = {}
    if cache_path.is_file():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
        except Exception:
            cached = {}

    stripped = [str(g).split(".")[0] for g in gene_ids]
    missing = [g for g in dict.fromkeys(stripped) if g.startswith("ENSG") and g not in cached]
    if missing:
        chunk_size = 400
        for start in range(0, len(missing), chunk_size):
            chunk = missing[start : start + chunk_size]
            try:
                resp = requests.post(
                    "https://rest.ensembl.org/lookup/id",
                    headers={"Content-Type": "application/json", "Accept": "application/json"},
                    json={"ids": chunk},
                    timeout=15,
                )
                if resp.ok:
                    data = resp.json()
                    for gid_base, info in data.items():
                        if isinstance(info, dict):
                            cached[gid_base] = {
                                "chr": str(info.get("seq_region_name", "")),
                                "strand": int(info.get("strand", 0)) if info.get("strand") is not None else None,
                                "start": info.get("start"),
                                "end": info.get("end"),
                                "display_name": info.get("display_name"),
                            }
            except Exception as exc:
                logger.warning("[forensics] Ensembl REST lookup unavailable (%s); continuing gracefully.", exc)
                break
        if cached:
            _atomic_write_json(cache_path, cached)

    return cached


def _audit_cd68_mpdu1_star_counts(
    patient_to_record: Dict[str, Dict[str, Any]],
    expression_dir: Path,
) -> Dict[str, Any]:
    """Read raw STAR unstranded, stranded_first, stranded_second, and TPM for CD68 & MPDU1."""
    cols = ["gene_id", "gene_name", "unstranded", "stranded_first", "stranded_second", "tpm_unstranded"]
    cd68_rows, mpdu1_rows = [], []
    cd68_ranks: List[int] = []

    for pid in sorted(patient_to_record.keys()):
        rna_path = expression_dir / patient_to_record[pid]["rna_filename"]
        df = pd.read_csv(
            rna_path,
            sep="\t",
            comment="#",
            usecols=lambda c: c in set(cols),
        )
        df = df[~df["gene_id"].astype(str).str.startswith("N_")].copy()
        if "gene_name" not in df.columns or "tpm_unstranded" not in df.columns:
            continue

        # Compute CD68 rank among all GENCODE genes in sample
        sub_cd68 = df[df["gene_name"] == "CD68"]
        if not sub_cd68.empty:
            row = sub_cd68.iloc[0]
            tpm_val = float(row["tpm_unstranded"])
            rank = int((df["tpm_unstranded"].astype(float) > tpm_val).sum()) + 1
            cd68_ranks.append(rank)
            cd68_rows.append({
                "unstranded": float(row.get("unstranded", np.nan)),
                "stranded_first": float(row.get("stranded_first", np.nan)),
                "stranded_second": float(row.get("stranded_second", np.nan)),
                "tpm_unstranded": tpm_val,
            })

        sub_mpdu1 = df[df["gene_name"] == "MPDU1"]
        if not sub_mpdu1.empty:
            row_m = sub_mpdu1.iloc[0]
            mpdu1_rows.append({
                "unstranded": float(row_m.get("unstranded", np.nan)),
                "stranded_first": float(row_m.get("stranded_first", np.nan)),
                "stranded_second": float(row_m.get("stranded_second", np.nan)),
                "tpm_unstranded": float(row_m.get("tpm_unstranded", np.nan)),
            })

    def _summarize_star(recs: List[Dict[str, float]]) -> Dict[str, Any]:
        if not recs:
            return {"found": False, "n_patients": 0}
        rdf = pd.DataFrame(recs)
        out: Dict[str, Any] = {"found": True, "n_patients": int(len(rdf))}
        for col in ("unstranded", "stranded_first", "stranded_second", "tpm_unstranded"):
            vals = rdf[col].dropna().to_numpy(dtype=np.float64)
            if len(vals):
                out[f"{col}_median"] = float(np.median(vals))
                out[f"{col}_mean"] = float(np.mean(vals))
                out[f"{col}_pct_zero"] = float(100.0 * np.mean(vals == 0.0))
        return out

    res = {
        "CD68": _summarize_star(cd68_rows),
        "MPDU1": _summarize_star(mpdu1_rows),
        "CD68_median_tpm_rank_across_all_gencode_genes": float(np.median(cd68_ranks)) if cd68_ranks else None,
        "genomic_orientation_note": (
            "Both CD68 (ENSG00000129226, chr17:7,579,510-7,582,515) and MPDU1 "
            "(ENSG00000129255, chr17:7,583,214-7,594,419) sit on the same (+) sense "
            "strand; overlapping/readthrough GENCODE transcripts cause STAR --quantMode "
            "GeneCounts ambiguity (N_ambiguous), collapsing CD68 counts in both unstranded "
            "and stranded columns."
        ),
    }
    return res


def run_forensics_stage(
    ctx: Dict[str, Any],
    args: argparse.Namespace,
    out_dir: Path,
    logger: logging.Logger,
    gene_chr_map: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Run transcriptomics & biology forensics:
      1. Pure top-1,000 variance vs forced 65-gene panel & subset evaluation
      2. Raw STAR CD68 vs MPDU1 unstranded + stranded audit
      3. Autosomal-only & train-z-scored target sensitivity
      4. CAMERA VIF-corrected pathway & domain enrichment
    """
    candidate_expr_df = ctx["candidate_expr_df"]
    gene_meta = ctx["gene_meta"]
    train_pids = ctx["train_pids"]
    train_records = ctx["train_records"]
    test_records = ctx["test_records"]
    target_genes = ctx["target_genes"]
    target_gene_names = ctx["target_gene_names"]
    target_gene_types = ctx["target_gene_types"]

    # 1. Pure top-N variance gene list vs forced panel decomposition
    train_cols = [p for p in candidate_expr_df.columns if p in train_pids]
    train_var = candidate_expr_df[train_cols].var(axis=1, ddof=1)
    pc_ranked = [
        gid for gid in train_var.sort_values(ascending=False).index.tolist()
        if gene_meta.get(gid, {}).get("gene_type") == "protein_coding"
        or (gene_meta.get(gid, {}).get("gene_name") == "IGKC" and gene_meta.get(gid, {}).get("gene_type") == "IG_C_gene")
    ]
    pure_top_n = pc_ranked[: len(target_genes)]
    pure_set = set(pure_top_n)

    panel_set_syms = set(CURATED_BIOLOGICAL_PANEL)
    core_23_syms = {g for spec in BIOLOGICAL_HYPOTHESES.values() for g in spec["genes"]}
    natural_panel_gids = [g for g in target_genes if gene_meta[g]["gene_name"] in panel_set_syms and g in pure_set]
    forced_panel_gids = [g for g in target_genes if gene_meta[g]["gene_name"] in panel_set_syms and g not in pure_set]
    non_panel_fill_gids = [g for g in target_genes if gene_meta[g]["gene_name"] not in panel_set_syms]
    core_23_natural = [
        gene_meta[g]["gene_name"]
        for g in target_genes
        if gene_meta[g]["gene_name"] in core_23_syms and g in pure_set
    ]

    # Fit RidgeCV on pure_top_n vs v4 targets
    pure_expr_df = candidate_expr_df.loc[pure_top_n]
    X_tr_p, Y_tr_p = compute_weighted_mean_features_and_targets(train_records, pure_expr_df)
    X_te_p, Y_te_p = compute_weighted_mean_features_and_targets(test_records, pure_expr_df)
    ridge_pure = LinearBaseline(model_type="ridge_cv", alphas=np.logspace(-1, 5, 25), normalize_features=True)
    ridge_pure.fit(X_tr_p, Y_tr_p)
    preds_pure = ridge_pure.predict(X_te_p).astype(np.float32)
    pure_metrics, pure_df_eval = _summarize_full_metrics(
        preds_pure,
        Y_te_p.astype(np.float32),
        pure_top_n,
        [gene_meta[g]["gene_name"] for g in pure_top_n],
        [gene_meta[g]["gene_type"] for g in pure_top_n],
    )

    # Subset evaluations on existing v4 (20x) predictions only when (patients, genes) match active cohort
    subset_breakdown: Dict[str, Any] = {}
    v4_npz = Path(args.v4_dir) / "test_predictions.npz" if args.v4_dir else None
    v4_preds: Dict[str, np.ndarray] = {}
    v4_targets: Optional[np.ndarray] = None
    v4_genes: List[str] = list(target_genes)
    expected_test_pts = [r["patient_barcode"] for r in test_records]
    if v4_npz is not None and v4_npz.is_file():
        with np.load(v4_npz, allow_pickle=False) as nf:
            npz_genes = [str(x) for x in nf["genes"]]
            npz_pts = [str(x) for x in nf["patients"]]
            if npz_genes == target_genes and npz_pts == expected_test_pts:
                v4_targets = nf["targets"].astype(np.float64)
                v4_genes = npz_genes
                for k in nf.files:
                    if k.endswith("_preds"):
                        v4_preds[k[: -len("_preds")]] = nf[k].astype(np.float64)
            else:
                logger.warning(
                    "[forensics] Skipping %s (shape/panel %dx%d != active %dx%d).",
                    v4_npz, len(npz_pts), len(npz_genes), len(expected_test_pts), len(target_genes),
                )

    gid_to_v4_idx = {g: i for i, g in enumerate(v4_genes)}
    if v4_targets is not None and v4_preds:
        from src.stats_eval import vectorized_pearson_r

        subset_masks = {
            "all_evaluated": list(range(len(v4_genes))),
            "non_panel_fill": [gid_to_v4_idx[g] for g in non_panel_fill_gids if g in gid_to_v4_idx],
            "curated_panel_all": [gid_to_v4_idx[g] for g in natural_panel_gids + forced_panel_gids if g in gid_to_v4_idx],
            "curated_panel_natural": [gid_to_v4_idx[g] for g in natural_panel_gids if g in gid_to_v4_idx],
            "curated_panel_forced_only": [gid_to_v4_idx[g] for g in forced_panel_gids if g in gid_to_v4_idx],
            "overlap_with_pure_top_n": [gid_to_v4_idx[g] for g in v4_genes if g in pure_set],
        }
        for sub_name, idxs in subset_masks.items():
            if not idxs:
                continue
            subset_breakdown[sub_name] = {"n_genes": int(len(idxs)), "models": {}}
            y_sub = v4_targets[:, idxs]
            for m_name in ("ridge_cv_tuned", "edge_aware_transformer", "gated_attention_mil", "patch_gcn_network"):
                if m_name in v4_preds:
                    r_sub = vectorized_pearson_r(v4_preds[m_name][:, idxs], y_sub)
                    subset_breakdown[sub_name]["models"][m_name] = {
                        "median_r": float(np.median(r_sub)),
                        "mean_r": float(np.mean(r_sub)),
                    }

    # 2. CD68 & MPDU1 STAR raw quantification audit
    cd68_mpdu1 = _audit_cd68_mpdu1_star_counts(ctx["patient_to_record"], Path(args.expression_dir))

    # 3. Autosomal sensitivity & z-scored target sensitivity
    if gene_chr_map is None:
        gene_chr_map = _lookup_ensembl_chromosomes(
            v4_genes, out_dir / "ensembl_grch38_gene_lookup.json", logger
        )
    autosomal_chrs = {str(c) for c in range(1, 23)}
    non_autosomal_gids = [
        g for g in v4_genes
        if gene_chr_map.get(g.split(".")[0], {}).get("chr", "") in {"X", "Y", "MT", "M"}
    ]
    autosomal_idxs = [
        i for i, g in enumerate(v4_genes)
        if gene_chr_map.get(g.split(".")[0], {}).get("chr", "") in autosomal_chrs
    ]
    autosomal_sensitivity: Dict[str, Any] = {
        "n_annotated_genes": int(sum(1 for g in v4_genes if g.split(".")[0] in gene_chr_map)),
        "n_autosomal": int(len(autosomal_idxs)),
        "n_non_autosomal_xy_mt": int(len(non_autosomal_gids)),
        "non_autosomal_symbols": [gene_meta.get(g, {}).get("gene_name", g) for g in non_autosomal_gids],
        "models": {},
    }
    if autosomal_idxs and v4_targets is not None and v4_preds:
        from src.stats_eval import vectorized_pearson_r

        y_auto = v4_targets[:, autosomal_idxs]
        for m_name in ("ridge_cv_tuned", "edge_aware_transformer", "gated_attention_mil"):
            if m_name in v4_preds:
                r_auto = vectorized_pearson_r(v4_preds[m_name][:, autosomal_idxs], y_auto)
                autosomal_sensitivity["models"][m_name] = {
                    "all_median_r": float(np.median(vectorized_pearson_r(v4_preds[m_name], v4_targets))),
                    "autosomal_median_r": float(np.median(r_auto)),
                }

    # Z-scored targets RidgeCV sensitivity
    X_tr_v4, Y_tr_v4 = compute_weighted_mean_features_and_targets(train_records, ctx["full_expr_df"])
    X_te_v4, Y_te_v4 = compute_weighted_mean_features_and_targets(test_records, ctx["full_expr_df"])
    y_mu = Y_tr_v4.mean(axis=0, keepdims=True)
    y_sd = np.clip(Y_tr_v4.std(axis=0, ddof=1, keepdims=True), 1e-6, None)
    ridge_raw = LinearBaseline(model_type="ridge_cv", alphas=np.logspace(-1, 5, 25), normalize_features=True)
    ridge_raw.fit(X_tr_v4, Y_tr_v4)
    preds_raw = ridge_raw.predict(X_te_v4)
    raw_metrics, _ = _summarize_full_metrics(preds_raw, Y_te_v4, target_genes, target_gene_names, target_gene_types)

    ridge_z = LinearBaseline(model_type="ridge_cv", alphas=np.logspace(-1, 5, 25), normalize_features=True)
    ridge_z.fit(X_tr_v4, (Y_tr_v4 - y_mu) / y_sd)
    preds_z = ridge_z.predict(X_te_v4)
    z_metrics, _ = _summarize_full_metrics(
        preds_z, ((Y_te_v4 - y_mu) / y_sd).astype(np.float32), target_genes, target_gene_names, target_gene_types
    )

    if autosomal_idxs:
        ridge_auto = LinearBaseline(model_type="ridge_cv", alphas=np.logspace(-1, 5, 25), normalize_features=True)
        ridge_auto.fit(X_tr_v4, Y_tr_v4[:, autosomal_idxs])
        preds_auto = ridge_auto.predict(X_te_v4)
        auto_refit_metrics, _ = _summarize_full_metrics(
            preds_auto,
            Y_te_v4[:, autosomal_idxs].astype(np.float32),
            [v4_genes[i] for i in autosomal_idxs],
            [gene_meta.get(v4_genes[i], {}).get("gene_name", v4_genes[i]) for i in autosomal_idxs],
            [gene_meta.get(v4_genes[i], {}).get("gene_type", "protein_coding") for i in autosomal_idxs],
        )
        autosomal_sensitivity["ridge_cv_autosomal_refit"] = auto_refit_metrics

    # 4. CAMERA VIF-corrected enrichment across Hallmark pathways and 6 core domains
    train_sym_expr = candidate_expr_df.loc[target_genes, train_cols].copy()
    train_sym_expr["__sym"] = [gene_meta[g]["gene_name"] for g in target_genes]
    train_sym_expr = train_sym_expr[train_sym_expr["__sym"] != ""]
    train_sym_expr = train_sym_expr.groupby("__sym", sort=False).mean()

    gene_sets: Dict[str, List[str]] = {p["pathway"]: list(p["genes"]) for p in HALLMARK_PATHWAYS}
    for hyp_key, spec in BIOLOGICAL_HYPOTHESES.items():
        gene_sets[f"DOMAIN_{hyp_key}_{spec['name']}"] = list(spec["genes"])

    camera_results: Dict[str, Any] = {}
    cam_targets = v4_targets if v4_targets is not None else Y_te_v4.astype(np.float64)
    cam_preds = v4_preds if v4_preds else {"ridge_cv_tuned": np.asarray(preds_raw, dtype=np.float64)}
    if cam_targets is not None and cam_preds:
        from src.stats_eval import vectorized_pearson_r

        for m_name in ("edge_aware_transformer", "ridge_cv_tuned"):
            if m_name not in cam_preds:
                continue
            r_vals = vectorized_pearson_r(cam_preds[m_name], cam_targets)
            score_ser = pd.Series(r_vals, index=target_gene_names)
            score_ser = score_ser[score_ser.index != ""].groupby(level=0).mean()
            cam_df = compute_camera_vif_enrichment(score_ser, gene_sets, train_sym_expr)
            camera_results[m_name] = cam_df.to_dict(orient="records")
            _atomic_write_csv(out_dir / f"camera_vif_enrichment_{m_name}.csv", cam_df)

    forensics = {
        "panel_composition": {
            "n_evaluated": len(target_genes),
            "n_pure_top_n_overlap": int(len(set(target_genes) & pure_set)),
            "n_curated_panel_total": int(len(natural_panel_gids) + len(forced_panel_gids)),
            "n_curated_panel_natural_in_top_n": int(len(natural_panel_gids)),
            "n_curated_panel_forced_only": int(len(forced_panel_gids)),
            "n_core_23_natural_in_top_n": int(len(core_23_natural)),
            "core_23_natural_symbols": sorted(core_23_natural),
        },
        "ridge_pure_top_n": pure_metrics,
        "subset_breakdown_v4": subset_breakdown,
        "cd68_mpdu1_star_audit": cd68_mpdu1,
        "autosomal_sensitivity": autosomal_sensitivity,
        "target_scaling_sensitivity": {
            "ridge_cv_log2_tpm_p1": raw_metrics,
            "ridge_cv_train_zscore": z_metrics,
        },
        "camera_vif_enrichment": camera_results,
    }
    _atomic_write_json(out_dir / "transcriptomics_forensics.json", forensics)
    return forensics


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PathoTx-Bench Sprint 2 Controlled Ablations & Forensics")
    parser.add_argument("--stage", default="all", choices=["all", "loss_controls", "multiseed", "group_kfold", "bootstrap", "forensics"])
    parser.add_argument("--features-dir", default="data/features_20x_mpp05")
    parser.add_argument("--expression-dir", default="data/expression")
    parser.add_argument("--splits-dir", default="splits")
    parser.add_argument("--mappings-dir", default="data/mappings")
    parser.add_argument("--v4-dir", default="results/full_cohort_v4_20x")
    parser.add_argument("--v3-dir", default="results/full_cohort_v3")
    parser.add_argument("--multitissue-dir", default="results/multitissue_v1")
    parser.add_argument("--out-dir", default="results/sprint2_controls")
    parser.add_argument("--n-genes", type=int, default=1000)
    parser.add_argument("--max-patches", type=int, default=512)
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--n-perm", type=int, default=2000)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-patients", type=int, default=None)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--smoke-test", action="store_true", help="Fast bounded GPU/CPU smoke check")
    args = parser.parse_args(argv)
    if args.smoke_test:
        if args.max_patients is None:
            args.max_patients = 24
        args.epochs = min(args.epochs, 2)
        args.n_genes = min(args.n_genes, 24)
        args.max_patches = min(args.max_patches, 32)
        args.batch_size = min(args.batch_size, 8)
        args.n_boot = min(args.n_boot, 50)
        args.n_perm = min(args.n_perm, 50)
    return args


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    logger = setup_logging()
    set_random_seeds(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() and args.device == "cuda" else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Sprint 2 Controls | Stage=%s | Device=%s | Out=%s", args.stage, device, out_dir)

    ctx = None
    if args.stage in ("all", "loss_controls", "multiseed", "group_kfold", "forensics"):
        ctx = prepare_fixed_split_context(args, logger)

    master_report: Dict[str, Any] = {"config": vars(args), "device": str(device)}
    if args.stage in ("all", "loss_controls"):
        master_report["loss_controls"] = run_loss_controls_stage(ctx, args, out_dir, device, logger)
    if args.stage in ("all", "multiseed"):
        master_report["multiseed"] = run_multiseed_stage(ctx, args, out_dir, device, logger)
    if args.stage in ("all", "group_kfold"):
        master_report["group_kfold"] = run_group_kfold_stage(ctx, args, out_dir, device, logger)
    if args.stage in ("all", "bootstrap"):
        master_report["bootstrap"] = run_bootstrap_stage(args, out_dir, logger)
    if args.stage in ("all", "forensics"):
        master_report["forensics"] = run_forensics_stage(ctx, args, out_dir, logger)

    _atomic_write_json(out_dir / "sprint2_master_summary.json", master_report)
    logger.info("Sprint 2 Controls finished cleanly: %s", out_dir / "sprint2_master_summary.json")


if __name__ == "__main__":
    main()
