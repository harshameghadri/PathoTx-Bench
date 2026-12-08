#!/usr/bin/env python3
"""
Controlled Epoch-Budget Ablation (45 vs. 100 vs. 200 epochs) for PathoTx-Bench.

Imports canonical dataset loading, zero-leakage train-only gene selection and
patch-level standardization, model builders, forward pass, and one-sided BH-FDR
evaluation directly from scripts/run_full_cohort_training.py (Single Source of Truth).
"""

import argparse
import gc
import json
import logging
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from scripts.run_full_cohort_training import (
    SlideFeatureDataset,
    _unpack_bag_batch,
    build_patient_records,
    collate_bag,
    compute_patch_normalization_stats,
    compute_weighted_mean_features_and_targets,
    evaluate_model_predictions,
    forward_deep_batch,
    initialize_output_bias,
    instantiate_deep_model,
    load_candidate_expression_matrix,
    predict_loader,
    select_target_genes_zero_leakage,
    summarize_eval_df,
)
from src.models.loss_functions import HybridMSEPearsonLoss
from src.models.spatial_graph_models import EdgeAwareSpatialTransformer, PatchGCNRegressor
from src.stats_eval import compute_calibration_metrics
from src.utils import set_random_seeds

ALL_DEEP_MODELS = [
    "edge_aware_transformer",
    "cross_modal_transformer",
    "m2ost_transformer",
    "gated_attention_mil",
    "foundation_lora_adapter",
    "patch_gcn_network",
]


def setup_logging() -> logging.Logger:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - [%(levelname)s] - %(message)s",
    )
    return logging.getLogger("PathoTx-EpochAblation")


def compute_fast_pearson_summary(preds: np.ndarray, targets: np.ndarray) -> Tuple[float, float]:
    """Vectorized per-gene (median_r, mean_r) across validation samples."""
    if preds.shape[0] < 3:
        return 0.0, 0.0
    p_c = preds - preds.mean(axis=0, keepdims=True)
    t_c = targets - targets.mean(axis=0, keepdims=True)
    denom = np.sqrt(np.sum(p_c ** 2, axis=0) * np.sum(t_c ** 2, axis=0))
    valid = denom > 1e-12
    r = np.zeros(preds.shape[1], dtype=np.float64)
    r[valid] = np.sum(p_c[:, valid] * t_c[:, valid], axis=0) / denom[valid]
    return float(np.median(r)), float(np.mean(r))


def train_deep_model_with_history(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    epochs: int,
    lr: float = 3e-4,
    weight_decay: float = 1e-3,
    model_name: str = "Model",
    cosine_t_max: Optional[int] = None,
) -> Tuple[nn.Module, Dict, List[Dict], Dict[str, torch.Tensor]]:
    """
    Train model for `epochs` with HybridMSEPearsonLoss, logging per-epoch train/val
    metrics and retaining both CPU-cloned best-validation state and final-epoch state.
    """
    model = model.to(device)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = HybridMSEPearsonLoss(lambda_mse=0.25, lambda_corr=0.75)
    t_max = max(1, int(cosine_t_max) if cosine_t_max is not None else int(epochs))
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=t_max, eta_min=1e-6)
    use_ckpt = isinstance(model, (EdgeAwareSpatialTransformer, PatchGCNRegressor))

    best_val_median_r = -float("inf")
    best_val_loss_at_best_epoch = float("inf")
    min_val_loss = float("inf")
    best_epoch = 0
    best_state: Dict[str, torch.Tensor] = {}
    history: List[Dict] = []
    start_time = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        train_losses: List[float] = []
        current_lr = float(optimizer.param_groups[0]["lr"])

        for batch in train_loader:
            feats_list, targets, _, coords_list, slide_ids_list = _unpack_bag_batch(batch)
            targets = targets.to(device)
            optimizer.zero_grad()
            preds = forward_deep_batch(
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

        val_preds, val_targets = predict_loader(model, val_loader, device)
        val_median_r, val_mean_r = compute_fast_pearson_summary(val_preds, val_targets)
        with torch.no_grad():
            val_loss = float(
                criterion(torch.from_numpy(val_preds), torch.from_numpy(val_targets)).item()
            )
        avg_train = float(np.mean(train_losses)) if train_losses else 0.0

        min_val_loss = min(min_val_loss, val_loss)
        is_best = val_median_r > best_val_median_r
        if is_best:
            best_val_median_r = val_median_r
            best_val_loss_at_best_epoch = val_loss
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        history.append({
            "model": model_name,
            "epoch_budget": int(epochs),
            "epoch": int(epoch),
            "lr": current_lr,
            "train_loss": avg_train,
            "val_loss": val_loss,
            "val_median_r": float(val_median_r),
            "val_mean_r": float(val_mean_r),
            "is_best": bool(is_best),
        })

        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            print(
                f"   [{model_name} | budget={epochs}] Ep {epoch:03d}/{epochs:03d} | "
                f"Train: {avg_train:.4f} | Val: {val_loss:.4f} | "
                f"Val Med r: {val_median_r:.4f} (Best: {best_val_median_r:.4f} @ Ep{best_epoch})"
            )

    final_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if best_state:
        model.load_state_dict(best_state)

    elapsed = time.time() - start_time
    meta = {
        "epoch_budget": int(epochs),
        "cosine_t_max": int(t_max),
        "best_epoch": int(best_epoch),
        "best_val_median_r": float(best_val_median_r),
        "best_val_loss": float(min_val_loss),
        "best_val_loss_at_best_epoch": float(best_val_loss_at_best_epoch),
        "final_val_median_r": float(history[-1]["val_median_r"]) if history else 0.0,
        "final_val_loss": float(history[-1]["val_loss"]) if history else 0.0,
        "training_seconds": round(elapsed, 2),
    }
    return model, meta, history, final_state


def _atomic_write_json(path: Path, data: Dict) -> None:
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with open(tmp_path, "w") as f:
        json.dump(data, f, indent=2)
    tmp_path.replace(path)


def _atomic_write_csv(path: Path, df: pd.DataFrame) -> None:
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(tmp_path, index=False)
    tmp_path.replace(path)


def main():
    parser = argparse.ArgumentParser(description="PathoTx-Bench Epoch-Budget Ablation (45 / 100 / 200)")
    parser.add_argument("--budgets", type=int, nargs="+", default=[45, 100, 200])
    parser.add_argument("--models", nargs="+", default=ALL_DEEP_MODELS)
    parser.add_argument("--features-dir", default="data/features")
    parser.add_argument("--expression-dir", default="data/expression")
    parser.add_argument("--splits-dir", default="splits")
    parser.add_argument("--mappings-dir", default="data/mappings")
    parser.add_argument("--out-dir", default="results/epoch_ablation_v3")
    parser.add_argument("--n-genes", type=int, default=1000)
    parser.add_argument("--max-patches", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--cosine-t-max",
        type=int,
        default=None,
        help="Optional shared CosineAnnealingLR T_max across all epoch budgets (e.g., 200)",
    )
    parser.add_argument("--no-resume", action="store_true", help="Re-run even if run outputs already exist")
    parser.add_argument("--max-patients", type=int, default=None, help="Optional patient cap for smoke tests")
    args = parser.parse_args()

    logger = setup_logging()
    set_random_seeds(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() and args.device == "cuda" else "cpu")
    logger.info(f"Target execution device: {device}")

    out_dir = Path(args.out_dir)
    evals_dir = out_dir / "evals"
    out_dir.mkdir(parents=True, exist_ok=True)
    evals_dir.mkdir(parents=True, exist_ok=True)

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

    with open(Path(args.splits_dir) / "train_patients.json") as f:
        train_pids = set(json.load(f))
    with open(Path(args.splits_dir) / "val_patients.json") as f:
        val_pids = set(json.load(f))
    with open(Path(args.splits_dir) / "test_patients.json") as f:
        test_pids = set(json.load(f))

    train_records = [patient_to_record[p] for p in cohort_patients if p in train_pids and p in candidate_expr_df.columns]
    val_records = [patient_to_record[p] for p in cohort_patients if p in val_pids and p in candidate_expr_df.columns]
    test_records = [patient_to_record[p] for p in cohort_patients if p in test_pids and p in candidate_expr_df.columns]

    # Deterministic disjoint split fallback when --max-patients omits val/test samples
    if args.max_patients is not None and (len(val_records) < 3 or len(test_records) < 3):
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

    X_train, Y_train = compute_weighted_mean_features_and_targets(train_records, full_expr_df)
    feat_mean, feat_std = compute_patch_normalization_stats(train_records)
    y_train_mean = Y_train.mean(axis=0).astype(np.float32)
    feature_dim = int(X_train.shape[1])

    logger.info(
        f"Split sizes: Train={len(train_records)}, Val={len(val_records)}, Test={len(test_records)} | "
        f"Genes={len(target_genes)}, FeatureDim={feature_dim}D"
    )

    train_dataset = SlideFeatureDataset(
        train_records, full_expr_df, max_patches=args.max_patches,
        feat_mean=feat_mean, feat_std=feat_std, cache_in_memory=True,
        is_train=True, seed=args.seed,
    )
    val_dataset = SlideFeatureDataset(
        val_records, full_expr_df, max_patches=args.max_patches,
        feat_mean=feat_mean, feat_std=feat_std, cache_in_memory=True,
        is_train=False, seed=args.seed,
    )
    test_dataset = SlideFeatureDataset(
        test_records, full_expr_df, max_patches=args.max_patches,
        feat_mean=feat_mean, feat_std=feat_std, cache_in_memory=True,
        is_train=False, seed=args.seed,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=(len(train_dataset) > args.batch_size and len(train_dataset) % args.batch_size == 1),
        collate_fn=collate_bag,
    )
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_bag)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_bag)

    summary_path = out_dir / "epoch_ablation_summary.json"
    curves_path = out_dir / "epoch_curves.csv"
    all_curves: List[Dict] = []
    existing_runs: Dict[str, Dict] = {}
    if not args.no_resume and summary_path.is_file():
        try:
            existing_runs = json.loads(summary_path.read_text(encoding="utf-8")).get("runs", {})
        except Exception:
            existing_runs = {}
    if not args.no_resume and curves_path.is_file():
        try:
            all_curves = pd.read_csv(curves_path).to_dict(orient="records")
        except Exception:
            all_curves = []

    summary: Dict = {
        "experiment": "epoch_ablation_v3",
        "budgets": [int(b) for b in args.budgets],
        "cosine_t_max": int(args.cosine_t_max) if args.cosine_t_max is not None else None,
        "models": list(args.models),
        "n_patients": len(cohort_patients),
        "split_counts": {"train": len(train_records), "val": len(val_records), "test": len(test_records)},
        "n_genes": len(target_genes),
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "batch_size": args.batch_size,
        "seed": args.seed,
        "runs": dict(existing_runs),
    }

    for budget in args.budgets:
        for model_name in args.models:
            run_key = f"{model_name}_ep{budget}"
            eval_csv_path = evals_dir / f"{run_key}_gene_evaluations.csv"
            if not args.no_resume and eval_csv_path.is_file() and run_key in summary["runs"]:
                logger.info(f"\n=== Skipping completed {run_key} (resumed) ===")
                continue

            logger.info(f"\n=== Running {run_key} ===")
            set_random_seeds(args.seed)
            train_dataset.rng = np.random.default_rng(args.seed)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            model, _ = instantiate_deep_model(model_name, feature_dim, len(target_genes))
            initialize_output_bias(model, y_train_mean)

            trained_model, train_meta, history, final_state = train_deep_model_with_history(
                model,
                train_loader,
                val_loader,
                device,
                epochs=budget,
                lr=args.lr,
                weight_decay=args.weight_decay,
                model_name=model_name,
                cosine_t_max=args.cosine_t_max,
            )

            # Best-val checkpoint evaluation on held-out test split
            best_preds_np, targets_np = predict_loader(trained_model, test_loader, device)
            df_eval = evaluate_model_predictions(
                best_preds_np, targets_np, target_genes, target_gene_names, target_gene_types
            )
            _atomic_write_csv(eval_csv_path, df_eval)
            best_summary = summarize_eval_df(df_eval)
            calib = compute_calibration_metrics(best_preds_np, targets_np)

            # Final-epoch (un-reverted) test evaluation to quantify late-epoch overfitting
            trained_model.load_state_dict(final_state)
            final_preds_np, _ = predict_loader(trained_model, test_loader, device)
            final_df_eval = evaluate_model_predictions(
                final_preds_np, targets_np, target_genes, target_gene_names, target_gene_types
            )

            summary["runs"][run_key] = {
                "model": model_name,
                **train_meta,
                "best_ckpt_test_median_r": best_summary["median_pearson_r"],
                "best_ckpt_test_mean_r": best_summary["mean_pearson_r"],
                "best_ckpt_test_median_rho": best_summary["median_spearman_rho"],
                "best_ckpt_test_fdr05": best_summary["significant_genes_fdr05"],
                "best_ckpt_test_mean_mse": best_summary["mean_mse"],
                "best_ckpt_test_median_mse": calib["median_mse"],
                "best_ckpt_test_mean_r2": calib["mean_r2"],
                "best_ckpt_test_median_r2": calib["median_r2"],
                "best_ckpt_test_pct_r2_gt_0": calib["pct_r2_gt_0"],
                "best_ckpt_test_median_ols_slope": calib["median_ols_slope"],
                "final_epoch_test_median_r": float(final_df_eval["pearson_r"].median()),
                "final_epoch_test_fdr05": int((final_df_eval["spearman_q"] < 0.05).sum()),
            }

            all_curves = [
                c for c in all_curves
                if not (str(c.get("model")) == model_name and int(c.get("epoch_budget", -1)) == int(budget))
            ]
            all_curves.extend(history)
            _atomic_write_csv(curves_path, pd.DataFrame(all_curves))
            _atomic_write_json(summary_path, summary)

            logger.info(
                f"[{run_key}] Best Ep={train_meta['best_epoch']}/{budget} | "
                f"BestVal r={train_meta['best_val_median_r']:.4f} | "
                f"BestTest r={best_summary['median_pearson_r']:.4f} "
                f"(FDR<0.05={best_summary['significant_genes_fdr05']}) | "
                f"FinalEpTest r={float(final_df_eval['pearson_r'].median()):.4f}"
            )

            del trained_model, model, final_state
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    logger.info(f"Epoch ablation complete. Summary: {out_dir / 'epoch_ablation_summary.json'}")


if __name__ == "__main__":
    main()
