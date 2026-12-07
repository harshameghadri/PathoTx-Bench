#!/usr/bin/env python3
"""
Head-to-Head Foundation Model Benchmark: Owkin Phikon (ViT-B/16, 768D) vs. ImageNet ResNet-50 (2048D).

Implements a strictly zero-leakage, patch-aligned controlled comparison on a deterministic
120-patient TCGA-COAD Primary Tumor cohort (84 train / 18 val / 18 test, seed=42):
1. Reuses QC-validated Level-0 coordinates from data/features/slide_features/*.h5
   to extract 192 evenly-spaced 512x512 patches per slide with owkin/phikon.
2. Evaluates identical 120-patient splits, identical 192 patch indices per slide, and
   identical top-1,000 protein-coding genes (selected strictly on train split, including
   Hypothesis A-E genes) across:
     - ElasticNet (Huber linear baseline)
     - Ridge (alpha=10.0)
     - Gated Attention MIL (HybridMSEPearsonLoss)
     - LoRA Foundation Adapter (HybridMSEPearsonLoss)
3. Saves per-backbone/model gene evaluation CSVs and comparison_report.json.
"""

import argparse
import json
import logging
import math
import os
from pathlib import Path
import random
import sys
import time
from typing import Dict, List, Optional, Tuple

import h5py
import numpy as np
import pandas as pd
from scipy import stats
import torch
import torch.nn as nn
import torch.optim as optim

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from scripts.extract_wsi_features_direct import extract_features_for_slides
from src.models.linear_baselines import LinearBaseline
from src.models.loss_functions import HybridMSEPearsonLoss
from src.models.transformer_models import FoundationModelAdapter
from src.train_mil import MILRegressor


HYPOTHESIS_CORE_GENES = [
    # Hypothesis A: Immune Infiltration
    "CD8A", "CD3D", "CD3E", "PTPRC", "CD68", "CD163", "IGKC",
    # Hypothesis B: Tumor Proliferation
    "MKI67", "PCNA", "TOP2A",
    # Hypothesis C: Desmoplastic Stroma
    "COL1A1", "ACTA2", "FAP", "VIM",
    # Hypothesis D: Angiogenesis / Vasculature
    "VEGFA", "CD34", "PECAM1",
    # Hypothesis E: Apoptosis / Cell Death
    "TP53", "BAX", "BCL2",
    # Immune Checkpoints
    "PDCD1", "CTLA4", "CD274",
]

HYPOTHESIS_DOMAINS = {
    "A_Immune_Infiltration": ["CD8A", "CD3D", "CD3E", "PTPRC", "CD68", "CD163", "IGKC"],
    "B_Tumor_Proliferation": ["MKI67", "PCNA", "TOP2A"],
    "C_Desmoplastic_Stroma": ["COL1A1", "ACTA2", "FAP", "VIM"],
    "D_Angiogenesis": ["VEGFA", "CD34", "PECAM1"],
    "E_Apoptosis": ["TP53", "BAX", "BCL2"],
    "Checkpoints": ["PDCD1", "CTLA4", "CD274"],
}


def setup_logging() -> logging.Logger:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - [%(levelname)s] - %(message)s",
    )
    return logging.getLogger("Phikon-Benchmark")


def set_all_seeds(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def select_cohort_120(
    mappings_csv: Path,
    splits_dir: Path,
    wsi_dir: Path,
    resnet_h5_dir: Path,
    expr_dir: Path,
    seed: int = 42,
    n_train: int = 84,
    n_val: int = 18,
    n_test: int = 18,
    logger: Optional[logging.Logger] = None,
) -> pd.DataFrame:
    """
    Deterministically select 120 Primary Tumor patients (84 train / 18 val / 18 test)
    where sample_type_wsi == sample_type_rna == 'Primary Tumor' and .svs, .h5, and .tsv exist.
    """
    df = pd.read_csv(mappings_csv)
    pt = df[
        (df["sample_type_wsi"] == df["sample_type_rna"])
        & (df["sample_type_wsi"] == "Primary Tumor")
    ].copy()

    pt["slide_stem"] = pt["wsi_filename"].apply(lambda x: Path(str(x)).stem)
    pt["has_wsi"] = pt["wsi_filename"].apply(lambda x: (wsi_dir / str(x)).exists())
    pt["has_h5"] = pt["slide_stem"].apply(lambda s: (resnet_h5_dir / f"{s}.h5").exists())
    pt["has_expr"] = pt["rna_filename"].apply(lambda x: (expr_dir / str(x)).exists())

    eligible = pt[pt["has_wsi"] & pt["has_h5"] & pt["has_expr"]].copy()
    # Deterministically pick 1 clean representative diagnostic slide per patient (prefer -TS over -BS)
    eligible["is_ts"] = eligible["wsi_filename"].astype(str).str.contains("-TS", regex=False)
    eligible = eligible.sort_values(
        by=["patient_barcode", "is_ts", "wsi_filename", "rna_filename"],
        ascending=[True, False, True, True],
    )
    per_patient = eligible.drop_duplicates(subset=["patient_barcode"], keep="first").copy()
    per_patient = per_patient.set_index("patient_barcode", drop=False)

    split_targets = {"train": n_train, "val": n_val, "test": n_test}
    rng = np.random.default_rng(seed)
    selected_rows = []

    for split_name, target_n in split_targets.items():
        with open(splits_dir / f"{split_name}_patients.json") as f:
            split_pids = set(json.load(f))
        avail = sorted(split_pids & set(per_patient.index))
        if len(avail) < target_n:
            raise RuntimeError(
                f"Split '{split_name}' only has {len(avail)} eligible Primary Tumor patients, need {target_n}."
            )
        chosen = sorted(rng.choice(avail, size=target_n, replace=False).tolist())
        sub = per_patient.loc[chosen].copy()
        sub["split"] = split_name
        selected_rows.append(sub)

    cohort_df = pd.concat(selected_rows, ignore_index=True)
    assert cohort_df["patient_barcode"].nunique() == n_train + n_val + n_test
    if logger:
        logger.info(
            f"Selected {len(cohort_df)} unique Primary Tumor patients "
            f"(train={n_train}, val={n_val}, test={n_test}, seed={seed})"
        )
    return cohort_df


def load_star_expression_and_select_genes(
    cohort_df: pd.DataFrame,
    expr_dir: Path,
    n_genes: int = 1000,
    logger: Optional[logging.Logger] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load STAR tpm_unstranded log2(TPM+1) across cohort patients, restrict to protein_coding (+ IGKC),
    and select top-1000 genes strictly on the training split variance while force-including
    Hypothesis A-E genes.
    """
    patient_series: Dict[str, pd.Series] = {}
    gene_meta_df: Optional[pd.DataFrame] = None

    for _, row in cohort_df.iterrows():
        patient = row["patient_barcode"]
        tsv_path = expr_dir / str(row["rna_filename"])
        df_tsv = pd.read_csv(tsv_path, sep="\t", comment="#")
        df_tsv = df_tsv[~df_tsv["gene_id"].astype(str).str.startswith("N_")].copy()

        if gene_meta_df is None:
            gene_meta_df = df_tsv[["gene_id", "gene_name", "gene_type"]].drop_duplicates("gene_id").set_index("gene_id")

        tpm = pd.to_numeric(df_tsv["tpm_unstranded"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
        vals = np.log2(np.clip(tpm, a_min=0.0, a_max=None) + 1.0)
        patient_series[patient] = pd.Series(vals, index=df_tsv["gene_id"].values, dtype=np.float32)

    assert gene_meta_df is not None
    expr_matrix = pd.DataFrame(patient_series)

    # Filter to protein_coding + IGKC (IG_C_gene)
    allowed_mask = (gene_meta_df["gene_type"] == "protein_coding") | (gene_meta_df["gene_name"] == "IGKC")
    allowed_ids = gene_meta_df.index[allowed_mask]
    expr_matrix = expr_matrix.loc[expr_matrix.index.intersection(allowed_ids)]
    meta_filtered = gene_meta_df.loc[expr_matrix.index].copy()

    # Zero leakage: compute variance strictly on training split
    train_patients = cohort_df[cohort_df["split"] == "train"]["patient_barcode"].tolist()
    train_var = expr_matrix[train_patients].var(axis=1)

    forced_mask = meta_filtered["gene_name"].isin(HYPOTHESIS_CORE_GENES)
    forced_ids = list(meta_filtered.index[forced_mask])
    # Sort forced genes deterministically by train variance descending
    forced_ids = sorted(forced_ids, key=lambda gid: (-float(train_var.loc[gid]), str(gid)))

    remaining_ids = [gid for gid in train_var.sort_values(ascending=False).index if gid not in set(forced_ids)]
    n_fill = max(0, n_genes - len(forced_ids))
    selected_ids = (forced_ids + remaining_ids[:n_fill])[:n_genes]

    expr_selected = expr_matrix.loc[selected_ids].copy()
    meta_selected = meta_filtered.loc[selected_ids].copy()

    if logger:
        present_hyp = set(meta_selected["gene_name"].values) & set(HYPOTHESIS_CORE_GENES)
        logger.info(
            f"Selected {len(selected_ids)} genes (strictly train variance; "
            f"{len(present_hyp)}/{len(HYPOTHESIS_CORE_GENES)} Hypothesis/Checkpoint genes present)"
        )
    return expr_selected, meta_selected


def load_aligned_backbone_bags(
    cohort_df: pd.DataFrame,
    phikon_h5_dir: Path,
    resnet_h5_dir: Path,
    max_patches: int = 192,
    logger: Optional[logging.Logger] = None,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], Dict[str, int]]:
    """
    Load Phikon (768D) and ResNet-50 (2048D) slide bags while enforcing 1-to-1 coordinate parity.
    """
    phikon_bags: Dict[str, np.ndarray] = {}
    resnet_bags: Dict[str, np.ndarray] = {}
    patch_counts: Dict[str, int] = {}

    for _, row in cohort_df.iterrows():
        patient = row["patient_barcode"]
        stem = row["slide_stem"]

        ph_path = phikon_h5_dir / f"{stem}.h5"
        rn_path = resnet_h5_dir / f"{stem}.h5"

        with h5py.File(ph_path, "r") as ph_f:
            ph_feats = np.asarray(ph_f["features"][:], dtype=np.float32)
            ph_coords = np.asarray(ph_f["coordinates"][:], dtype=np.int32)
            assert ph_feats.ndim == 2 and ph_feats.shape[1] == 768, f"{ph_path}: bad shape {ph_feats.shape}"
            assert np.isfinite(ph_feats).all(), f"{ph_path}: non-finite embeddings found"

        with h5py.File(rn_path, "r") as rn_f:
            rn_feats_all = np.asarray(rn_f["features"][:], dtype=np.float32)
            rn_coords_all = np.asarray(rn_f["coordinates"][:], dtype=np.int32)

        if len(rn_coords_all) > max_patches:
            indices = np.linspace(0, len(rn_coords_all) - 1, max_patches, dtype=int)
            rn_feats = rn_feats_all[indices]
            rn_coords = rn_coords_all[indices]
        else:
            rn_feats = rn_feats_all
            rn_coords = rn_coords_all

        if not np.array_equal(ph_coords, rn_coords):
            raise AssertionError(
                f"Coordinate mismatch between Phikon and ResNet-50 for {stem}: "
                f"phikon={ph_coords.shape}, resnet={rn_coords.shape}"
            )
        assert rn_feats.shape[0] == ph_feats.shape[0]
        assert np.isfinite(rn_feats).all(), f"{rn_path}: non-finite ResNet-50 features"

        phikon_bags[patient] = ph_feats
        resnet_bags[patient] = rn_feats
        patch_counts[patient] = int(len(ph_feats))

    if logger:
        total_patches = sum(patch_counts.values())
        logger.info(
            f"Verified exact 1-to-1 coordinate parity across all {len(cohort_df)} slides "
            f"({total_patches} total patches, min={min(patch_counts.values())}, max={max(patch_counts.values())})"
        )
    return phikon_bags, resnet_bags, patch_counts


def compute_bh_q_values(p_values: np.ndarray) -> np.ndarray:
    p_values = np.asarray(p_values, dtype=np.float64)
    n = len(p_values)
    if n == 0:
        return np.array([], dtype=np.float64)
    p_clean = np.where(np.isfinite(p_values), np.clip(p_values, 0.0, 1.0), 1.0)
    order = np.argsort(p_clean)
    sorted_p = p_clean[order]
    q_values = np.zeros(n, dtype=np.float64)
    cummin = float("inf")
    for i in range(n - 1, -1, -1):
        rank = i + 1
        q = min(cummin, sorted_p[i] * n / rank)
        cummin = q
        q_values[order[i]] = min(1.0, max(0.0, q))
    return q_values


def _one_sided_pearsonr(p: np.ndarray, t: np.ndarray) -> Tuple[float, float]:
    """Compute one-sided (alternative='greater') Pearson correlation and p-value."""
    try:
        pr, pp = stats.pearsonr(p, t, alternative="greater")
    except TypeError:
        pr, pp_two = stats.pearsonr(p, t)
        if not np.isfinite(pr) or not np.isfinite(pp_two):
            return 0.0, 1.0
        pp = pp_two / 2.0 if pr >= 0 else 1.0 - pp_two / 2.0
    pr_clean = float(pr) if np.isfinite(pr) else 0.0
    pp_clean = float(np.clip(pp, 0.0, 1.0)) if np.isfinite(pp) else 1.0
    return pr_clean, pp_clean


def _one_sided_spearmanr(p: np.ndarray, t: np.ndarray) -> Tuple[float, float]:
    """Compute one-sided (alternative='greater') Spearman correlation and p-value."""
    n = len(p)
    try:
        sr, sp = stats.spearmanr(p, t, alternative="greater")
    except TypeError:
        sr, _ = stats.spearmanr(p, t)
        if not np.isfinite(sr):
            return 0.0, 1.0
        if sr >= 1.0 - 1e-12:
            sp = 0.0
        elif sr <= -1.0 + 1e-12:
            sp = 1.0
        else:
            t_stat = float(sr) * math.sqrt((n - 2) / max(1e-12, 1.0 - float(sr) ** 2))
            sp = float(stats.t.sf(t_stat, df=n - 2))
    sr_clean = float(sr) if np.isfinite(sr) else 0.0
    sp_clean = float(np.clip(sp, 0.0, 1.0)) if np.isfinite(sp) else 1.0
    return sr_clean, sp_clean


def evaluate_predictions(
    preds: np.ndarray,
    targets: np.ndarray,
    gene_ids: List[str],
    gene_meta: pd.DataFrame,
) -> Tuple[pd.DataFrame, Dict]:
    """Compute per-gene correlations, one-sided BH-FDR q-values, MSE/MAE, and summary statistics."""
    rows = []
    for idx, gid in enumerate(gene_ids):
        p = preds[:, idx]
        t = targets[:, idx]
        mask = np.isfinite(p) & np.isfinite(t)
        if int(mask.sum()) >= 3 and np.std(p[mask]) > 1e-8 and np.std(t[mask]) > 1e-8:
            pr, pp = _one_sided_pearsonr(p[mask], t[mask])
            sr, sp = _one_sided_spearmanr(p[mask], t[mask])
        else:
            pr, pp = 0.0, 1.0
            sr, sp = 0.0, 1.0

        rows.append({
            "gene": gid,
            "gene_name": str(gene_meta.loc[gid, "gene_name"]),
            "gene_type": str(gene_meta.loc[gid, "gene_type"]),
            "gene_idx": idx,
            "pearson_r": float(pr),
            "pearson_p": float(pp),
            "spearman_rho": float(sr),
            "spearman_p": float(sp),
            "mse": float(np.mean((p[mask] - t[mask]) ** 2)) if int(mask.sum()) > 0 else float("nan"),
            "mae": float(np.mean(np.abs(p[mask] - t[mask]))) if int(mask.sum()) > 0 else float("nan"),
        })

    df = pd.DataFrame(rows)
    df["pearson_q"] = compute_bh_q_values(df["pearson_p"].to_numpy())
    df["spearman_q"] = compute_bh_q_values(df["spearman_p"].to_numpy())
    df["spearman_significant_fdr"] = df["spearman_q"] < 0.05
    df["pearson_significant_fdr"] = df["pearson_q"] < 0.05
    df["significant_fdr"] = df["spearman_q"] < 0.05

    hyp_subset = {}
    name_to_row = df.set_index("gene_name")
    for domain, genes in HYPOTHESIS_DOMAINS.items():
        domain_vals = {}
        for g in genes:
            if g in name_to_row.index:
                r = name_to_row.loc[g]
                if isinstance(r, pd.DataFrame):
                    r = r.iloc[0]
                domain_vals[g] = {
                    "pearson_r": float(r["pearson_r"]),
                    "spearman_rho": float(r["spearman_rho"]),
                    "pearson_q": float(r["pearson_q"]),
                    "spearman_q": float(r["spearman_q"]),
                }
        hyp_subset[domain] = {
            "median_pearson_r": float(np.median([v["pearson_r"] for v in domain_vals.values()])) if domain_vals else 0.0,
            "genes": domain_vals,
        }

    top_genes = (
        df.sort_values(by="pearson_r", ascending=False)[["gene", "gene_name", "pearson_r", "spearman_rho", "spearman_q"]]
        .head(15)
        .to_dict(orient="records")
    )

    summary = {
        "mean_pearson_r": float(df["pearson_r"].mean()),
        "median_pearson_r": float(df["pearson_r"].median()),
        "mean_spearman_rho": float(df["spearman_rho"].mean()),
        "median_spearman_rho": float(df["spearman_rho"].median()),
        "mean_mse": float(df["mse"].mean()),
        "mean_mae": float(df["mae"].mean()),
        "significant_genes_spearman_fdr05": int((df["spearman_q"] < 0.05).sum()),
        "significant_genes_pearson_fdr05": int((df["pearson_q"] < 0.05).sum()),
        "genes_pearson_gt_025": int((df["pearson_r"] > 0.25).sum()),
        "genes_pearson_gt_040": int((df["pearson_r"] > 0.40).sum()),
        "hypothesis_domains": hyp_subset,
        "top_correlated_genes": top_genes,
    }
    return df, summary


def standardize_bags_zero_leakage(
    bags: Dict[str, np.ndarray],
    train_pids: List[str],
    val_pids: List[str],
    test_pids: List[str],
) -> Tuple[List[torch.Tensor], List[torch.Tensor], List[torch.Tensor]]:
    """Compute patch-level feature mean/std strictly on train_pids and standardize all bags."""
    train_concat = np.concatenate([bags[p] for p in train_pids], axis=0)
    feat_mean = train_concat.mean(axis=0, keepdims=True).astype(np.float32)
    feat_std = np.clip(train_concat.std(axis=0, keepdims=True), a_min=1e-6, a_max=None).astype(np.float32)

    def _transform(pids: List[str]) -> List[torch.Tensor]:
        return [torch.tensor((bags[p] - feat_mean) / feat_std, dtype=torch.float32) for p in pids]

    return _transform(train_pids), _transform(val_pids), _transform(test_pids)


def _forward_model_preds(model: nn.Module, batch_input) -> torch.Tensor:
    """Safely extract prediction tensor whether model returns Tensor or (Tensor, Attn)."""
    out = model(batch_input)
    return out[0] if isinstance(out, tuple) else out


def _predict_bags(model: nn.Module, bags: List[torch.Tensor], batch_size: int = 32) -> np.ndarray:
    """Run batched inference over a list of (N_i, D) bag tensors."""
    preds_chunks = []
    for start in range(0, len(bags), batch_size):
        chunk = bags[start:start + batch_size]
        if len({t.size(0) for t in chunk}) == 1:
            preds = _forward_model_preds(model, torch.stack(chunk, dim=0))
        else:
            preds = _forward_model_preds(model, chunk)
        preds_chunks.append(preds.detach().cpu().numpy())
    return np.vstack(preds_chunks)


def train_and_eval_deep_model(
    model_builder,
    train_bags: List[torch.Tensor],
    Y_train: np.ndarray,
    val_bags: List[torch.Tensor],
    Y_val: np.ndarray,
    test_bags: List[torch.Tensor],
    device: torch.device,
    epochs: int = 60,
    batch_size: int = 21,
    lr: float = 3e-4,
    weight_decay: float = 1e-2,
    seed: int = 42,
    label: str = "model",
    logger: Optional[logging.Logger] = None,
) -> Tuple[np.ndarray, float, int]:
    """Train a canonical deep MIL/adapter model with HybridMSEPearsonLoss and best-val-median-r selection."""
    set_all_seeds(seed)
    model = model_builder().to(device)

    # Initialize final linear output biases to training gene means without double-counting residuals
    mean_target = torch.tensor(Y_train.mean(axis=0), dtype=torch.float32, device=device)
    with torch.no_grad():
        if isinstance(model, FoundationModelAdapter):
            model.residual_proj.bias.copy_(mean_target)
            model.gene_head[-1].bias.zero_()
        elif isinstance(model, MILRegressor):
            model.residual_proj.bias.copy_(mean_target)
            model.regressor[-1].bias.zero_()
        else:
            if hasattr(model, "residual_proj") and model.residual_proj.bias is not None:
                model.residual_proj.bias.copy_(mean_target)
            if hasattr(model, "residual_skip") and model.residual_skip.bias is not None:
                model.residual_skip.bias.copy_(mean_target)
            for head_attr in ("regressor", "mlp_head", "gene_head"):
                head = getattr(model, head_attr, None)
                if isinstance(head, nn.Sequential):
                    last_layer = head[-1]
                    if isinstance(last_layer, nn.Linear) and last_layer.bias is not None:
                        last_layer.bias.zero_()

    criterion = HybridMSEPearsonLoss(lambda_mse=0.25, lambda_corr=0.75)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    train_Y_t = torch.tensor(Y_train, dtype=torch.float32, device=device)
    val_bags_dev = [b.to(device) for b in val_bags]
    test_bags_dev = [b.to(device) for b in test_bags]
    train_bags_dev = [b.to(device) for b in train_bags]

    best_val_r = -float("inf")
    best_epoch = 0
    best_state = None
    rng = np.random.default_rng(seed)

    for epoch in range(1, epochs + 1):
        model.train()
        perm = rng.permutation(len(train_bags_dev))
        for start in range(0, len(perm), batch_size):
            batch_idx = perm[start:start + batch_size]
            batch_tensors = [train_bags_dev[i] for i in batch_idx]
            lengths = {t.size(0) for t in batch_tensors}
            optimizer.zero_grad()
            if len(lengths) == 1:
                preds = _forward_model_preds(model, torch.stack(batch_tensors, dim=0))
            else:
                preds = _forward_model_preds(model, batch_tensors)
            targets = train_Y_t[batch_idx]
            loss = criterion(preds, targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            val_preds = _predict_bags(model, val_bags_dev, batch_size=batch_size)
        val_rs = []
        for g in range(Y_val.shape[1]):
            vp = val_preds[:, g]
            vt = Y_val[:, g]
            if np.std(vp) > 1e-8 and np.std(vt) > 1e-8:
                r_val, _ = stats.pearsonr(vp, vt)
                val_rs.append(0.0 if not np.isfinite(r_val) else float(r_val))
            else:
                val_rs.append(0.0)
        val_med_r = float(np.median(val_rs))

        if val_med_r > best_val_r:
            best_val_r = val_med_r
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        test_preds = _predict_bags(model, test_bags_dev, batch_size=batch_size)

    if logger:
        logger.info(f"   [{label}] Best Val Median r = {best_val_r:.4f} (epoch {best_epoch}/{epochs})")
    return test_preds, best_val_r, best_epoch


def run_benchmark_for_backbone(
    backbone_key: str,
    backbone_label: str,
    bags: Dict[str, np.ndarray],
    cohort_df: pd.DataFrame,
    expr_df: pd.DataFrame,
    gene_meta: pd.DataFrame,
    out_dir: Path,
    device: torch.device,
    epochs: int,
    seed: int,
    logger: logging.Logger,
) -> Tuple[Dict, Dict[str, pd.DataFrame]]:
    """Run ElasticNet, Ridge(alpha=10), RidgeCV, Gated Attention MIL, and LoRA Adapter on one backbone."""
    train_pids = cohort_df[cohort_df["split"] == "train"]["patient_barcode"].tolist()
    val_pids = cohort_df[cohort_df["split"] == "val"]["patient_barcode"].tolist()
    test_pids = cohort_df[cohort_df["split"] == "test"]["patient_barcode"].tolist()

    gene_ids = list(expr_df.index)
    n_genes = len(gene_ids)
    Y_train = expr_df[train_pids].T.to_numpy(dtype=np.float32)
    Y_val = expr_df[val_pids].T.to_numpy(dtype=np.float32)
    Y_test = expr_df[test_pids].T.to_numpy(dtype=np.float32)

    X_train_mean = np.vstack([bags[p].mean(axis=0) for p in train_pids])
    X_test_mean = np.vstack([bags[p].mean(axis=0) for p in test_pids])
    feature_dim = int(X_train_mean.shape[1])

    logger.info(f"\n--- Benchmarking {backbone_label} ({feature_dim}D) ---")
    model_summaries: Dict[str, Dict] = {}
    eval_dfs: Dict[str, pd.DataFrame] = {}

    # 1. Linear Baselines (ElasticNet, Ridge alpha=10, and tuned RidgeCV)
    linear_specs = {
        "elastic_net": LinearBaseline(model_type="elastic_net", alpha=0.1, l1_ratio=0.5, normalize_features=True),
        "ridge_alpha10": LinearBaseline(model_type="ridge", alpha=10.0, normalize_features=True),
        "ridge_cv_tuned": LinearBaseline(
            model_type="ridge_cv",
            alphas=np.logspace(-1, 5, 25),
            normalize_features=True,
        ),
    }
    for model_name, model in linear_specs.items():
        t0 = time.time()
        model.fit(X_train_mean, Y_train)
        preds = model.predict(X_test_mean)
        df_eval, summary = evaluate_predictions(preds, Y_test, gene_ids, gene_meta)
        summary["elapsed_sec"] = round(time.time() - t0, 2)
        summary["feature_dim"] = feature_dim
        df_eval.to_csv(out_dir / f"{backbone_key}_{model_name}_gene_evaluations.csv", index=False)
        model_summaries[model_name] = summary
        eval_dfs[model_name] = df_eval
        logger.info(
            f"   [{backbone_key}/{model_name}] Test Mean r={summary['mean_pearson_r']:.4f} | "
            f"Median r={summary['median_pearson_r']:.4f} | Median rho={summary['median_spearman_rho']:.4f} | "
            f"FDR<0.05={summary['significant_genes_spearman_fdr05']}"
        )

    # 2. Deep MIL & LoRA Adapter (canonical src/ modules, zero-leakage standardized bags, HybridMSEPearsonLoss)
    train_bags_t, val_bags_t, test_bags_t = standardize_bags_zero_leakage(bags, train_pids, val_pids, test_pids)
    deep_builders = {
        "gated_attention_mil": lambda: MILRegressor(
            input_dim=feature_dim, hidden_dim=256, output_dim=n_genes, dropout=0.35
        ),
        "lora_foundation_adapter": lambda: FoundationModelAdapter(
            foundation_dim=feature_dim, n_genes=n_genes, adapter_rank=32, dropout=0.30
        ),
    }

    for model_name, builder in deep_builders.items():
        t0 = time.time()
        preds, best_val_r, best_epoch = train_and_eval_deep_model(
            model_builder=builder,
            train_bags=train_bags_t,
            Y_train=Y_train,
            val_bags=val_bags_t,
            Y_val=Y_val,
            test_bags=test_bags_t,
            device=device,
            epochs=epochs,
            batch_size=21,
            lr=3e-4,
            weight_decay=1e-2,
            seed=seed,
            label=f"{backbone_key}/{model_name}",
            logger=logger,
        )
        df_eval, summary = evaluate_predictions(preds, Y_test, gene_ids, gene_meta)
        summary["elapsed_sec"] = round(time.time() - t0, 2)
        summary["feature_dim"] = feature_dim
        summary["best_val_median_pearson_r"] = float(best_val_r)
        summary["best_epoch"] = int(best_epoch)
        df_eval.to_csv(out_dir / f"{backbone_key}_{model_name}_gene_evaluations.csv", index=False)
        model_summaries[model_name] = summary
        eval_dfs[model_name] = df_eval
        logger.info(
            f"   [{backbone_key}/{model_name}] Test Mean r={summary['mean_pearson_r']:.4f} | "
            f"Median r={summary['median_pearson_r']:.4f} | Median rho={summary['median_spearman_rho']:.4f} | "
            f"FDR<0.05={summary['significant_genes_spearman_fdr05']}"
        )

    return model_summaries, eval_dfs


def compute_head_to_head_deltas(
    phikon_results: Dict[str, Dict],
    resnet_results: Dict[str, Dict],
    phikon_dfs: Dict[str, pd.DataFrame],
    resnet_dfs: Dict[str, pd.DataFrame],
) -> Dict[str, Dict]:
    """Compute paired Phikon minus ResNet-50 improvements and Wilcoxon p-values."""
    deltas = {}
    for model_name in phikon_results:
        ph_s = phikon_results[model_name]
        rn_s = resnet_results[model_name]
        ph_r = phikon_dfs[model_name]["pearson_r"].to_numpy()
        rn_r = resnet_dfs[model_name]["pearson_r"].to_numpy()
        diff = ph_r - rn_r
        try:
            _, wilcoxon_p = stats.wilcoxon(ph_r, rn_r, alternative="two-sided")
            wilcoxon_p = float(wilcoxon_p)
        except Exception:
            wilcoxon_p = 1.0

        deltas[model_name] = {
            "delta_median_pearson_r": float(ph_s["median_pearson_r"] - rn_s["median_pearson_r"]),
            "delta_mean_pearson_r": float(ph_s["mean_pearson_r"] - rn_s["mean_pearson_r"]),
            "delta_median_spearman_rho": float(ph_s["median_spearman_rho"] - rn_s["median_spearman_rho"]),
            "delta_mean_spearman_rho": float(ph_s["mean_spearman_rho"] - rn_s["mean_spearman_rho"]),
            "delta_significant_fdr05": int(
                ph_s["significant_genes_spearman_fdr05"] - rn_s["significant_genes_spearman_fdr05"]
            ),
            "pct_genes_phikon_higher_r": float(np.mean(diff > 0) * 100.0),
            "wilcoxon_p_value": wilcoxon_p,
        }
    return deltas


def main():
    parser = argparse.ArgumentParser(description="Head-to-Head Phikon ViT-B/16 vs ResNet-50 Benchmark")
    parser.add_argument("--mappings-csv", default="data/mappings/paired_samples_full_cohort.csv")
    parser.add_argument("--splits-dir", default="splits")
    parser.add_argument("--wsi-dir", default="data/wsi")
    parser.add_argument("--expr-dir", default="data/expression")
    parser.add_argument("--resnet-dir", default="data/features")
    parser.add_argument("--phikon-dir", default="data/features_phikon")
    parser.add_argument("--out-dir", default="results/phikon_vs_resnet50_benchmark_v2")
    parser.add_argument("--max-patches-per-slide", type=int, default=192)
    parser.add_argument("--n-genes", type=int, default=1000)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size-extract", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    logger = setup_logging()
    set_all_seeds(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() and args.device == "cuda" else "cpu")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    resnet_h5_dir = Path(args.resnet_dir) / "slide_features"
    phikon_dir = Path(args.phikon_dir)
    phikon_h5_dir = phikon_dir / "slide_features"

    # 1. Deterministic 120-patient Primary Tumor cohort
    cohort_df = select_cohort_120(
        mappings_csv=Path(args.mappings_csv),
        splits_dir=Path(args.splits_dir),
        wsi_dir=Path(args.wsi_dir),
        resnet_h5_dir=resnet_h5_dir,
        expr_dir=Path(args.expr_dir),
        seed=args.seed,
        n_train=84,
        n_val=18,
        n_test=18,
        logger=logger,
    )
    cohort_df.to_csv(out_dir / "cohort_120_manifest.csv", index=False)

    # 2. Extract real owkin/phikon 768D embeddings on exact cached QC coordinates
    slide_stems = cohort_df["slide_stem"].tolist()
    extract_features_for_slides(
        wsi_dir=Path(args.wsi_dir),
        out_dir=phikon_dir,
        backbone="phikon",
        tile_size=512,
        step=256,
        batch_size=args.batch_size_extract,
        max_patches_per_slide=args.max_patches_per_slide,
        device_str=args.device,
        coords_cache_dir=resnet_h5_dir,
        slide_stems=slide_stems,
        num_workers=args.num_workers,
        use_amp=True,
        logger=logger,
    )

    # 3. Verify 1-to-1 coordinate parity & non-NaN 768D vs 2048D slide bags
    phikon_bags, resnet_bags, patch_counts = load_aligned_backbone_bags(
        cohort_df=cohort_df,
        phikon_h5_dir=phikon_h5_dir,
        resnet_h5_dir=resnet_h5_dir,
        max_patches=args.max_patches_per_slide,
        logger=logger,
    )

    # 4. Load STAR tpm_unstranded & select top-1000 protein-coding genes strictly on 84 train patients
    expr_df, gene_meta = load_star_expression_and_select_genes(
        cohort_df=cohort_df,
        expr_dir=Path(args.expr_dir),
        n_genes=args.n_genes,
        logger=logger,
    )

    # 5. Controlled head-to-head benchmark across both backbones
    phikon_results, phikon_dfs = run_benchmark_for_backbone(
        backbone_key="phikon",
        backbone_label="Owkin Phikon (ViT-B/16, 768D)",
        bags=phikon_bags,
        cohort_df=cohort_df,
        expr_df=expr_df,
        gene_meta=gene_meta,
        out_dir=out_dir,
        device=device,
        epochs=args.epochs,
        seed=args.seed,
        logger=logger,
    )

    resnet_results, resnet_dfs = run_benchmark_for_backbone(
        backbone_key="resnet50",
        backbone_label="ImageNet ResNet-50 (CNN, 2048D)",
        bags=resnet_bags,
        cohort_df=cohort_df,
        expr_df=expr_df,
        gene_meta=gene_meta,
        out_dir=out_dir,
        device=device,
        epochs=args.epochs,
        seed=args.seed,
        logger=logger,
    )

    deltas = compute_head_to_head_deltas(phikon_results, resnet_results, phikon_dfs, resnet_dfs)

    report = {
        "benchmark_name": "Phikon ViT-B/16 (768D) vs. ImageNet ResNet-50 (2048D)",
        "cohort": {
            "dataset": "TCGA-COAD Primary Tumor (sample_type_wsi == sample_type_rna)",
            "seed": args.seed,
            "n_patients_total": int(len(cohort_df)),
            "n_train": int((cohort_df["split"] == "train").sum()),
            "n_val": int((cohort_df["split"] == "val").sum()),
            "n_test": int((cohort_df["split"] == "test").sum()),
            "patches_per_slide_target": int(args.max_patches_per_slide),
            "total_patches_evaluated": int(sum(patch_counts.values())),
            "exact_coordinate_parity": True,
        },
        "genes": {
            "n_genes": int(len(expr_df)),
            "selection_rule": "Top protein_coding (+ IGKC) by variance strictly on 84 train patients + Hypothesis A-E core panel",
            "expression_transform": "log2(tpm_unstranded + 1)",
            "hypothesis_genes_included": sorted(list(set(gene_meta["gene_name"]) & set(HYPOTHESIS_CORE_GENES))),
        },
        "backbones": {
            "phikon": {
                "model_id": "owkin/phikon",
                "architecture": "ViT-Base/16 (40M+ TCGA tiles)",
                "feature_dim": 768,
                "models": phikon_results,
            },
            "resnet50": {
                "model_id": "timm/resnet50",
                "architecture": "ResNet-50 (ImageNet-1k)",
                "feature_dim": 2048,
                "models": resnet_results,
            },
        },
        "head_to_head_delta_phikon_minus_resnet50": deltas,
        "fdr_test_sidedness": "one_sided_greater_spearman_and_pearson",
        "ssl_pretraining_overlap_caveat": (
            "Owkin Phikon (owkin/phikon, ViT-Base/16) was self-supervised (iBOT) pretrained on ~40M "
            "pan-cancer TCGA histopathology tiles, which includes TCGA-COAD diagnostic slides from the same "
            "public TCGA cohort. Although RNA-seq expression labels were never observed during SSL pretraining, "
            "unsupervised visual exposure to TCGA-COAD tissue morphology distinguishes Phikon from ImageNet-1k ResNet-50."
        ),
    }

    report_path = out_dir / "comparison_report.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)

    logger.info("\n" + "=" * 72)
    logger.info("HEAD-TO-HEAD SUMMARY: Phikon (768D) vs ResNet-50 (2048D)")
    for m_name, d in deltas.items():
        ph_r = phikon_results[m_name]["median_pearson_r"]
        rn_r = resnet_results[m_name]["median_pearson_r"]
        ph_sig = phikon_results[m_name]["significant_genes_spearman_fdr05"]
        rn_sig = resnet_results[m_name]["significant_genes_spearman_fdr05"]
        logger.info(
            f"  {m_name:24s} | Phikon med r={ph_r:.4f} (FDR={ph_sig:3d}) | "
            f"ResNet-50 med r={rn_r:.4f} (FDR={rn_sig:3d}) | "
            f"Delta={d['delta_median_pearson_r']:+.4f} (Wilcoxon p={d['wilcoxon_p_value']:.2e})"
        )
    logger.info(f"Saved comparison report to: {report_path}")
    logger.info("=" * 72)


if __name__ == "__main__":
    main()
