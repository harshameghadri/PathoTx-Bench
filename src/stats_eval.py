#!/usr/bin/env python3
"""
Statistical Rigor, Calibration, Patient-Level Resampling, and CAMERA VIF Enrichment.

Addresses gene-level pseudo-replication by performing uncertainty quantification and
paired hypothesis tests strictly at the independent patient level, while correcting
pathway enrichment tests for train-set inter-gene correlation via CAMERA VIF
(Wu & Smyth, Nucleic Acids Research, 2012).
"""

from typing import Any, Dict, List, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy import stats

try:
    from src.utils import apply_fdr_correction
except ImportError:
    from utils import apply_fdr_correction  # type: ignore


def vectorized_pearson_r(preds: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """
    Compute exact per-gene Pearson r across N patients and G genes in float64.
    Genes with zero prediction variance or zero target variance return 0.0.
    """
    p = np.asarray(preds, dtype=np.float64)
    t = np.asarray(targets, dtype=np.float64)
    if p.shape != t.shape:
        raise ValueError(f"Shape mismatch between preds {p.shape} and targets {t.shape}")
    if p.ndim != 2:
        raise ValueError(f"Expected 2D (N, G) arrays, got {p.ndim}D")
    n, g = p.shape
    if n < 3 or g == 0:
        return np.zeros(g, dtype=np.float64)

    p_c = p - p.mean(axis=0, keepdims=True)
    t_c = t - t.mean(axis=0, keepdims=True)
    p_ss = np.sum(p_c * p_c, axis=0)
    t_ss = np.sum(t_c * t_c, axis=0)
    denom = np.sqrt(p_ss * t_ss)
    valid = (denom > 1e-12) & (p_ss > 1e-12) & (t_ss > 1e-12)
    r = np.zeros(g, dtype=np.float64)
    r[valid] = np.clip(np.sum(p_c[:, valid] * t_c[:, valid], axis=0) / denom[valid], -1.0, 1.0)
    return r


def compute_calibration_metrics(preds: np.ndarray, targets: np.ndarray) -> Dict[str, Any]:
    """
    Compute per-gene coefficient of determination (R^2), MSE, and Cox OLS calibration
    slope (slope of observed Y regressed on predicted Y_hat: Cov(Y_hat, Y) / Var(Y_hat)).
    """
    p = np.asarray(preds, dtype=np.float64)
    t = np.asarray(targets, dtype=np.float64)
    if p.shape != t.shape:
        raise ValueError(f"Shape mismatch between preds {p.shape} and targets {t.shape}")
    if p.ndim != 2 or p.shape[0] == 0 or p.shape[1] == 0:
        raise ValueError(f"Non-empty 2D arrays required, got {p.shape}")

    mse = np.mean((p - t) ** 2, axis=0)
    p_c = p - p.mean(axis=0, keepdims=True)
    t_c = t - t.mean(axis=0, keepdims=True)
    var_p = np.mean(p_c * p_c, axis=0)
    var_t = np.mean(t_c * t_c, axis=0)
    cov = np.mean(p_c * t_c, axis=0)

    r2 = np.where(var_t > 1e-12, 1.0 - (mse / np.maximum(var_t, 1e-12)), 0.0)
    ols_slope = np.where(var_p > 1e-12, cov / np.maximum(var_p, 1e-12), 0.0)

    return {
        "mean_r2": float(np.mean(r2)),
        "median_r2": float(np.median(r2)),
        "pct_r2_gt_0": float(100.0 * np.mean(r2 > 0.0)),
        "mean_mse": float(np.mean(mse)),
        "median_mse": float(np.median(mse)),
        "median_ols_slope": float(np.median(ols_slope)),
        "mean_ols_slope": float(np.mean(ols_slope)),
        "per_gene_r2": r2,
        "per_gene_mse": mse,
        "per_gene_ols_slope": ols_slope,
    }


def patient_bootstrap_ci(
    preds: np.ndarray,
    targets: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, float]:
    """
    Estimate 95% confidence intervals for gene-wise median/mean Pearson r by
    resampling the N independent patients with replacement.
    """
    p = np.asarray(preds, dtype=np.float64)
    t = np.asarray(targets, dtype=np.float64)
    if p.shape != t.shape or p.ndim != 2:
        raise ValueError(f"Expected matched 2D (N, G) arrays, got {p.shape} vs {t.shape}")
    if n_boot < 10:
        raise ValueError(f"n_boot must be >= 10, got {n_boot}")

    n_patients, n_genes = p.shape
    pt_r = vectorized_pearson_r(p, t)
    point_med = float(np.median(pt_r))
    point_mean = float(np.mean(pt_r))

    rng = np.random.default_rng(seed)
    boot_meds = np.empty(n_boot, dtype=np.float64)
    boot_means = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n_patients, size=n_patients)
        r_b = vectorized_pearson_r(p[idx], t[idx])
        boot_meds[b] = float(np.median(r_b))
        boot_means[b] = float(np.mean(r_b))

    return {
        "point_median_r": point_med,
        "ci95_low": float(np.percentile(boot_meds, 2.5)),
        "ci95_high": float(np.percentile(boot_meds, 97.5)),
        "boot_se_median_r": float(np.std(boot_meds, ddof=1)),
        "point_mean_r": point_mean,
        "mean_ci95_low": float(np.percentile(boot_means, 2.5)),
        "mean_ci95_high": float(np.percentile(boot_means, 97.5)),
        "n_patients": int(n_patients),
        "n_genes": int(n_genes),
        "n_boot": int(n_boot),
    }


def paired_patient_bootstrap_and_swap(
    preds_a: np.ndarray,
    preds_b: np.ndarray,
    targets: np.ndarray,
    n_boot: int = 2000,
    n_perm: int = 2000,
    seed: int = 42,
) -> Dict[str, float]:
    """
    Compare Model A minus Model B cleanly at the patient level via:
      1. Paired patient bootstrap 95% CI on median_g r(A, Y) - median_g r(B, Y)
      2. Paired patient-swap permutation test flipping patient i's (A_i, B_i) vectors
    """
    pa = np.asarray(preds_a, dtype=np.float64)
    pb = np.asarray(preds_b, dtype=np.float64)
    y = np.asarray(targets, dtype=np.float64)
    if not (pa.shape == pb.shape == y.shape) or pa.ndim != 2:
        raise ValueError(f"Expected equal 2D shapes, got {pa.shape}, {pb.shape}, {y.shape}")
    if n_boot < 10 or n_perm < 10:
        raise ValueError("n_boot and n_perm must both be >= 10")

    n_patients, n_genes = pa.shape
    r_a = vectorized_pearson_r(pa, y)
    r_b = vectorized_pearson_r(pb, y)
    obs_delta = float(np.median(r_a) - np.median(r_b))

    rng = np.random.default_rng(seed)
    boot_deltas = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n_patients, size=n_patients)
        y_b = y[idx]
        ra_b = vectorized_pearson_r(pa[idx], y_b)
        rb_b = vectorized_pearson_r(pb[idx], y_b)
        boot_deltas[b] = float(np.median(ra_b) - np.median(rb_b))

    perm_deltas = np.empty(n_perm, dtype=np.float64)
    for k in range(n_perm):
        swap = (rng.random(n_patients) < 0.5)[:, None]
        a_perm = np.where(swap, pb, pa)
        b_perm = np.where(swap, pa, pb)
        perm_deltas[k] = float(np.median(vectorized_pearson_r(a_perm, y)) - np.median(vectorized_pearson_r(b_perm, y)))

    p_two = float((np.sum(np.abs(perm_deltas) >= abs(obs_delta) - 1e-12) + 1.0) / (n_perm + 1.0))
    p_greater = float((np.sum(perm_deltas >= obs_delta - 1e-12) + 1.0) / (n_perm + 1.0))

    return {
        "median_r_a": float(np.median(r_a)),
        "median_r_b": float(np.median(r_b)),
        "delta_median_r": obs_delta,
        "ci95_low": float(np.percentile(boot_deltas, 2.5)),
        "ci95_high": float(np.percentile(boot_deltas, 97.5)),
        "boot_frac_gt_0": float(np.mean(boot_deltas > 0.0)),
        "swap_p_value": p_two,
        "swap_p_greater": p_greater,
        "n_patients": int(n_patients),
        "n_genes": int(n_genes),
        "n_boot": int(n_boot),
        "n_perm": int(n_perm),
    }


def compute_camera_vif_enrichment(
    gene_scores: pd.Series,
    gene_sets: Mapping[str, Sequence[str]],
    train_expr_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Competitive gene-set test accounting for inter-gene expression correlation
    on the training cohort via Wu & Smyth (2012) CAMERA Variance Inflation Factor:
        VIF = 1 + (m - 1) * rho_bar_train
    """
    common_genes = [g for g in gene_scores.index if g in train_expr_df.index]
    if len(common_genes) < 5:
        raise ValueError(
            f"Need >= 5 overlapping genes between gene_scores and train_expr_df; got {len(common_genes)}"
        )

    scores = gene_scores.loc[common_genes].astype(np.float64)
    universe_set = set(common_genes)
    n_total = len(common_genes)

    # Pre-normalize training expression rows to zero-mean unit-L2-norm vectors
    expr_mat = train_expr_df.loc[common_genes].to_numpy(dtype=np.float64)
    expr_c = expr_mat - expr_mat.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(expr_c, axis=1, keepdims=True)
    expr_norm = np.divide(expr_c, np.maximum(norms, 1e-12), where=norms > 1e-12, out=np.zeros_like(expr_c))
    gene_to_row = {g: idx for idx, g in enumerate(common_genes)}

    rows: List[Dict[str, Any]] = []
    for set_name, raw_members in gene_sets.items():
        members = [g for g in dict.fromkeys(raw_members) if g in universe_set]
        m = len(members)
        n_out = n_total - m
        if m < 2 or n_out < 2 or n_total < 4:
            continue

        in_scores = scores.loc[members].to_numpy(dtype=np.float64)
        out_members = [g for g in common_genes if g not in set(members)]
        out_scores = scores.loc[out_members].to_numpy(dtype=np.float64)

        mean_in = float(np.mean(in_scores))
        mean_out = float(np.mean(out_scores))
        delta = mean_in - mean_out

        # Exact mean off-diagonal correlation without materializing full m x m matrix
        idx_rows = [gene_to_row[g] for g in members]
        sub_norm = expr_norm[idx_rows]
        sum_vec = sub_norm.sum(axis=0)
        total_corr_sum = float(np.dot(sum_vec, sum_vec))
        diag_sum = float(np.sum(np.square(sub_norm)))
        mean_corr = (total_corr_sum - diag_sum) / float(m * (m - 1))
        vif = max(1e-6, 1.0 + float(m - 1) * float(mean_corr))

        var_in = float(np.var(in_scores, ddof=1))
        var_out = float(np.var(out_scores, ddof=1))
        pooled_var = ((m - 1) * var_in + (n_out - 1) * var_out) / float(n_total - 2)
        se_camera = float(np.sqrt(max(pooled_var, 0.0) * (vif / float(m) + 1.0 / float(n_out))))

        if se_camera > 1e-12:
            t_stat = float(delta / se_camera)
            p_val = float(np.clip(stats.t.sf(t_stat, df=n_total - 2), 0.0, 1.0))
        else:
            t_stat = 0.0
            p_val = 1.0

        rows.append(
            {
                "gene_set": str(set_name),
                "n_genes": int(m),
                "mean_in": mean_in,
                "mean_out": mean_out,
                "delta": delta,
                "mean_intergene_corr": float(mean_corr),
                "vif": float(vif),
                "t_stat": t_stat,
                "p_value": p_val,
            }
        )

    out_df = pd.DataFrame(rows)
    if not out_df.empty:
        _, q_values = apply_fdr_correction(out_df["p_value"].tolist())
        out_df["q_value"] = np.asarray(q_values, dtype=np.float64)
        out_df = out_df.sort_values(by=["q_value", "p_value"], ascending=True).reset_index(drop=True)
    else:
        out_df = pd.DataFrame(
            columns=[
                "gene_set", "n_genes", "mean_in", "mean_out", "delta",
                "mean_intergene_corr", "vif", "t_stat", "p_value", "q_value",
            ]
        )
    return out_df
