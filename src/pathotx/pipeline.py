"""
Core orchestration functions for all 13 PathoTx-Bench CLI subcommands.

Delegates all neural architectures, linear baselines, and loss functions directly
to ``src/models/`` and ``src/train_mil.py`` (Single Source of Truth).
"""

from __future__ import annotations

import html
import inspect
import json
import logging
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from scipy import stats
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset

try:
    import tifffile  # type: ignore

    _HAS_TIFFFILE = True
except ImportError:
    tifffile = None
    _HAS_TIFFFILE = False

from pathotx._constants import DEEP_MODEL_NAMES
from pathotx.config import BenchmarkConfig, load_benchmark_config
from pathotx.io.bags import BagData, read_bag, resolve_bag_path, write_bag
from pathotx.io.expression import (
    filter_by_biotype,
    load_expression_for_samplesheet,
    select_top_variable_genes,
    strip_ensembl_version,
)
from pathotx.io.importers.tcga import import_tcga_to_samplesheet
from pathotx.io.samplesheet import load_and_validate_samplesheet
from pathotx.io.wsi import (
    WSIReader,
    extract_candidate_coords,
    is_patch_valid,
    resolve_mpp,
    spatial_grid_subsample,
)

logger = logging.getLogger("pathotx")


def _import_canonical_models() -> Dict[str, Any]:
    """
    Import canonical architectures and loss functions from ``src/models/`` and
    ``src/train_mil.py`` without duplicating any neural network definitions.
    """
    repo_root = Path(__file__).resolve().parents[2]
    if (repo_root / "src" / "models").is_dir() and str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    try:
        from src.models.linear_baselines import LinearBaseline, MeanPredictor
        from src.models.loss_functions import HybridMSEPearsonLoss
        from src.models.spatial_graph_models import EdgeAwareSpatialTransformer, PatchGCNRegressor
        from src.models.transformer_models import (
            CrossModalTransformer,
            FoundationModelAdapter,
            M2OSTRegressor,
        )
        from src.train_mil import MILRegressor
    except ImportError:
        from models.linear_baselines import LinearBaseline, MeanPredictor  # type: ignore
        from models.loss_functions import HybridMSEPearsonLoss  # type ignore
        from models.spatial_graph_models import (  # type: ignore
            EdgeAwareSpatialTransformer,
            PatchGCNRegressor,
        )
        from models.transformer_models import (  # type: ignore
            CrossModalTransformer,
            FoundationModelAdapter,
            M2OSTRegressor,
        )
        from train_mil import MILRegressor  # type: ignore

    return {
        "LinearBaseline": LinearBaseline,
        "MeanPredictor": MeanPredictor,
        "HybridMSEPearsonLoss": HybridMSEPearsonLoss,
        "MILRegressor": MILRegressor,
        "FoundationModelAdapter": FoundationModelAdapter,
        "PatchGCNRegressor": PatchGCNRegressor,
        "EdgeAwareSpatialTransformer": EdgeAwareSpatialTransformer,
        "M2OSTRegressor": M2OSTRegressor,
        "CrossModalTransformer": CrossModalTransformer,
    }


def _import_foundation_loader():
    """Import canonical ``load_foundation_extractor`` from ``src/models/foundation_models.py``."""
    repo_root = Path(__file__).resolve().parents[2]
    if (repo_root / "src" / "models").is_dir() and str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    try:
        from src.models.foundation_models import load_foundation_extractor
    except ImportError:
        from models.foundation_models import load_foundation_extractor  # type: ignore
    return load_foundation_extractor


# ---------------------------------------------------------------------------
# Statistical & Evaluation Utilities
# ---------------------------------------------------------------------------


def compute_bh_q_values(p_values: np.ndarray) -> np.ndarray:
    """Compute Benjamini-Hochberg FDR adjusted q-values, safely handling empty arrays."""
    p_arr = np.asarray(p_values, dtype=np.float64)
    n = len(p_arr)
    if n == 0:
        return np.array([], dtype=np.float64)
    p_clean = np.where(np.isfinite(p_arr), np.clip(p_arr, 0.0, 1.0), 1.0)
    order = np.argsort(p_clean)
    sorted_p = p_clean[order]
    q_vals = np.zeros(n, dtype=np.float64)
    cummin = 1.0
    for i in range(n - 1, -1, -1):
        rank = i + 1
        q = min(cummin, sorted_p[i] * n / float(rank))
        cummin = q
        q_vals[order[i]] = min(1.0, max(0.0, q))
    return q_vals


def _one_sided_pearsonr(y_pred: np.ndarray, y_true: np.ndarray) -> Tuple[float, float]:
    """One-sided (``alternative='greater'``) Pearson r and p-value; constant arrays yield r=0.0."""
    mask = np.isfinite(y_pred) & np.isfinite(y_true)
    if int(mask.sum()) < 3:
        return 0.0, 1.0
    p = y_pred[mask]
    t = y_true[mask]
    if np.std(p) <= 1e-8 or np.std(t) <= 1e-8:
        return 0.0, 1.0
    try:
        r, p_val = stats.pearsonr(p, t, alternative="greater")
    except TypeError:
        r, p_two = stats.pearsonr(p, t)
        if not np.isfinite(r) or not np.isfinite(p_two):
            return 0.0, 1.0
        p_val = p_two / 2.0 if r >= 0 else 1.0 - p_two / 2.0
    r_val = float(r) if np.isfinite(r) else 0.0
    p_clean = float(np.clip(p_val, 0.0, 1.0)) if np.isfinite(p_val) else 1.0
    return r_val, p_clean


def _one_sided_spearmanr(y_pred: np.ndarray, y_true: np.ndarray) -> Tuple[float, float]:
    """One-sided (``alternative='greater'``) Spearman rho and p-value; constant arrays yield rho=0.0."""
    mask = np.isfinite(y_pred) & np.isfinite(y_true)
    n = int(mask.sum())
    if n < 3:
        return 0.0, 1.0
    p = y_pred[mask]
    t = y_true[mask]
    if np.std(p) <= 1e-8 or np.std(t) <= 1e-8:
        return 0.0, 1.0
    try:
        rho, sp_val = stats.spearmanr(p, t, alternative="greater")
    except TypeError:
        rho, _ = stats.spearmanr(p, t)
        if not np.isfinite(rho):
            return 0.0, 1.0
        if rho >= 1.0 - 1e-12:
            sp_val = 0.0
        elif rho <= -1.0 + 1e-12:
            sp_val = 1.0
        else:
            t_stat = float(rho) * math.sqrt((n - 2) / max(1e-12, 1.0 - float(rho) ** 2))
            sp_val = float(stats.t.sf(t_stat, df=n - 2))
    rho_val = float(rho) if np.isfinite(rho) else 0.0
    sp_clean = float(np.clip(sp_val, 0.0, 1.0)) if np.isfinite(sp_val) else 1.0
    return rho_val, sp_clean


def evaluate_predictions(
    preds: np.ndarray,
    targets: np.ndarray,
    genes: Sequence[str],
    gene_names: Sequence[str],
    gene_types: Sequence[str],
) -> pd.DataFrame:
    """Evaluate per-gene one-sided predictability and BH-FDR without dropping constant genes."""
    rows: List[Dict[str, Any]] = []
    n_genes = min(preds.shape[1], len(genes))
    for i in range(n_genes):
        p = preds[:, i]
        t = targets[:, i]
        mask = np.isfinite(p) & np.isfinite(t)
        pr, pp = _one_sided_pearsonr(p, t)
        sr, sp = _one_sided_spearmanr(p, t)
        mse = float(np.mean((p[mask] - t[mask]) ** 2)) if int(mask.sum()) > 0 else float("nan")
        mae = float(np.mean(np.abs(p[mask] - t[mask]))) if int(mask.sum()) > 0 else float("nan")
        rows.append(
            {
                "gene": str(genes[i]),
                "gene_name": str(gene_names[i]),
                "gene_type": str(gene_types[i]),
                "gene_idx": int(i),
                "pearson_r": pr,
                "pearson_p": pp,
                "spearman_rho": sr,
                "spearman_p": sp,
                "mse": mse,
                "mae": mae,
            }
        )

    df = pd.DataFrame(rows)
    df["pearson_q"] = compute_bh_q_values(df["pearson_p"].to_numpy())
    df["spearman_q"] = compute_bh_q_values(df["spearman_p"].to_numpy())
    df["spearman_significant_fdr"] = df["spearman_q"] < 0.05
    df["pearson_significant_fdr"] = df["pearson_q"] < 0.05
    df["significant_fdr"] = df["spearman_q"] < 0.05
    return df


def summarize_eval_df(df_eval: pd.DataFrame) -> Dict[str, Any]:
    """Compute scalar benchmark summary statistics from a per-gene evaluation DataFrame."""
    top_genes = (
        df_eval.sort_values(by="pearson_r", ascending=False)[
            ["gene", "gene_name", "gene_type", "pearson_r", "spearman_rho", "spearman_q"]
        ]
        .head(10)
        .to_dict(orient="records")
    )
    return {
        "n_genes": int(len(df_eval)),
        "mean_pearson_r": float(df_eval["pearson_r"].mean()),
        "median_pearson_r": float(df_eval["pearson_r"].median()),
        "mean_spearman_rho": float(df_eval["spearman_rho"].mean()),
        "median_spearman_rho": float(df_eval["spearman_rho"].median()),
        "mean_mse": float(df_eval["mse"].mean()),
        "mean_mae": float(df_eval["mae"].mean()),
        "significant_genes_fdr05": int((df_eval["spearman_q"] < 0.05).sum()),
        "significant_genes_pearson_fdr05": int((df_eval["pearson_q"] < 0.05).sum()),
        "top_correlated_genes": top_genes,
    }


def _fast_median_pearson(preds: np.ndarray, targets: np.ndarray) -> float:
    """Fast vectorized per-gene median Pearson r for validation checkpoint selection."""
    if preds.shape[0] < 3 or preds.shape[1] == 0:
        return 0.0
    p_c = preds - preds.mean(axis=0, keepdims=True)
    t_c = targets - targets.mean(axis=0, keepdims=True)
    denom = np.sqrt(np.sum(p_c ** 2, axis=0) * np.sum(t_c ** 2, axis=0))
    r = np.zeros(preds.shape[1], dtype=np.float64)
    valid = denom > 1e-12
    r[valid] = np.sum(p_c[:, valid] * t_c[:, valid], axis=0) / denom[valid]
    return float(np.median(r))


def _safe_wilcoxon(r_a: np.ndarray, r_b: np.ndarray) -> Dict[str, Any]:
    """Paired two-sided Wilcoxon signed-rank test across aligned genes."""
    a = np.asarray(r_a, dtype=np.float64)
    b = np.asarray(r_b, dtype=np.float64)
    diff = a - b
    if len(diff) == 0 or np.allclose(diff, 0.0):
        return {
            "n_genes": int(len(diff)),
            "median_a": float(np.median(a)) if len(a) else 0.0,
            "median_b": float(np.median(b)) if len(b) else 0.0,
            "median_diff": 0.0,
            "mean_diff": 0.0,
            "pct_a_gt_b": 0.0,
            "wilcoxon_stat": 0.0,
            "p_value": 1.0,
        }
    stat, p_val = stats.wilcoxon(a, b, alternative="two-sided", zero_method="wilcox")
    return {
        "n_genes": int(len(diff)),
        "median_a": float(np.median(a)),
        "median_b": float(np.median(b)),
        "median_diff": float(np.median(diff)),
        "mean_diff": float(np.mean(diff)),
        "pct_a_gt_b": float(100.0 * np.mean(a > b)),
        "wilcoxon_stat": float(stat),
        "p_value": float(p_val),
    }


def _set_seeds(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _resolve_device(device_str: str) -> torch.device:
    req = str(device_str).strip().lower()
    if req == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if req == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(req)


# ---------------------------------------------------------------------------
# Subcommand 1: validate
# ---------------------------------------------------------------------------


def run_validate(
    samplesheet_path: Union[str, Path],
    config_path: Optional[Union[str, Path]],
    out_json: Union[str, Path],
) -> Dict[str, Any]:
    """Validate universal samplesheet and config alignment, writing JSON summary."""
    cfg = load_benchmark_config(config_path)
    _, report = load_and_validate_samplesheet(
        samplesheet_path,
        expr_matrix_path=cfg.expr_matrix,
        verify_files=True,
        require_expr=False,
    )
    payload = {
        "status": "VALID",
        "project": cfg.project_name,
        "qc_preset": cfg.qc.preset,
        "backbone": cfg.backbone,
        "expr_transform": cfg.expr_transform,
        **report.to_dict(),
    }
    out_p = Path(out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


# ---------------------------------------------------------------------------
# Subcommand 2: split
# ---------------------------------------------------------------------------


def _hamilton_apportion(
    group_caps: Dict[str, int],
    total_target: int,
    rng: np.random.Generator,
) -> Dict[str, int]:
    """Apportion exact integer counts across strata without exceeding group capacity."""
    total_cap = sum(group_caps.values())
    if total_target < 0 or total_target > total_cap:
        raise ValueError(f"Cannot apportion {total_target} across capacity {total_cap}")
    if total_cap == 0:
        return {g: 0 for g in group_caps}
    exact = {g: group_caps[g] * total_target / float(total_cap) for g in group_caps}
    alloc = {g: min(group_caps[g], int(np.floor(exact[g]))) for g in group_caps}
    rem = total_target - sum(alloc.values())
    if rem > 0:
        tie = {g: float(rng.random()) for g in sorted(group_caps)}
        cands = sorted(
            [g for g in group_caps if alloc[g] < group_caps[g]],
            key=lambda g: (-(exact[g] - alloc[g]), tie[g], g),
        )
        for g in cands[:rem]:
            alloc[g] += 1
    return alloc


def run_split(
    samplesheet_path: Union[str, Path],
    config_path: Optional[Union[str, Path]],
    out_dir: Union[str, Path],
) -> Dict[str, Any]:
    """
    Create patient-disjoint train/val/test splits stratified by ``(site_id, tissue_type)``
    with automatic small-stratum pooling fallback.
    """
    cfg = load_benchmark_config(config_path)
    df, _ = load_and_validate_samplesheet(samplesheet_path, expr_matrix_path=cfg.expr_matrix, verify_files=True)
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    # Check if samplesheet already encodes a complete, valid patient-disjoint split
    if (df["split"] != "").all():
        splits: Dict[str, List[str]] = {
            s: sorted(df.loc[df["split"] == s, "patient_id"].unique().tolist())
            for s in ("train", "val", "test")
        }
        stratum_strategy = "preassigned"
    else:
        dedup = (
            df[["patient_id", "site_id", "tissue_type"]]
            .drop_duplicates(subset=["patient_id"], keep="first")
            .sort_values("patient_id")
            .reset_index(drop=True)
        )
        n_total = len(dedup)
        if n_total < 3:
            raise ValueError(f"Need at least 3 patients for train/val/test splitting, got {n_total}")

        # Build strata with small-stratum fallback (< 3 patients -> pool site -> pool tissue)
        pair_counts = dedup.groupby(["site_id", "tissue_type"])["patient_id"].transform("count")
        dedup["stratum"] = np.where(
            pair_counts >= 3,
            dedup["site_id"] + "::" + dedup["tissue_type"],
            "__OTHER_SITE__::" + dedup["tissue_type"],
        )
        strat_counts = dedup.groupby("stratum")["patient_id"].transform("count")
        dedup["stratum"] = np.where(strat_counts >= 3, dedup["stratum"], "__POOLED__")

        n_val = max(1, int(round(n_total * cfg.val_frac)))
        n_test = max(1, int(round(n_total * cfg.test_frac)))
        if n_val + n_test >= n_total:
            n_val = 1
            n_test = 1
        n_holdout = n_val + n_test

        rng = np.random.default_rng(cfg.seed)
        stratum_patients: Dict[str, List[str]] = {}
        for strat, grp in dedup.groupby("stratum", sort=True):
            pids = grp["patient_id"].tolist()
            perm = rng.permutation(len(pids))
            stratum_patients[str(strat)] = [pids[i] for i in perm]

        sizes = {s: len(p) for s, p in stratum_patients.items()}
        holdout_alloc = _hamilton_apportion(sizes, n_holdout, rng)
        val_alloc = _hamilton_apportion(holdout_alloc, n_val, rng)

        splits = {"train": [], "val": [], "test": []}
        for strat in sorted(stratum_patients):
            pids = stratum_patients[strat]
            h_cnt = holdout_alloc[strat]
            v_cnt = val_alloc[strat]
            t_cnt = h_cnt - v_cnt
            tr_cnt = len(pids) - h_cnt
            splits["train"].extend(pids[:tr_cnt])
            splits["val"].extend(pids[tr_cnt : tr_cnt + v_cnt])
            splits["test"].extend(pids[tr_cnt + v_cnt : tr_cnt + v_cnt + t_cnt])
        splits = {k: sorted(v) for k, v in splits.items()}
        stratum_strategy = "stratified_site_tissue_with_small_stratum_fallback"

    # Guarantee patient disjointness
    tr_s, va_s, te_s = set(splits["train"]), set(splits["val"]), set(splits["test"])
    if not (tr_s.isdisjoint(va_s) and tr_s.isdisjoint(te_s) and va_s.isdisjoint(te_s)):
        raise RuntimeError("Patient leakage detected across splits!")

    for split_name, pids in splits.items():
        (out_root / f"{split_name}_patients.json").write_text(
            json.dumps(pids, indent=2) + "\n", encoding="utf-8"
        )
        sub_df = df[df["patient_id"].isin(set(pids))].copy()
        sub_df["split"] = split_name
        sub_df.to_csv(out_root / f"{split_name}_samples.csv", index=False)

    summary = {
        "seed": int(cfg.seed),
        "strategy": stratum_strategy,
        "stratify_cols": list(cfg.stratify_cols),
        "n_patients": {k: len(v) for k, v in splits.items()},
        "n_slides": {
            k: int(df["patient_id"].isin(set(v)).sum()) for k, v in splits.items()
        },
    }
    (out_root / "split_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


# ---------------------------------------------------------------------------
# Subcommand 3: prepare-expr
# ---------------------------------------------------------------------------


def run_prepare_expr(
    samplesheet_path: Union[str, Path],
    splits_dir: Union[str, Path],
    config_path: Optional[Union[str, Path]],
    out_dir: Union[str, Path],
) -> Dict[str, Any]:
    """
    Ingest cohort gene expression, apply transform + optional biotype filtering,
    and select top-variance genes STRICTLY on training-split patients.
    """
    cfg = load_benchmark_config(config_path)
    df, _ = load_and_validate_samplesheet(
        samplesheet_path,
        expr_matrix_path=cfg.expr_matrix,
        verify_files=True,
        require_expr=True,
    )
    train_pids = json.loads((Path(splits_dir) / "train_patients.json").read_text(encoding="utf-8"))

    raw_expr, gene_meta = load_expression_for_samplesheet(
        df,
        expr_matrix_path=cfg.expr_matrix,
        count_col=cfg.count_col,
        transform=cfg.expr_transform,
    )

    curated = cfg.panels.get_curated_genes()
    force_genes = list(dict.fromkeys([*cfg.force_include_genes, *curated]))

    filtered_expr, filtered_meta = filter_by_biotype(
        raw_expr,
        gene_meta,
        allowed_biotypes=cfg.allowed_biotypes,
        force_include_genes=force_genes,
    )
    sel_expr, sel_meta, _ = select_top_variable_genes(
        filtered_expr,
        train_patient_ids=train_pids,
        n_genes=cfg.train.n_genes,
        gene_meta=filtered_meta,
        force_include_genes=force_genes,
    )

    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    sel_expr_out = sel_expr.copy()
    sel_expr_out.index.name = "gene_id"
    sel_expr_out.to_csv(out_root / "expression_matrix.tsv", sep="\t")
    sel_meta.to_csv(out_root / "gene_metadata.csv", index=False)

    summary = {
        "n_genes_raw": int(len(raw_expr)),
        "n_genes_after_biotype": int(len(filtered_expr)),
        "n_genes_selected": int(len(sel_expr)),
        "n_patients": int(sel_expr.shape[1]),
        "n_train_patients_used_for_variance": int(len([c for c in sel_expr.columns if c in set(train_pids)])),
        "transform": cfg.expr_transform,
        "zero_leakage_gene_selection": True,
    }
    (out_root / "prepare_expr_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


# ---------------------------------------------------------------------------
# Subcommand 4: extract
# ---------------------------------------------------------------------------


def _parse_slide_ids_arg(slide_ids: Optional[Sequence[str]]) -> Optional[set[str]]:
    """Parse ``--slide-ids`` given as comma-separated IDs, multiple tokens, or a path."""
    if not slide_ids:
        return None
    items: List[str] = []
    for token in slide_ids:
        p = Path(token)
        if p.is_file():
            if p.suffix.lower() == ".json":
                items.extend(str(x) for x in json.loads(p.read_text(encoding="utf-8")))
            elif p.suffix.lower() == ".csv":
                csv_df = pd.read_csv(p, dtype=str)
                col = "slide_id" if "slide_id" in csv_df.columns else csv_df.columns[0]
                items.extend(csv_df[col].dropna().astype(str).tolist())
            else:
                items.extend(line.strip() for line in p.read_text(encoding="utf-8").splitlines() if line.strip())
        else:
            items.extend(part.strip() for part in str(token).split(",") if part.strip())
    return set(items) if items else None


def _encode_synthetic_patches(images: Sequence[Image.Image]) -> np.ndarray:
    """
    Deterministic 64D RGB/texture patch feature encoder for ``--backbone synthetic``.
    Requires zero pretrained weights and preserves real image signal for fast E2E runs.
    """
    if not images:
        return np.zeros((0, 64), dtype=np.float32)

    rng = np.random.default_rng(12345)
    proj = rng.normal(0.0, 1.0 / math.sqrt(48.0), size=(48, 16)).astype(np.float32)

    feats = np.zeros((len(images), 64), dtype=np.float32)
    for i, img in enumerate(images):
        arr = np.asarray(img.resize((32, 32), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
        rgb_mean = arr.mean(axis=(0, 1))  # 3
        rgb_std = arr.std(axis=(0, 1))  # 3

        # 2x2 spatial quadrants RGB means -> 12
        q_feats = []
        for r0 in (0, 16):
            for c0 in (0, 16):
                q_feats.append(arr[r0 : r0 + 16, c0 : c0 + 16].mean(axis=(0, 1)))
        quad_vec = np.concatenate(q_feats, axis=0)  # 12

        # 3x3 grayscale grid -> 9
        gray = arr.mean(axis=2)
        g_small = cv2.resize(gray, (3, 3), interpolation=cv2.INTER_AREA).reshape(-1)  # 9

        # Gradient / Laplacian edge stats -> 5
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        grad_mag = np.sqrt(gx ** 2 + gy ** 2)
        lap = cv2.Laplacian(gray, cv2.CV_32F)
        edge_vec = np.array(
            [
                float(grad_mag.mean()),
                float(grad_mag.std()),
                float(lap.var()),
                float(np.mean(gray < 0.5)),
                float(np.mean(arr[:, :, 2] - arr[:, :, 0])),
            ],
            dtype=np.float32,
        )  # 5

        # 16-bin intensity/color histograms (6 R + 5 G + 5 B) -> 16
        h_r = np.histogram(arr[:, :, 0], bins=6, range=(0.0, 1.0))[0].astype(np.float32)
        h_g = np.histogram(arr[:, :, 1], bins=5, range=(0.0, 1.0))[0].astype(np.float32)
        h_b = np.histogram(arr[:, :, 2], bins=5, range=(0.0, 1.0))[0].astype(np.float32)
        hist_vec = np.concatenate([h_r, h_g, h_b]) / float(32 * 32)  # 16

        # 4x4x3 projected spatial patch -> 16
        tiny = cv2.resize(arr, (4, 4), interpolation=cv2.INTER_AREA).reshape(-1)
        proj_vec = tiny @ proj  # 16

        feats[i] = np.concatenate([rgb_mean, rgb_std, quad_vec, g_small, edge_vec, hist_vec, proj_vec])
    return feats.astype(np.float32, copy=False)


def run_extract(
    samplesheet_path: Union[str, Path],
    config_path: Optional[Union[str, Path]],
    out_dir: Union[str, Path],
    backbone: Optional[str] = None,
    slide_ids: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """
    Extract canonical HDF5 patch feature bags using ``WSIReader``, physical MPP cascade,
    active QC preset, and 2D spatially stratified grid subsampling.
    """
    cfg = load_benchmark_config(config_path)
    df, _ = load_and_validate_samplesheet(samplesheet_path, expr_matrix_path=cfg.expr_matrix, verify_files=True)
    target_ids = _parse_slide_ids_arg(slide_ids)
    if target_ids is not None:
        df = df[df["slide_id"].isin(target_ids)].copy()
        if df.empty:
            raise ValueError(f"No matching slides in samplesheet for slide_ids={sorted(target_ids)}")

    chosen_backbone = str(backbone or cfg.backbone).strip()
    device = _resolve_device(cfg.train.device)
    extractor = None
    if chosen_backbone.lower() != "synthetic":
        load_extractor = _import_foundation_loader()
        extractor = load_extractor(chosen_backbone, device=device)

    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    qc = cfg.qc

    slide_summaries: List[Dict[str, Any]] = []
    for _, row in df.iterrows():
        slide_id = str(row["slide_id"])
        slide_path = Path(str(row["slide_path"]))
        raw_mpp = row["mpp"]
        ss_mpp = float(raw_mpp) if pd.notna(raw_mpp) else None

        with WSIReader(slide_path) as reader:
            mpp, mpp_source = resolve_mpp(reader, samplesheet_mpp=ss_mpp, fallback_mpp=cfg.fallback_mpp)
            if cfg.target_mpp is not None and mpp > 0:
                scale_factor = float(cfg.target_mpp) / mpp
                read_size_px = max(16, int(round(cfg.tile_size * scale_factor)))
                step_px = max(16, int(round(cfg.step_size * scale_factor)))
            else:
                read_size_px = int(cfg.tile_size)
                step_px = int(cfg.step_size)

            # Handle small images/biopsies gracefully when tile_size exceeds slide dimension
            w0, h0 = reader.dimensions
            read_size_px = min(read_size_px, min(w0, h0))
            step_px = min(step_px, read_size_px)

            cand_coords = extract_candidate_coords(reader, qc=qc, read_size_px=read_size_px, step_px=step_px)
            if not cand_coords:
                raise ValueError(f"Zero tissue candidate patches detected in slide '{slide_id}' ({slide_path})")

            cand_arr = np.asarray(cand_coords, dtype=np.int32)
            # Oversample candidates slightly before blur check, then apply exact 2D grid subsampling
            pre_limit = max(int(cfg.max_patches_per_slide) * 2, int(cfg.max_patches_per_slide))
            if len(cand_arr) > pre_limit:
                sel_idx = spatial_grid_subsample(cand_arr, pre_limit, seed=cfg.seed)
                cand_arr = cand_arr[sel_idx]

            # Choose best pyramid level matching physical read size -> model tile size
            ds_desired = max(1.0, float(read_size_px) / max(1.0, float(cfg.tile_size)))
            best_lvl = reader.get_best_level_for_downsample(ds_desired)
            lvl_ds = reader.level_downsamples[best_lvl]
            lvl_read_w = max(1, int(round(read_size_px / lvl_ds)))

            valid_imgs: List[Image.Image] = []
            valid_coords: List[Tuple[int, int]] = []
            for x0, y0 in cand_arr:
                patch_pil = reader.read_region((int(x0), int(y0)), best_lvl, (lvl_read_w, lvl_read_w))
                if patch_pil.size != (cfg.tile_size, cfg.tile_size):
                    patch_pil = patch_pil.resize((cfg.tile_size, cfg.tile_size), Image.Resampling.BILINEAR)
                patch_np = np.asarray(patch_pil, dtype=np.uint8)
                if is_patch_valid(patch_np, qc):
                    valid_imgs.append(patch_pil)
                    valid_coords.append((int(x0), int(y0)))

            # Guarantee min_patches == 1 small-biopsy fallback using sharpest candidate
            if not valid_imgs and int(qc.min_patches) <= 1:
                x0, y0 = cand_arr[0]
                patch_pil = reader.read_region((int(x0), int(y0)), best_lvl, (lvl_read_w, lvl_read_w))
                if patch_pil.size != (cfg.tile_size, cfg.tile_size):
                    patch_pil = patch_pil.resize((cfg.tile_size, cfg.tile_size), Image.Resampling.BILINEAR)
                valid_imgs = [patch_pil]
                valid_coords = [(int(x0), int(y0))]

            if len(valid_imgs) < int(qc.min_patches):
                raise ValueError(
                    f"Slide '{slide_id}' yielded {len(valid_imgs)} valid patches (< min_patches={qc.min_patches})"
                )

            coords_px = np.asarray(valid_coords, dtype=np.int32)
            if len(coords_px) > cfg.max_patches_per_slide:
                keep_idx = spatial_grid_subsample(coords_px, cfg.max_patches_per_slide, seed=cfg.seed)
                coords_px = coords_px[keep_idx]
                valid_imgs = [valid_imgs[int(i)] for i in keep_idx]

            if chosen_backbone.lower() == "synthetic":
                feats_np = _encode_synthetic_patches(valid_imgs)
                backbone_label = "synthetic"
            else:
                batches: List[np.ndarray] = []
                amp_on = cfg.use_amp and device.type == "cuda"
                bs = max(1, int(cfg.extract_batch_size))
                for start in range(0, len(valid_imgs), bs):
                    pix = extractor.preprocess_pil(valid_imgs[start : start + bs]).to(device)
                    with torch.no_grad():
                        if amp_on:
                            with torch.amp.autocast("cuda", dtype=torch.float16):
                                out_t = extractor(pix)
                        else:
                            out_t = extractor(pix)
                    batches.append(out_t.float().cpu().numpy().astype(np.float32, copy=False))
                feats_np = np.vstack(batches)
                backbone_label = str(extractor.model_id)

            coords_um = (coords_px.astype(np.float32) * float(mpp)).astype(np.float32)
            tile_um_eff = float(read_size_px) * float(mpp)

            h5_out = out_root / f"{slide_id}.h5"
            write_bag(
                h5_out,
                features=feats_np,
                coords_px=coords_px,
                coords_um=coords_um,
                slide_id=slide_id,
                backbone=backbone_label,
                mpp=mpp,
                tile_um=tile_um_eff,
                qc_preset=qc.preset,
                extra_attrs={"mpp_source": mpp_source, "backend": reader.backend},
            )
            slide_summaries.append(
                {
                    "slide_id": slide_id,
                    "n_patches": int(len(feats_np)),
                    "feature_dim": int(feats_np.shape[1]),
                    "mpp": float(mpp),
                    "mpp_source": mpp_source,
                    "tile_um": float(tile_um_eff),
                    "h5_path": str(h5_out),
                }
            )

    summary = {
        "backbone": chosen_backbone,
        "qc_preset": qc.preset,
        "n_slides": len(slide_summaries),
        "slides": slide_summaries,
    }
    (out_root / "extraction_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


# ---------------------------------------------------------------------------
# Subcommand 5: bag-stats (STRICTLY train-only patch-level mean/std)
# ---------------------------------------------------------------------------


def run_bag_stats(
    samplesheet_path: Union[str, Path],
    splits_dir: Union[str, Path],
    bags_dir: Union[str, Path],
    out_json: Union[str, Path],
) -> Dict[str, Any]:
    """
    Compute exact patch-level feature mean and std strictly across training-split bags.
    """
    df, _ = load_and_validate_samplesheet(samplesheet_path, verify_files=False)
    train_pids = set(json.loads((Path(splits_dir) / "train_patients.json").read_text(encoding="utf-8")))
    train_rows = df[df["patient_id"].isin(train_pids)].sort_values(["patient_id", "slide_id"])
    if train_rows.empty:
        raise ValueError("Zero training slides matched train_patients.json for bag-stats.")

    sum_x: Optional[np.ndarray] = None
    sum_x2: Optional[np.ndarray] = None
    n_patches = 0
    n_slides = 0

    for slide_id in train_rows["slide_id"].tolist():
        bag = read_bag(resolve_bag_path(bags_dir, str(slide_id)))
        feats = np.asarray(bag.features, dtype=np.float64)
        if sum_x is None:
            sum_x = feats.sum(axis=0, dtype=np.float64)
            sum_x2 = np.square(feats, dtype=np.float64).sum(axis=0, dtype=np.float64)
        else:
            sum_x += feats.sum(axis=0, dtype=np.float64)
            sum_x2 += np.square(feats, dtype=np.float64).sum(axis=0, dtype=np.float64)
        n_patches += int(feats.shape[0])
        n_slides += 1

    if sum_x is None or sum_x2 is None or n_patches == 0:
        raise ValueError("No training patches found across training bags.")

    mean_64 = sum_x / float(n_patches)
    var_64 = np.maximum(sum_x2 / float(n_patches) - mean_64 ** 2, 0.0)
    feat_mean = mean_64.astype(np.float32)
    feat_std = np.clip(np.sqrt(var_64), 1e-6, None).astype(np.float32)

    payload = {
        "computation_scope": "train_patches_only",
        "n_train_patients": int(train_rows["patient_id"].nunique()),
        "n_train_slides": int(n_slides),
        "n_train_patches": int(n_patches),
        "feature_dim": int(len(feat_mean)),
        "feat_mean": feat_mean.tolist(),
        "feat_std": feat_std.tolist(),
    }
    out_p = Path(out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


# ---------------------------------------------------------------------------
# Shared Cohort Loading for Training
# ---------------------------------------------------------------------------


def _load_prepared_expression(expr_dir: Union[str, Path]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    root = Path(expr_dir)
    expr_df = pd.read_csv(root / "expression_matrix.tsv", sep="\t", index_col=0)
    expr_df.index = expr_df.index.astype(str)
    expr_df.columns = [str(c) for c in expr_df.columns]
    meta_df = pd.read_csv(root / "gene_metadata.csv", dtype=str, keep_default_na=False)
    meta_df["gene_id"] = meta_df["gene_id"].astype(str)
    meta_df = meta_df.set_index("gene_id").reindex(expr_df.index)
    return expr_df, meta_df


def _build_split_records(
    splits_dir: Union[str, Path],
    bags_dir: Union[str, Path],
    expr_df: pd.DataFrame,
    prep_filter: Optional[str] = None,
) -> Dict[str, List[Dict[str, Any]]]:
    """Build per-patient multi-slide records for ``train``, ``val``, and ``test`` splits."""
    s_root = Path(splits_dir)
    expr_cols = set(expr_df.columns)
    records_by_split: Dict[str, List[Dict[str, Any]]] = {}

    for split_name in ("train", "val", "test"):
        csv_path = s_root / f"{split_name}_samples.csv"
        if not csv_path.is_file():
            raise FileNotFoundError(f"Split samples CSV not found: {csv_path}")
        sdf = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
        if prep_filter is not None and "specimen_prep" in sdf.columns:
            sdf = sdf[sdf["specimen_prep"].str.lower() == prep_filter.lower()].copy()

        recs: List[Dict[str, Any]] = []
        state_prio = {"primary_tumor": 0, "recurrent_tumor": 1, "metastatic": 2, "solid_tissue_normal": 3}
        for pid, grp in sdf.groupby("patient_id", sort=True):
            pid_str = str(pid)
            if pid_str not in expr_cols:
                continue
            grp_clean = grp
            if "tissue_state" in grp.columns:
                states = [str(s).strip().lower() for s in grp["tissue_state"].tolist() if str(s).strip()]
                if len(set(states)) > 1:
                    best_state = min(set(states), key=lambda st: (state_prio.get(st, 99), st))
                    logger.warning(
                        "Patient '%s' has multiple tissue_state values %s in split '%s'; "
                        "retaining '%s' slides only to prevent cross-state bag mixing.",
                        pid_str,
                        sorted(set(states)),
                        split_name,
                        best_state,
                    )
                    grp_clean = grp[grp["tissue_state"].astype(str).str.strip().str.lower() == best_state]
            grp_sorted = grp_clean.sort_values("slide_id")
            slide_ids = grp_sorted["slide_id"].astype(str).tolist()
            bag_paths = [str(resolve_bag_path(bags_dir, sid)) for sid in slide_ids]
            recs.append(
                {
                    "patient_id": pid_str,
                    "slide_ids": slide_ids,
                    "bag_paths": bag_paths,
                    "site_id": str(grp_sorted.iloc[0].get("site_id", "unknown")),
                    "tissue_type": str(grp_sorted.iloc[0].get("tissue_type", "unknown")),
                }
            )
        records_by_split[split_name] = recs
    return records_by_split


def _compute_weighted_mean_matrix(
    records: List[Dict[str, Any]],
    expr_df: pd.DataFrame,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute patch-count-weighted mean slide feature vectors and aligned expression targets."""
    x_rows, y_rows = [], []
    for rec in records:
        feat_sum: Optional[np.ndarray] = None
        total_patches = 0
        for bp in rec["bag_paths"]:
            bag = read_bag(bp)
            feats = np.asarray(bag.features, dtype=np.float64)
            feat_sum = feats.sum(axis=0) if feat_sum is None else feat_sum + feats.sum(axis=0)
            total_patches += int(feats.shape[0])
        if feat_sum is None or total_patches == 0:
            raise ValueError(f"Patient '{rec['patient_id']}' has zero patches.")
        x_rows.append((feat_sum / float(total_patches)).astype(np.float32))
        y_rows.append(expr_df[rec["patient_id"]].to_numpy(dtype=np.float32))
    return np.stack(x_rows, axis=0), np.stack(y_rows, axis=0)


def _detect_paired_preps(splits_dir: Union[str, Path]) -> List[str]:
    """Detect distinct ``specimen_prep`` values spanning train and test splits."""
    s_root = Path(splits_dir)
    tr = pd.read_csv(s_root / "train_samples.csv", dtype=str, keep_default_na=False)
    te = pd.read_csv(s_root / "test_samples.csv", dtype=str, keep_default_na=False)
    if "specimen_prep" not in tr.columns or "specimen_prep" not in te.columns:
        return []
    tr_preps = {p.lower() for p in tr["specimen_prep"].unique() if p and p.lower() != "other"}
    te_preps = {p.lower() for p in te["specimen_prep"].unique() if p and p.lower() != "other"}
    shared = sorted(tr_preps & te_preps)
    if len(shared) >= 2:
        return shared
    all_preps = sorted({p.lower() for p in tr["specimen_prep"].unique()} & {p.lower() for p in te["specimen_prep"].unique()})
    return all_preps if len(all_preps) >= 2 else []


def _save_model_predictions_npz(
    npz_path: Path,
    patients: Sequence[str],
    genes: Sequence[str],
    gene_names: Sequence[str],
    gene_types: Sequence[str],
    targets: np.ndarray,
    preds: np.ndarray,
) -> None:
    np.savez_compressed(
        npz_path,
        patients=np.asarray(patients),
        genes=np.asarray(genes),
        gene_names=np.asarray(gene_names),
        gene_types=np.asarray(gene_types),
        targets=np.asarray(targets, dtype=np.float32),
        preds=np.asarray(preds, dtype=np.float32),
    )


# ---------------------------------------------------------------------------
# Subcommand 6: train-linear
# ---------------------------------------------------------------------------


def _fit_and_eval_linear_cohort(
    records_by_split: Dict[str, List[Dict[str, Any]]],
    expr_df: pd.DataFrame,
    meta_df: pd.DataFrame,
    cfg: BenchmarkConfig,
    models_lib: Dict[str, Any],
) -> Tuple[Dict[str, Any], Dict[str, pd.DataFrame], Dict[str, np.ndarray], Dict[str, Any], np.ndarray, StandardScaler]:
    """Fit configured linear baselines on a split dictionary and evaluate on test."""
    LinearBaseline = models_lib["LinearBaseline"]
    MeanPredictor = models_lib["MeanPredictor"]

    tr_recs = records_by_split["train"]
    va_recs = records_by_split["val"]
    te_recs = records_by_split["test"]

    X_train, Y_train = _compute_weighted_mean_matrix(tr_recs, expr_df)
    X_val, Y_val = _compute_weighted_mean_matrix(va_recs, expr_df) if va_recs else (np.empty((0, X_train.shape[1])), np.empty((0, Y_train.shape[1])))
    X_test, Y_test = _compute_weighted_mean_matrix(te_recs, expr_df)

    genes = list(expr_df.index)
    gene_names = meta_df["gene_name"].fillna("").tolist()
    gene_types = meta_df["gene_type"].fillna("").tolist()

    fitted_models: Dict[str, Any] = {}
    eval_dfs: Dict[str, pd.DataFrame] = {}
    test_preds: Dict[str, np.ndarray] = {}
    summaries: Dict[str, Any] = {}

    for m_name in cfg.train.linear_models:
        if m_name == "ridge_cv_tuned":
            mdl = LinearBaseline(model_type="ridge_cv", alphas=np.logspace(-1, 5, 25), normalize_features=True)
            mdl.fit(X_train, Y_train)
        elif m_name == "ridge_regression":
            mdl = LinearBaseline(model_type="ridge", alpha=1.0, normalize_features=True)
            mdl.fit(X_train, Y_train)
        elif m_name == "ridge_strong_regression":
            mdl = LinearBaseline(model_type="ridge", alpha=10.0, normalize_features=True)
            mdl.fit(X_train, Y_train)
        elif m_name == "elastic_net_regression":
            mdl = LinearBaseline(model_type="elastic_net", alpha=0.1, l1_ratio=0.5, normalize_features=True)
            mdl.fit(X_train, Y_train)
        elif m_name == "elastic_net_tuned":
            mdl = LinearBaseline(model_type="elastic_net", max_iter=3000, normalize_features=True)
            grid = [{"alpha": a, "l1_ratio": l1} for a in (0.01, 0.05, 0.1, 0.2, 0.5) for l1 in (0.2, 0.5)]
            mdl.fit_with_validation(X_train, Y_train, X_val, Y_val, param_grid=grid)
        elif m_name == "random_forest":
            mdl = LinearBaseline(
                model_type="random_forest",
                n_estimators=100,
                random_state=cfg.seed,
                normalize_features=True,
            )
            mdl.fit(X_train, Y_train)
        elif m_name == "mean_predictor":
            mdl = MeanPredictor()
            mdl.fit(X_train, Y_train)
        else:
            raise ValueError(f"Unsupported linear baseline '{m_name}'")

        preds = np.asarray(mdl.predict(X_test), dtype=np.float32)
        df_eval = evaluate_predictions(preds, Y_test, genes, gene_names, gene_types)
        fitted_models[m_name] = mdl
        eval_dfs[m_name] = df_eval
        test_preds[m_name] = preds
        summaries[m_name] = summarize_eval_df(df_eval)

    scaler = StandardScaler().fit(X_train)
    return fitted_models, eval_dfs, test_preds, summaries, Y_test, scaler


def _predict_linear_cross_modality(
    source_model: Any,
    X_target_test: np.ndarray,
    target_train_scaler: StandardScaler,
    use_target_norm: bool,
) -> np.ndarray:
    if not getattr(source_model, "normalize_features", True) or not hasattr(source_model, "scaler"):
        return np.asarray(source_model.predict(X_target_test), dtype=np.float32)
    if not use_target_norm:
        return np.asarray(source_model.predict(X_target_test), dtype=np.float32)
    z_target = target_train_scaler.transform(X_target_test)
    x_equiv = z_target * source_model.scaler.scale_ + source_model.scaler.mean_
    return np.asarray(source_model.predict(x_equiv), dtype=np.float32)


def run_train_linear(
    splits_dir: Union[str, Path],
    expr_dir: Union[str, Path],
    bags_dir: Union[str, Path],
    bag_stats_path: Union[str, Path],
    config_path: Optional[Union[str, Path]],
    out_dir: Union[str, Path],
) -> Dict[str, Any]:
    """Train canonical linear baselines (and paired specimen_prep variants if applicable)."""
    cfg = load_benchmark_config(config_path)
    _set_seeds(cfg.train.seed)
    models_lib = _import_canonical_models()
    bag_stats = json.loads(Path(bag_stats_path).read_text(encoding="utf-8"))

    expr_df, meta_df = _load_prepared_expression(expr_dir)
    genes = list(expr_df.index)
    gene_names = meta_df["gene_name"].fillna("").tolist()
    gene_types = meta_df["gene_type"].fillna("").tolist()

    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    # Overall cohort linear baselines
    overall_recs = _build_split_records(splits_dir, bags_dir, expr_df)
    _, eval_dfs, test_preds, summaries, Y_test, _ = _fit_and_eval_linear_cohort(
        overall_recs, expr_df, meta_df, cfg, models_lib
    )
    te_patients = [r["patient_id"] for r in overall_recs["test"]]
    for m_name, df_eval in eval_dfs.items():
        df_eval.to_csv(out_root / f"{m_name}_gene_evaluations.csv", index=False)
        _save_model_predictions_npz(
            out_root / f"{m_name}_test_predictions.npz",
            te_patients,
            genes,
            gene_names,
            gene_types,
            Y_test,
            test_preds[m_name],
        )

    # Automatic paired specimen_prep handling for cross-modality & 50/50 ensemble audit
    preps = _detect_paired_preps(splits_dir)
    if len(preps) >= 2:
        prep_bundles: Dict[str, Dict[str, Any]] = {}
        for prep in preps:
            p_recs = _build_split_records(splits_dir, bags_dir, expr_df, prep_filter=prep)
            if len(p_recs["train"]) < 2 or len(p_recs["test"]) < 1:
                continue
            f_mdls, p_evals, p_preds, p_sums, p_y, p_scaler = _fit_and_eval_linear_cohort(
                p_recs, expr_df, meta_df, cfg, models_lib
            )
            X_p_test, _ = _compute_weighted_mean_matrix(p_recs["test"], expr_df)
            p_patients = [r["patient_id"] for r in p_recs["test"]]
            for m_name, df_e in p_evals.items():
                df_e.to_csv(out_root / f"{m_name}__{prep}_gene_evaluations.csv", index=False)
                _save_model_predictions_npz(
                    out_root / f"{m_name}__{prep}_test_predictions.npz",
                    p_patients,
                    genes,
                    gene_names,
                    gene_types,
                    p_y,
                    p_preds[m_name],
                )
            prep_bundles[prep] = {
                "models": f_mdls,
                "X_test": X_p_test,
                "Y_test": p_y,
                "patients": p_patients,
                "scaler": p_scaler,
                "summaries": p_sums,
            }

        # Cross-modality predictions (zeroshot & train-only target_norm)
        avail_preps = sorted(prep_bundles)
        for src_prep in avail_preps:
            for tgt_prep in avail_preps:
                if src_prep == tgt_prep:
                    continue
                src_b = prep_bundles[src_prep]
                tgt_b = prep_bundles[tgt_prep]
                for m_name, mdl in src_b["models"].items():
                    if m_name == "mean_predictor":
                        continue
                    for regime, use_tnorm in (("zeroshot", False), ("target_norm", True)):
                        preds_cm = _predict_linear_cross_modality(
                            mdl, tgt_b["X_test"], tgt_b["scaler"], use_target_norm=use_tnorm
                        )
                        _save_model_predictions_npz(
                            out_root / f"{m_name}__{src_prep}_to_{tgt_prep}__{regime}_test_predictions.npz",
                            tgt_b["patients"],
                            genes,
                            gene_names,
                            gene_types,
                            tgt_b["Y_test"],
                            preds_cm,
                        )

    out_summary = {
        "feature_dim": int(bag_stats["feature_dim"]),
        "n_genes": int(len(genes)),
        "linear_baselines": summaries,
    }
    (out_root / "linear_baselines_results.json").write_text(
        json.dumps(out_summary, indent=2) + "\n", encoding="utf-8"
    )
    return out_summary


# ---------------------------------------------------------------------------
# Subcommand 7: train-deep
# ---------------------------------------------------------------------------


class _BagDataset(Dataset):
    """Multi-slide patient bag dataset loading canonical ``coords_um / tile_um`` + ``slide_ids``."""

    def __init__(
        self,
        records: List[Dict[str, Any]],
        expr_df: pd.DataFrame,
        max_patches: int,
        feat_mean: np.ndarray,
        feat_std: np.ndarray,
        is_train: bool = False,
        seed: int = 42,
    ):
        self.records = records
        self.expr_df = expr_df
        self.max_patches = int(max_patches)
        self.feat_mean = feat_mean.astype(np.float32)
        self.feat_std = np.clip(feat_std.astype(np.float32), 1e-6, None)
        self.is_train = bool(is_train)
        self.rng = np.random.default_rng(seed)
        self._cache: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, str]] = []
        for rec in records:
            self._cache.append(self._load_record(rec))

    def _load_record(self, rec: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, str]:
        all_feats, all_coords, all_sids = [], [], []
        for sid_idx, bp in enumerate(rec["bag_paths"]):
            bag: BagData = read_bag(bp)
            scaled_coords = (bag.coords_um / max(float(bag.tile_um), 1e-6)).astype(np.float32)
            all_feats.append(bag.features.astype(np.float32, copy=False))
            all_coords.append(scaled_coords)
            all_sids.append(np.full(bag.n_patches, sid_idx, dtype=np.int64))
        feats = np.concatenate(all_feats, axis=0)
        coords = np.concatenate(all_coords, axis=0)
        sids = np.concatenate(all_sids, axis=0)
        expr_np = self.expr_df[rec["patient_id"]].to_numpy(dtype=np.float32)
        return feats, coords, sids, expr_np, rec["patient_id"]

    def __len__(self) -> int:
        return len(self._cache)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, str, torch.Tensor, torch.Tensor]:
        feats, coords, sids, expr_np, pid = self._cache[idx]
        n = len(feats)
        if n > self.max_patches:
            if self.is_train:
                pick = np.sort(self.rng.choice(n, size=self.max_patches, replace=False))
            else:
                pick = np.linspace(0, n - 1, self.max_patches, dtype=int)
            feats, coords, sids = feats[pick], coords[pick], sids[pick]

        feats_norm = (feats - self.feat_mean) / self.feat_std
        return (
            torch.from_numpy(np.ascontiguousarray(feats_norm, dtype=np.float32)),
            torch.from_numpy(np.ascontiguousarray(expr_np, dtype=np.float32)),
            pid,
            torch.from_numpy(np.ascontiguousarray(coords, dtype=np.float32)),
            torch.from_numpy(np.ascontiguousarray(sids, dtype=np.int64)),
        )


def _collate_bags(batch):
    return (
        [item[0] for item in batch],
        torch.stack([item[1] for item in batch]),
        [item[2] for item in batch],
        [item[3] for item in batch],
        [item[4] for item in batch],
    )


def _instantiate_deep_model(
    model_name: str,
    feature_dim: int,
    n_genes: int,
    models_lib: Dict[str, Any],
) -> Tuple[nn.Module, Dict[str, Any]]:
    if model_name == "gated_attention_mil":
        kw = {"input_dim": feature_dim, "hidden_dim": min(512, max(64, feature_dim)), "output_dim": n_genes, "dropout": 0.25}
        return models_lib["MILRegressor"](**kw), {"class": "MILRegressor", "kwargs": kw}
    if model_name == "foundation_lora_adapter":
        kw = {"foundation_dim": feature_dim, "n_genes": n_genes, "adapter_rank": min(32, max(8, feature_dim // 4)), "dropout": 0.15}
        return models_lib["FoundationModelAdapter"](**kw), {"class": "FoundationModelAdapter", "kwargs": kw}
    if model_name == "patch_gcn_network":
        PatchGCN = models_lib["PatchGCNRegressor"]
        kw: Dict[str, Any] = {
            "input_dim": feature_dim,
            "hidden_dim": min(256, max(64, feature_dim)),
            "n_genes": n_genes,
            "n_layers": 3,
            "k_neighbors": 8,
            "dropout": 0.2,
        }
        # Pre-scaled coords_um / tile_um -> coord_scale=1.0 once gf-core-fixes lands
        if "coord_scale" in inspect.signature(PatchGCN.__init__).parameters:
            kw["coord_scale"] = 1.0
        return PatchGCN(**kw), {"class": "PatchGCNRegressor", "kwargs": kw}
    if model_name == "edge_aware_transformer":
        kw = {"input_dim": feature_dim, "d_model": 128 if feature_dim <= 128 else 256, "n_heads": 8, "n_layers": 3, "n_genes": n_genes, "dropout": 0.15}
        return models_lib["EdgeAwareSpatialTransformer"](**kw), {"class": "EdgeAwareSpatialTransformer", "kwargs": kw}
    if model_name == "m2ost_transformer":
        kw = {"input_dim": feature_dim, "d_model": 128 if feature_dim <= 128 else 256, "n_heads": 8, "n_layers": 3, "n_genes": n_genes, "dropout": 0.15}
        return models_lib["M2OSTRegressor"](**kw), {"class": "M2OSTRegressor", "kwargs": kw}
    if model_name == "cross_modal_transformer":
        kw = {"image_dim": feature_dim, "genomic_dim": n_genes, "d_model": 128 if feature_dim <= 128 else 256, "n_heads": 8, "n_layers": 3, "dropout": 0.15}
        return models_lib["CrossModalTransformer"](**kw), {"class": "CrossModalTransformer", "kwargs": kw}
    raise ValueError(f"Unknown deep model '{model_name}'; expected one of {DEEP_MODEL_NAMES}")


def _init_output_bias(model: nn.Module, y_mean: np.ndarray, models_lib: Dict[str, Any]) -> None:
    bias_t = torch.tensor(y_mean, dtype=torch.float32)
    with torch.no_grad():
        if isinstance(model, models_lib["FoundationModelAdapter"]):
            model.residual_proj.bias.copy_(bias_t)
            model.gene_head[-1].bias.zero_()
        elif isinstance(model, models_lib["MILRegressor"]):
            model.residual_proj.bias.copy_(bias_t)
            model.regressor[-1].bias.zero_()
        elif isinstance(model, models_lib["CrossModalTransformer"]):
            model.residual_proj.bias.copy_(bias_t)
            model.output_projection.bias.zero_()
        elif isinstance(model, models_lib["M2OSTRegressor"]):
            model.residual_proj.bias.copy_(bias_t)
            model.gene_decoder[-1].bias.zero_()
        elif isinstance(model, models_lib["EdgeAwareSpatialTransformer"]):
            model.head[-1].bias.copy_(bias_t)
        elif isinstance(model, models_lib["PatchGCNRegressor"]):
            model.gene_head[-1].bias.copy_(bias_t)


def _forward_deep(
    model: nn.Module,
    feats_list: List[torch.Tensor],
    coords_list: List[torch.Tensor],
    slide_ids_list: List[torch.Tensor],
    device: torch.device,
    models_lib: Dict[str, Any],
) -> torch.Tensor:
    spatial_cls = (models_lib["PatchGCNRegressor"], models_lib["EdgeAwareSpatialTransformer"])
    if isinstance(model, spatial_cls):
        preds = []
        for f, c, s in zip(feats_list, coords_list, slide_ids_list):
            out = model(f.to(device), coords=c.to(device), slide_ids=s.to(device))
            preds.append(out[0] if isinstance(out, tuple) else out)
        return torch.cat(preds, dim=0)
    gpu_feats = [f.to(device) for f in feats_list]
    out = model(gpu_feats)
    return out[0] if isinstance(out, tuple) else out


def _predict_deep_loader(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    models_lib: Dict[str, Any],
) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    preds_all, targets_all = [], []
    with torch.no_grad():
        for feats_list, targets, _, coords_list, sids_list in loader:
            p = _forward_deep(model, feats_list, coords_list, sids_list, device, models_lib)
            preds_all.append(p.cpu().numpy())
            targets_all.append(targets.numpy())
    return np.vstack(preds_all), np.vstack(targets_all)


def _compute_split_bag_stats(records: List[Dict[str, Any]]) -> Tuple[np.ndarray, np.ndarray]:
    sum_x: Optional[np.ndarray] = None
    sum_x2: Optional[np.ndarray] = None
    n_p = 0
    for rec in records:
        for bp in rec["bag_paths"]:
            feats = np.asarray(read_bag(bp).features, dtype=np.float64)
            sum_x = feats.sum(axis=0) if sum_x is None else sum_x + feats.sum(axis=0)
            sum_x2 = np.square(feats).sum(axis=0) if sum_x2 is None else sum_x2 + np.square(feats).sum(axis=0)
            n_p += int(feats.shape[0])
    mean_64 = sum_x / float(max(1, n_p))
    var_64 = np.maximum(sum_x2 / float(max(1, n_p)) - mean_64 ** 2, 0.0)
    return mean_64.astype(np.float32), np.clip(np.sqrt(var_64), 1e-6, None).astype(np.float32)


def _train_single_deep_cohort(
    model_name: str,
    records_by_split: Dict[str, List[Dict[str, Any]]],
    expr_df: pd.DataFrame,
    feat_mean: np.ndarray,
    feat_std: np.ndarray,
    cfg: BenchmarkConfig,
    device: torch.device,
    models_lib: Dict[str, Any],
) -> Tuple[nn.Module, Dict[str, Any], np.ndarray, np.ndarray, Dict[str, Any]]:
    tr_recs = records_by_split["train"]
    va_recs = records_by_split["val"] if records_by_split["val"] else tr_recs
    te_recs = records_by_split["test"]

    y_train_mat = np.stack([expr_df[r["patient_id"]].to_numpy(dtype=np.float32) for r in tr_recs], axis=0)
    y_train_mean = y_train_mat.mean(axis=0)
    feature_dim = int(len(feat_mean))
    n_genes = int(expr_df.shape[0])

    tr_ds = _BagDataset(tr_recs, expr_df, cfg.train.max_patches, feat_mean, feat_std, is_train=True, seed=cfg.train.seed)
    va_ds = _BagDataset(va_recs, expr_df, cfg.train.max_patches, feat_mean, feat_std, is_train=False, seed=cfg.train.seed)
    te_ds = _BagDataset(te_recs, expr_df, cfg.train.max_patches, feat_mean, feat_std, is_train=False, seed=cfg.train.seed)

    bs = max(1, min(int(cfg.train.batch_size), len(tr_ds)))
    drop_last = len(tr_ds) > bs and (len(tr_ds) % bs == 1)
    tr_loader = DataLoader(tr_ds, batch_size=bs, shuffle=True, drop_last=drop_last, collate_fn=_collate_bags)
    va_loader = DataLoader(va_ds, batch_size=max(1, len(va_ds)), shuffle=False, collate_fn=_collate_bags)
    te_loader = DataLoader(te_ds, batch_size=max(1, len(te_ds)), shuffle=False, collate_fn=_collate_bags)

    _set_seeds(cfg.train.seed)
    model, model_cfg = _instantiate_deep_model(model_name, feature_dim, n_genes, models_lib)
    _init_output_bias(model, y_train_mean, models_lib)
    model = model.to(device)

    criterion = models_lib["HybridMSEPearsonLoss"](
        lambda_mse=cfg.train.lambda_mse, lambda_corr=cfg.train.lambda_corr
    )
    optimizer = optim.AdamW(model.parameters(), lr=cfg.train.lr, weight_decay=cfg.train.weight_decay)
    epochs = max(1, int(cfg.train.epochs))
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(epochs, int(cfg.train.cosine_t_max)), eta_min=1e-6
    )

    best_val_r = -float("inf")
    best_epoch = 0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    no_improve = 0
    patience = int(cfg.train.patience)

    for epoch in range(1, epochs + 1):
        model.train()
        for feats_list, targets, _, coords_list, sids_list in tr_loader:
            optimizer.zero_grad()
            preds = _forward_deep(model, feats_list, coords_list, sids_list, device, models_lib)
            loss = criterion(preds, targets.to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
        scheduler.step()

        val_preds, val_targets = _predict_deep_loader(model, va_loader, device, models_lib)
        val_r = _fast_median_pearson(val_preds, val_targets)
        if val_r > best_val_r:
            best_val_r = val_r
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
        if patience > 0 and no_improve >= patience:
            break

    model.load_state_dict(best_state)
    preds_test, targets_test = _predict_deep_loader(model, te_loader, device, models_lib)
    meta = {
        "best_val_median_r": float(best_val_r),
        "best_epoch": int(best_epoch),
        "epochs_configured": epochs,
    }
    return model, model_cfg, preds_test, targets_test, meta


def run_train_deep(
    model_name: str,
    splits_dir: Union[str, Path],
    expr_dir: Union[str, Path],
    bags_dir: Union[str, Path],
    bag_stats_path: Union[str, Path],
    config_path: Optional[Union[str, Path]],
    out_dir: Union[str, Path],
) -> Dict[str, Any]:
    """Train a single canonical deep MIL/Spatial/Transformer model and save checkpoint + predictions."""
    cfg = load_benchmark_config(config_path)
    models_lib = _import_canonical_models()
    device = _resolve_device(cfg.train.device)
    bag_stats = json.loads(Path(bag_stats_path).read_text(encoding="utf-8"))
    feat_mean = np.asarray(bag_stats["feat_mean"], dtype=np.float32)
    feat_std = np.asarray(bag_stats["feat_std"], dtype=np.float32)

    expr_df, meta_df = _load_prepared_expression(expr_dir)
    genes = list(expr_df.index)
    gene_names = meta_df["gene_name"].fillna("").tolist()
    gene_types = meta_df["gene_type"].fillna("").tolist()

    out_root = Path(out_dir)
    ckpt_dir = out_root / "checkpoints"
    out_root.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    overall_recs = _build_split_records(splits_dir, bags_dir, expr_df)
    trained_model, model_cfg, preds_test, targets_test, train_meta = _train_single_deep_cohort(
        model_name, overall_recs, expr_df, feat_mean, feat_std, cfg, device, models_lib
    )

    df_eval = evaluate_predictions(preds_test, targets_test, genes, gene_names, gene_types)
    df_eval.to_csv(out_root / f"{model_name}_gene_evaluations.csv", index=False)

    te_patients = [r["patient_id"] for r in overall_recs["test"]]
    _save_model_predictions_npz(
        out_root / f"{model_name}_test_predictions.npz",
        te_patients,
        genes,
        gene_names,
        gene_types,
        targets_test,
        preds_test,
    )

    cpu_state = {k: v.detach().cpu().clone() for k, v in trained_model.state_dict().items()}
    torch.save(
        {
            "model_state_dict": cpu_state,
            "feat_mean": torch.from_numpy(feat_mean),
            "feat_std": torch.from_numpy(feat_std),
            "target_genes": genes,
            "gene_names": gene_names,
            "gene_types": gene_types,
            "model_config": model_cfg,
            **train_meta,
        },
        ckpt_dir / f"{model_name}.pt",
    )

    # Automatic paired specimen_prep training + cross-modality inference
    preps = _detect_paired_preps(splits_dir)
    if len(preps) >= 2:
        prep_models: Dict[str, Dict[str, Any]] = {}
        for prep in preps:
            p_recs = _build_split_records(splits_dir, bags_dir, expr_df, prep_filter=prep)
            if len(p_recs["train"]) < 2 or len(p_recs["test"]) < 1:
                continue
            p_mean, p_std = _compute_split_bag_stats(p_recs["train"])
            p_mdl, _, p_preds, p_targets, _ = _train_single_deep_cohort(
                model_name, p_recs, expr_df, p_mean, p_std, cfg, device, models_lib
            )
            p_patients = [r["patient_id"] for r in p_recs["test"]]
            df_pe = evaluate_predictions(p_preds, p_targets, genes, gene_names, gene_types)
            df_pe.to_csv(out_root / f"{model_name}__{prep}_gene_evaluations.csv", index=False)
            _save_model_predictions_npz(
                out_root / f"{model_name}__{prep}_test_predictions.npz",
                p_patients,
                genes,
                gene_names,
                gene_types,
                p_targets,
                p_preds,
            )
            prep_models[prep] = {
                "model": p_mdl,
                "records": p_recs,
                "patients": p_patients,
                "train_mean": p_mean,
                "train_std": p_std,
            }

        avail_preps = sorted(prep_models)
        for src_prep in avail_preps:
            for tgt_prep in avail_preps:
                if src_prep == tgt_prep:
                    continue
                src_b = prep_models[src_prep]
                tgt_b = prep_models[tgt_prep]
                for regime, norm_mean, norm_std in (
                    ("zeroshot", src_b["train_mean"], src_b["train_std"]),
                    ("target_norm", tgt_b["train_mean"], tgt_b["train_std"]),
                ):
                    cm_ds = _BagDataset(
                        tgt_b["records"]["test"],
                        expr_df,
                        cfg.train.max_patches,
                        norm_mean,
                        norm_std,
                        is_train=False,
                        seed=cfg.train.seed,
                    )
                    cm_loader = DataLoader(cm_ds, batch_size=max(1, len(cm_ds)), shuffle=False, collate_fn=_collate_bags)
                    cm_preds, cm_targets = _predict_deep_loader(src_b["model"], cm_loader, device, models_lib)
                    _save_model_predictions_npz(
                        out_root / f"{model_name}__{src_prep}_to_{tgt_prep}__{regime}_test_predictions.npz",
                        tgt_b["patients"],
                        genes,
                        gene_names,
                        gene_types,
                        cm_targets,
                        cm_preds,
                    )

    summary = {**summarize_eval_df(df_eval), **train_meta, "model": model_name}
    (out_root / f"{model_name}_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary


# ---------------------------------------------------------------------------
# Subcommand 8: audit
# ---------------------------------------------------------------------------


def _load_npz_preds(path: Path) -> Dict[str, Any]:
    with np.load(path, allow_pickle=False) as d:
        return {
            "patients": [str(p) for p in d["patients"].tolist()],
            "genes": [str(g) for g in d["genes"].tolist()],
            "gene_names": [str(g) for g in d["gene_names"].tolist()],
            "gene_types": [str(g) for g in d["gene_types"].tolist()],
            "targets": np.asarray(d["targets"], dtype=np.float64),
            "preds": np.asarray(d["preds"], dtype=np.float64),
        }


def run_audit(
    splits_dir: Union[str, Path],
    expr_dir: Union[str, Path],
    preds_dir: Union[str, Path],
    samplesheet_path: Union[str, Path],
    out_dir: Union[str, Path],
) -> Dict[str, Any]:
    """
    Run paired Wilcoxon comparisons across models, site-level audits, and automatic
    cross-modality (zeroshot vs target_norm) + 50/50 ensemble audits when patients have >1 prep.
    """
    df_sheet, sheet_report = load_and_validate_samplesheet(samplesheet_path, verify_files=False)
    _load_prepared_expression(expr_dir)
    p_root = Path(preds_dir)
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    # Discover main model evaluations (excluding `__` modality-specific files)
    eval_dfs: Dict[str, pd.DataFrame] = {}
    pred_bundles: Dict[str, Dict[str, Any]] = {}
    for csv_p in sorted(p_root.glob("*_gene_evaluations.csv")):
        m_name = csv_p.name[: -len("_gene_evaluations.csv")]
        if "__" in m_name:
            continue
        eval_dfs[m_name] = pd.read_csv(csv_p)
        npz_p = p_root / f"{m_name}_test_predictions.npz"
        if npz_p.is_file():
            pred_bundles[m_name] = _load_npz_preds(npz_p)

    if not eval_dfs:
        raise FileNotFoundError(f"No *_gene_evaluations.csv found in {p_root}")

    model_summaries = {m: summarize_eval_df(df) for m, df in eval_dfs.items()}

    # Paired Wilcoxon tests vs strongest linear baseline
    linear_cands = [m for m in ("ridge_cv_tuned", "elastic_net_regression", "ridge_regression") if m in eval_dfs]
    ref_baseline = linear_cands[0] if linear_cands else next(iter(eval_dfs))
    wilcoxon_rows: List[Dict[str, Any]] = []
    paired_vs_baseline: Dict[str, Dict[str, Any]] = {}
    for m_name, df_e in eval_dfs.items():
        if m_name in {ref_baseline, "mean_predictor"}:
            continue
        res = _safe_wilcoxon(df_e["pearson_r"].to_numpy(), eval_dfs[ref_baseline]["pearson_r"].to_numpy())
        paired_vs_baseline[m_name] = res
        wilcoxon_rows.append({"comparison": f"{m_name}_vs_{ref_baseline}", **res})

    # Site-level test audit (opaque site_id from samplesheet)
    test_samples = pd.read_csv(Path(splits_dir) / "test_samples.csv", dtype=str, keep_default_na=False)
    pt_to_site = dict(zip(test_samples["patient_id"], test_samples["site_id"]))
    site_audit: Dict[str, Any] = {}
    best_model = max(
        [m for m in eval_dfs if m != "mean_predictor"] or list(eval_dfs),
        key=lambda m: model_summaries[m]["median_pearson_r"],
    )
    if best_model in pred_bundles:
        pb = pred_bundles[best_model]
        site_indices: Dict[str, List[int]] = {}
        for idx, pid in enumerate(pb["patients"]):
            site_indices.setdefault(pt_to_site.get(pid, "unknown"), []).append(idx)
        for site, idxs in sorted(site_indices.items()):
            entry: Dict[str, Any] = {"n_test_patients": len(idxs)}
            if len(idxs) >= 3:
                entry["best_model_median_pearson_r"] = _fast_median_pearson(
                    pb["preds"][idxs], pb["targets"][idxs]
                )
            site_audit[site] = entry

    # Cross-modality & 50/50 ensemble audit when >1 specimen_prep exists
    cross_modality_audit: Dict[str, Any] = {}
    ensemble_audit: Dict[str, Any] = {}
    prep_npzs = sorted(p_root.glob("*__*__*_test_predictions.npz"))
    per_prep_npzs = [p for p in sorted(p_root.glob("*__*_test_predictions.npz")) if "__to_" not in p.name]

    if sheet_report.has_paired_specimen_prep or per_prep_npzs:
        # Group per-prep bundles: model -> prep -> bundle
        by_model_prep: Dict[str, Dict[str, Dict[str, Any]]] = {}
        for p in per_prep_npzs:
            stem = p.name[: -len("_test_predictions.npz")]
            parts = stem.split("__")
            if len(parts) != 2:
                continue
            m_name, prep = parts
            by_model_prep.setdefault(m_name, {})[prep] = _load_npz_preds(p)

        # Cross-modality transfer
        for p in prep_npzs:
            stem = p.name[: -len("_test_predictions.npz")]
            parts = stem.split("__")
            if len(parts) != 3 or "_to_" not in parts[1]:
                continue
            m_name, pair_tag, regime = parts
            src_prep, tgt_prep = pair_tag.split("_to_", 1)
            cm_b = _load_npz_preds(p)
            df_cm = evaluate_predictions(
                cm_b["preds"], cm_b["targets"], cm_b["genes"], cm_b["gene_names"], cm_b["gene_types"]
            )
            entry = summarize_eval_df(df_cm)
            if m_name in by_model_prep and tgt_prep in by_model_prep[m_name]:
                tgt_b = by_model_prep[m_name][tgt_prep]
                df_tgt = evaluate_predictions(
                    tgt_b["preds"], tgt_b["targets"], tgt_b["genes"], tgt_b["gene_names"], tgt_b["gene_types"]
                )
                w_res = _safe_wilcoxon(df_cm["pearson_r"].to_numpy(), df_tgt["pearson_r"].to_numpy())
                entry["vs_target_in_domain_wilcoxon"] = w_res
                wilcoxon_rows.append({"comparison": f"{m_name}_{pair_tag}_{regime}_vs_{tgt_prep}", **w_res})
            cross_modality_audit.setdefault(pair_tag, {}).setdefault(regime, {})[m_name] = entry

        # 50/50 ensemble across aligned paired test patients
        for m_name, preps_map in sorted(by_model_prep.items()):
            if m_name == "mean_predictor" or len(preps_map) < 2:
                continue
            prep_keys = sorted(preps_map.keys())
            pa, pb = prep_keys[0], prep_keys[1]
            ba, bb = preps_map[pa], preps_map[pb]
            shared_pts = [pt for pt in ba["patients"] if pt in set(bb["patients"])]
            if not shared_pts:
                continue
            idx_a = [ba["patients"].index(pt) for pt in shared_pts]
            idx_b = [bb["patients"].index(pt) for pt in shared_pts]
            preds_ens = 0.5 * (ba["preds"][idx_a] + bb["preds"][idx_b])
            targets_ens = ba["targets"][idx_a]

            df_a = evaluate_predictions(ba["preds"][idx_a], targets_ens, ba["genes"], ba["gene_names"], ba["gene_types"])
            df_b = evaluate_predictions(bb["preds"][idx_b], targets_ens, bb["genes"], bb["gene_names"], bb["gene_types"])
            df_ens = evaluate_predictions(preds_ens, targets_ens, ba["genes"], ba["gene_names"], ba["gene_types"])

            ens_sum = summarize_eval_df(df_ens)
            w_a = _safe_wilcoxon(df_ens["pearson_r"].to_numpy(), df_a["pearson_r"].to_numpy())
            w_b = _safe_wilcoxon(df_ens["pearson_r"].to_numpy(), df_b["pearson_r"].to_numpy())
            w_ab = _safe_wilcoxon(df_a["pearson_r"].to_numpy(), df_b["pearson_r"].to_numpy())
            ens_sum[f"vs_{pa}_wilcoxon"] = w_a
            ens_sum[f"vs_{pb}_wilcoxon"] = w_b
            ens_sum[f"{pa}_vs_{pb}_wilcoxon"] = w_ab
            ensemble_audit[m_name] = ens_sum
            wilcoxon_rows.append({"comparison": f"{m_name}_ensemble50_vs_{pa}", **w_a})
            wilcoxon_rows.append({"comparison": f"{m_name}_ensemble50_vs_{pb}", **w_b})

    wilcoxon_cols = [
        "comparison", "n_genes", "median_a", "median_b",
        "median_diff", "mean_diff", "pct_a_gt_b", "wilcoxon_stat", "p_value",
    ]
    pd.DataFrame(wilcoxon_rows, columns=wilcoxon_cols).to_csv(
        out_root / "paired_wilcoxon_tests.csv", index=False
    )

    audit_summary = {
        "n_models": len(model_summaries),
        "best_model": best_model,
        "reference_baseline": ref_baseline,
        "has_paired_specimen_prep": bool(sheet_report.has_paired_specimen_prep),
        "specimen_preps": sheet_report.specimen_preps,
        "model_summaries": model_summaries,
        "paired_vs_baseline_wilcoxon": paired_vs_baseline,
        "site_audit": site_audit,
        "cross_modality_audit": cross_modality_audit,
        "ensemble_50_50_audit": ensemble_audit,
    }
    (out_root / "audit_summary.json").write_text(json.dumps(audit_summary, indent=2) + "\n", encoding="utf-8")
    return audit_summary


# ---------------------------------------------------------------------------
# Subcommand 9: biology
# ---------------------------------------------------------------------------


def _resolve_gene_indices(
    queries: Sequence[str],
    gene_ids: Sequence[str],
    gene_names: Sequence[str],
) -> List[int]:
    lookup: Dict[str, int] = {}
    for idx, (gid, gname) in enumerate(zip(gene_ids, gene_names)):
        lookup.setdefault(str(gname).strip().upper(), idx)
        lookup.setdefault(strip_ensembl_version(str(gid)).upper(), idx)
        lookup.setdefault(str(gid).strip().upper(), idx)
    resolved: List[int] = []
    seen: set[int] = set()
    for q in queries:
        key = strip_ensembl_version(str(q).strip()).upper()
        pos = lookup.get(key)
        if pos is None:
            pos = lookup.get(str(q).strip().upper())
        if pos is not None and pos not in seen:
            resolved.append(pos)
            seen.add(pos)
    return resolved


def _composite_signature_stats(
    targets: np.ndarray,
    preds: np.ndarray,
    indices: Sequence[int],
) -> Dict[str, float]:
    """Compute patient-level z-scored composite signature correlation (one-sided greater)."""
    if not indices or targets.shape[0] < 3:
        return {
            "composite_pearson_r": 0.0,
            "composite_p_value": 1.0,
            "composite_spearman_rho": 0.0,
            "composite_spearman_p": 1.0,
        }

    def _zscore_cols(mat: np.ndarray) -> np.ndarray:
        sub = mat[:, indices].astype(np.float64)
        mean = np.nanmean(sub, axis=0, keepdims=True)
        std = np.nanstd(sub, axis=0, keepdims=True)
        safe_std = np.where(std > 1e-8, std, 1.0)
        z = (sub - mean) / safe_std
        z[:, std.ravel() <= 1e-8] = 0.0
        return z

    z_t = np.nanmean(_zscore_cols(targets), axis=1)
    z_p = np.nanmean(_zscore_cols(preds), axis=1)
    comp_r, comp_p = _one_sided_pearsonr(z_p, z_t)
    comp_rho, comp_sp = _one_sided_spearmanr(z_p, z_t)
    return {
        "composite_pearson_r": comp_r,
        "composite_p_value": comp_p,
        "composite_spearman_rho": comp_rho,
        "composite_spearman_p": comp_sp,
    }


def run_biology(
    expr_dir: Union[str, Path],
    preds_dir: Union[str, Path],
    config_path: Optional[Union[str, Path]],
    out_dir: Union[str, Path],
) -> Dict[str, Any]:
    """
    Validate Pan-Cancer 6-domain biological composites with BH-FDR ``composite_q_value``,
    organ modules, and curated Hallmark pathway enrichment.
    """
    cfg = load_benchmark_config(config_path)
    _, meta_df = _load_prepared_expression(expr_dir)
    p_root = Path(preds_dir)
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    eval_dfs: Dict[str, pd.DataFrame] = {}
    for csv_p in sorted(p_root.glob("*_gene_evaluations.csv")):
        m_name = csv_p.name[: -len("_gene_evaluations.csv")]
        if "__" in m_name:
            continue
        eval_dfs[m_name] = pd.read_csv(csv_p)

    if not eval_dfs:
        raise FileNotFoundError(f"No *_gene_evaluations.csv found in {p_root}")

    non_mean = [m for m in eval_dfs if m != "mean_predictor"]
    best_model = max(
        non_mean or list(eval_dfs),
        key=lambda m: float(eval_dfs[m]["pearson_r"].median()),
    )
    df_best = eval_dfs[best_model]
    npz_path = p_root / f"{best_model}_test_predictions.npz"
    if not npz_path.is_file():
        raise FileNotFoundError(f"Missing prediction NPZ for best model '{best_model}': {npz_path}")
    pred_bundle = _load_npz_preds(npz_path)

    gene_ids = df_best["gene"].astype(str).tolist()
    gene_names = df_best["gene_name"].astype(str).tolist()
    all_r = df_best["pearson_r"].to_numpy(dtype=np.float64)

    # 6 Pan-Cancer Core Biological Domains
    domain_results: Dict[str, Dict[str, Any]] = {}
    domain_keys: List[str] = []
    domain_comp_pvals: List[float] = []
    domain_rows: List[Dict[str, Any]] = []

    for dom_key, dom_spec in cfg.panels.core_domains.items():
        idxs = _resolve_gene_indices(dom_spec.get("genes") or [], gene_ids, gene_names)
        comp = _composite_signature_stats(pred_bundle["targets"], pred_bundle["preds"], idxs)
        bg_idxs = [i for i in range(len(df_best)) if i not in set(idxs)]
        if idxs and bg_idxs:
            _, enrich_p = stats.mannwhitneyu(all_r[idxs], all_r[bg_idxs], alternative="greater")
            enrich_p_val = float(enrich_p) if np.isfinite(enrich_p) else 1.0
        else:
            enrich_p_val = 1.0

        med_r = float(np.median(all_r[idxs])) if idxs else 0.0
        n_fdr = int((df_best.iloc[idxs]["spearman_q"] < 0.05).sum()) if idxs else 0
        rec = {
            "domain_key": dom_key,
            "domain_id": str(dom_spec.get("domain_id", dom_key)),
            "name": str(dom_spec.get("name", dom_key)),
            "n_genes_present": len(idxs),
            "genes_present": [gene_names[i] for i in idxs],
            "median_pearson_r": med_r,
            "n_significant_fdr": n_fdr,
            "enrichment_p_value": enrich_p_val,
            **comp,
        }
        domain_results[dom_key] = rec
        domain_keys.append(dom_key)
        domain_comp_pvals.append(float(comp["composite_p_value"]))

    q_vals = compute_bh_q_values(np.asarray(domain_comp_pvals, dtype=np.float64))
    for dom_key, q_val in zip(domain_keys, q_vals):
        domain_results[dom_key]["composite_q_value"] = float(q_val)
        domain_results[dom_key]["composite_significant_fdr"] = bool(
            q_val < 0.05 and domain_results[dom_key]["composite_pearson_r"] > 0
        )
        domain_rows.append(
            {
                **{k: v for k, v in domain_results[dom_key].items() if k != "genes_present"},
                "genes_present": ", ".join(domain_results[dom_key]["genes_present"]),
            }
        )

    pd.DataFrame(domain_rows).to_csv(out_root / "domain_evaluations.csv", index=False)

    # Hallmark pathway Mann-Whitney enrichment
    hallmark_rows: List[Dict[str, Any]] = []
    hm_pvals: List[float] = []
    for pw_name, spec in cfg.panels.hallmark_subsets.items():
        idxs = _resolve_gene_indices(spec.get("genes") or [], gene_ids, gene_names)
        bg_idxs = [i for i in range(len(df_best)) if i not in set(idxs)]
        if idxs and bg_idxs:
            r_pw = all_r[idxs]
            r_bg = all_r[bg_idxs]
            u_stat, p_val = stats.mannwhitneyu(r_pw, r_bg, alternative="greater")
            n1, n2 = len(r_pw), len(r_bg)
            mu_u = (n1 * n2) / 2.0
            sigma_u = math.sqrt((n1 * n2 * (n1 + n2 + 1)) / 12.0)
            mw_z = float((u_stat - mu_u) / max(sigma_u, 1e-12))
            rb_r = float((2.0 * u_stat) / max(1, n1 * n2) - 1.0)
            med_pw = float(np.median(r_pw))
            p_clean = float(p_val) if np.isfinite(p_val) else 1.0
        else:
            u_stat, mw_z, rb_r, med_pw, p_clean = 0.0, 0.0, 0.0, 0.0, 1.0

        hallmark_rows.append(
            {
                "pathway": pw_name,
                "domain": str(spec.get("domain", "")),
                "method": "curated_subset_mannwhitney_z_not_msigdb_gsea",
                "n_genes_present": len(idxs),
                "genes_present": ", ".join(gene_names[i] for i in idxs),
                "median_r": med_pw,
                "mannwhitney_u": float(u_stat),
                "mannwhitney_z": mw_z,
                "nes": mw_z,
                "rank_biserial_r": rb_r,
                "p_val": p_clean,
            }
        )
        hm_pvals.append(p_clean)

    hm_q = compute_bh_q_values(np.asarray(hm_pvals, dtype=np.float64))
    for row, q in zip(hallmark_rows, hm_q):
        row["fdr_q"] = float(q)
        row["significant_fdr"] = bool(q < 0.05)

    pd.DataFrame(hallmark_rows).to_csv(out_root / "hallmark_enrichment.csv", index=False)

    # Organ modules
    organ_results: Dict[str, Any] = {}
    for org_key in cfg.panels.selected_organs:
        spec = cfg.panels.organ_modules.get(org_key, {})
        idxs = _resolve_gene_indices(spec.get("genes") or [], gene_ids, gene_names)
        organ_results[org_key] = {
            "n_genes_present": len(idxs),
            "genes_present": [gene_names[i] for i in idxs],
            "median_pearson_r": float(np.median(all_r[idxs])) if idxs else 0.0,
        }

    summary = {
        "best_model": best_model,
        "n_domains": len(domain_results),
        "domains": domain_results,
        "organ_modules": organ_results,
        "n_hallmark_significant_fdr05": int(sum(1 for r in hallmark_rows if r["significant_fdr"])),
    }
    (out_root / "biology_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


# ---------------------------------------------------------------------------
# Subcommand 10: subtype (Generic Multi-Hot Nearest Template Prediction)
# ---------------------------------------------------------------------------


def _load_generic_templates(template_tsv: Union[str, Path]) -> pd.DataFrame:
    """
    Load a generic ``(gene_id, subtype_class)`` template TSV, also supporting
    ``ensembl_id``/``gene_symbol`` + ``cms_class`` aliases cleanly.
    """
    path = Path(template_tsv)
    if not path.is_file():
        raise FileNotFoundError(f"Template TSV not found: {path}")

    df = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    if df.empty:
        raise ValueError(f"Template TSV is empty: {path}")

    cls_col = next((c for c in ("subtype_class", "cms_class", "class", "subtype") if c in df.columns), None)
    if cls_col is None:
        raise ValueError("Template TSV must contain 'subtype_class' (or 'cms_class'/'subtype') column.")

    has_gene_id = "gene_id" in df.columns
    has_ensg = "ensembl_id" in df.columns
    has_sym = "gene_symbol" in df.columns or "gene_name" in df.columns
    if not (has_gene_id or has_ensg or has_sym):
        raise ValueError("Template TSV must contain 'gene_id' (or 'ensembl_id'/'gene_symbol') column.")

    sym_col = "gene_symbol" if "gene_symbol" in df.columns else ("gene_name" if "gene_name" in df.columns else None)
    out = pd.DataFrame(
        {
            "gene_id": df["gene_id"].str.strip() if has_gene_id else (df["ensembl_id"].str.strip() if has_ensg else df[sym_col].str.strip()),
            "gene_symbol": df[sym_col].str.strip() if sym_col else (df["gene_id"].str.strip() if has_gene_id else ""),
            "subtype_class": df[cls_col].str.strip(),
        }
    )
    out = out[(out["subtype_class"] != "") & ((out["gene_id"] != "") | (out["gene_symbol"] != ""))].copy()
    return out


def run_generic_ntp(
    expr_df: pd.DataFrame,
    templates_df: pd.DataFrame,
    gene_names: Optional[Dict[str, str]] = None,
    n_perm: int = 1000,
    fdr_threshold: float = 0.05,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Generic multi-hot Nearest Template Prediction (Hoshida 2010) for arbitrary
    ``(gene_id, subtype_class)`` templates with row-permutation p-values and BH-FDR.
    """
    if expr_df.shape[1] < 2:
        raise ValueError(f"NTP requires >= 2 samples for gene-wise z-scoring, got {expr_df.shape[1]}")
    classes = sorted(templates_df["subtype_class"].unique().tolist())
    if len(classes) < 2:
        raise ValueError(f"NTP requires >= 2 subtype classes, got {classes}")

    row_vars = np.where(np.isfinite(expr_df.var(axis=1, ddof=0).to_numpy(dtype=np.float64)), expr_df.var(axis=1, ddof=0).to_numpy(dtype=np.float64), -1.0)
    id_lookup: Dict[str, int] = {}
    for pos, raw_id in enumerate(expr_df.index):
        gid_s = str(raw_id).strip()
        for key in (gid_s.upper(), strip_ensembl_version(gid_s).upper()):
            if key and (key not in id_lookup or row_vars[pos] > row_vars[id_lookup[key]]):
                id_lookup[key] = pos
        if gene_names and gid_s in gene_names:
            sym_u = str(gene_names[gid_s]).strip().upper()
            if sym_u and (sym_u not in id_lookup or row_vars[pos] > row_vars[id_lookup[sym_u]]):
                id_lookup[sym_u] = pos

    matched_pairs: List[Tuple[int, str]] = []
    seen_pairs: set[Tuple[int, str]] = set()
    for _, row in templates_df.iterrows():
        gid_u = strip_ensembl_version(row["gene_id"]).upper()
        sym_u = str(row["gene_symbol"]).strip().upper()
        cls = str(row["subtype_class"])
        idx = id_lookup.get(gid_u)
        if idx is None and sym_u:
            idx = id_lookup.get(sym_u)
        if idx is None or row_vars[idx] <= 1e-12:
            continue
        pair = (idx, cls)
        if pair not in seen_pairs:
            seen_pairs.add(pair)
            matched_pairs.append(pair)

    unique_rows = sorted({idx for idx, _ in matched_pairs})
    if len(unique_rows) < len(classes):
        raise ValueError(f"Too few variable matched template genes ({len(unique_rows)}) for classes {classes}")

    row_map = {orig: new for new, orig in enumerate(unique_rows)}
    X = expr_df.iloc[unique_rows].to_numpy(dtype=np.float64)
    mean = X.mean(axis=1, keepdims=True)
    std = np.clip(X.std(axis=1, ddof=1, keepdims=True), 1e-8, None)
    Z = (X - mean) / std
    z_norms = np.clip(np.linalg.norm(Z, axis=0, keepdims=True), 1e-12, None)
    Z_norm = Z / z_norms

    cls_to_col = {c: i for i, c in enumerate(classes)}
    T = np.zeros((len(unique_rows), len(classes)), dtype=np.float64)
    for orig_idx, cls in matched_pairs:
        T[row_map[orig_idx], cls_to_col[cls]] = 1.0
    t_norms = np.linalg.norm(T, axis=0, keepdims=True)
    if np.any(t_norms <= 0):
        empty_cls = [c for c, i in cls_to_col.items() if t_norms[0, i] <= 0]
        raise ValueError(f"Template classes with zero matched genes: {empty_cls}")
    T_norm = T / t_norms

    sim_obs = Z_norm.T @ T_norm
    dist_obs = 1.0 - sim_obs
    best_col = np.argmin(dist_obs, axis=1)
    min_dist = dist_obs[np.arange(len(best_col)), best_col]
    nearest_cls = np.array([classes[i] for i in best_col], dtype=object)

    rng = np.random.default_rng(seed)
    n_matched = len(unique_rows)
    exceed = np.zeros(expr_df.shape[1], dtype=np.int64)
    for _ in range(max(1, int(n_perm))):
        perm = rng.permutation(n_matched)
        d_min_perm = 1.0 - np.max(Z_norm.T @ T_norm[perm], axis=1)
        exceed += d_min_perm <= (min_dist + 1e-12)

    p_vals = (exceed.astype(np.float64) + 1.0) / float(max(1, int(n_perm)) + 1)
    q_vals = compute_bh_q_values(p_vals)
    pred_cls = np.where(q_vals < fdr_threshold, nearest_cls, "Unclassified")

    out_dict: Dict[str, Any] = {
        "patient_id": [str(c) for c in expr_df.columns],
        "predicted_subtype": pred_cls.astype(str),
        "nearest_subtype": nearest_cls.astype(str),
        "min_distance": min_dist,
        "p_value": p_vals,
        "fdr": q_vals,
        "n_matched_genes": int(n_matched),
    }
    for col_i, cls in enumerate(classes):
        out_dict[f"d_{cls}"] = dist_obs[:, col_i]

    return pd.DataFrame(out_dict).set_index("patient_id")


def run_subtype(
    expr_dir: Union[str, Path],
    template_tsv: Union[str, Path],
    out_dir: Union[str, Path],
    preds_dir: Optional[Union[str, Path]] = None,
    n_perm: int = 1000,
    fdr_threshold: float = 0.05,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run generic multi-hot NTP subtyping on ground-truth and optional predicted expression."""
    expr_df, meta_df = _load_prepared_expression(expr_dir)
    gene_names = {str(gid): str(meta_df.loc[gid, "gene_name"]) for gid in expr_df.index}
    templates_df = _load_generic_templates(template_tsv)

    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    true_calls = run_generic_ntp(
        expr_df, templates_df, gene_names=gene_names, n_perm=n_perm, fdr_threshold=fdr_threshold, seed=seed
    )

    pred_eval_summary: Dict[str, Any] = {}
    if preds_dir is not None and Path(preds_dir).is_dir():
        p_root = Path(preds_dir)
        for npz_p in sorted(p_root.glob("*_test_predictions.npz")):
            m_name = npz_p.name[: -len("_test_predictions.npz")]
            if "__" in m_name or m_name == "mean_predictor":
                continue
            b = _load_npz_preds(npz_p)
            if len(b["patients"]) < 2:
                continue
            pred_df = pd.DataFrame(b["preds"].T, index=b["genes"], columns=b["patients"])
            pred_gene_names = dict(zip(b["genes"], b["gene_names"]))
            try:
                pred_calls = run_generic_ntp(
                    pred_df,
                    templates_df,
                    gene_names=pred_gene_names,
                    n_perm=n_perm,
                    fdr_threshold=fdr_threshold,
                    seed=seed,
                )
            except ValueError as exc:
                pred_eval_summary[m_name] = {"error": str(exc)}
                continue
            shared_pts = [pt for pt in pred_calls.index if pt in true_calls.index]
            nearest_agree = float(
                np.mean(
                    pred_calls.loc[shared_pts, "nearest_subtype"].to_numpy()
                    == true_calls.loc[shared_pts, "nearest_subtype"].to_numpy()
                )
            )
            called_agree = float(
                np.mean(
                    pred_calls.loc[shared_pts, "predicted_subtype"].to_numpy()
                    == true_calls.loc[shared_pts, "predicted_subtype"].to_numpy()
                )
            )
            pred_eval_summary[m_name] = {
                "n_test_patients": len(shared_pts),
                "nearest_subtype_agreement": nearest_agree,
                "called_subtype_agreement": called_agree,
                "predicted_counts": {str(k): int(v) for k, v in pred_calls["predicted_subtype"].value_counts().items()},
            }
            true_calls[f"{m_name}_nearest_subtype"] = pred_calls["nearest_subtype"].reindex(true_calls.index)

    true_calls.to_csv(out_root / "subtype_calls.csv", index=True)
    summary = {
        "n_patients": int(len(true_calls)),
        "classes": sorted(templates_df["subtype_class"].unique().tolist()),
        "n_matched_genes": int(true_calls["n_matched_genes"].iloc[0]),
        "fdr_threshold": float(fdr_threshold),
        "n_perm": int(n_perm),
        "subtype_counts": {str(k): int(v) for k, v in true_calls["predicted_subtype"].value_counts().items()},
        "nearest_counts": {str(k): int(v) for k, v in true_calls["nearest_subtype"].value_counts().items()},
        "predicted_expression_ntp": pred_eval_summary,
    }
    (out_root / "subtype_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


# ---------------------------------------------------------------------------
# Subcommand 11: report
# ---------------------------------------------------------------------------


def run_report(
    audit_dir: Union[str, Path],
    biology_dir: Union[str, Path],
    out_dir: Union[str, Path],
    subtype_dir: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Generate consolidated JSON, Markdown, and standalone HTML benchmark reports."""
    audit_json = Path(audit_dir) / "audit_summary.json"
    bio_json = Path(biology_dir) / "biology_summary.json"
    if not audit_json.is_file():
        raise FileNotFoundError(f"Audit summary not found: {audit_json}")
    if not bio_json.is_file():
        raise FileNotFoundError(f"Biology summary not found: {bio_json}")

    audit_data = json.loads(audit_json.read_text(encoding="utf-8"))
    bio_data = json.loads(bio_json.read_text(encoding="utf-8"))

    subtype_data: Optional[Dict[str, Any]] = None
    if subtype_dir is not None:
        sub_json = Path(subtype_dir) / "subtype_summary.json"
        if sub_json.is_file():
            subtype_data = json.loads(sub_json.read_text(encoding="utf-8"))

    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    consolidated = {
        "project": "PathoTx-Bench",
        "author": "Sri Harsha Meghadri",
        "audit": audit_data,
        "biology": bio_data,
        "subtype": subtype_data,
    }
    (out_root / "benchmark_report.json").write_text(json.dumps(consolidated, indent=2) + "\n", encoding="utf-8")

    # Markdown report
    md_lines = [
        "# PathoTx-Bench Benchmark Report",
        "",
        f"**Best Model**: `{audit_data.get('best_model', 'N/A')}`  ",
        f"**Paired Specimen Preps**: `{audit_data.get('has_paired_specimen_prep', False)}`",
        "",
        "## Model Performance Summary",
        "",
        "| Model | Median r | Mean r | Median rho | Mean MSE | FDR<0.05 Genes |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for m_name, m_sum in sorted(
        audit_data.get("model_summaries", {}).items(),
        key=lambda kv: -kv[1].get("median_pearson_r", 0.0),
    ):
        md_lines.append(
            f"| `{m_name}` | {m_sum['median_pearson_r']:.4f} | {m_sum['mean_pearson_r']:.4f} | "
            f"{m_sum['median_spearman_rho']:.4f} | {m_sum['mean_mse']:.4f} | {m_sum['significant_genes_fdr05']} |"
        )

    md_lines.extend(
        [
            "",
            "## Biological Domain Validation (6-Domain BH-FDR)",
            "",
            "| Domain | Genes | Median r | Composite r | Composite p | Composite q |",
            "| :--- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for _, dom in bio_data.get("domains", {}).items():
        md_lines.append(
            f"| {dom['name']} | {dom['n_genes_present']} | {dom['median_pearson_r']:.4f} | "
            f"{dom['composite_pearson_r']:.4f} | {dom['composite_p_value']:.4g} | {dom['composite_q_value']:.4g} |"
        )

    if subtype_data is not None:
        md_lines.extend(
            [
                "",
                "## Generic Subtype NTP Summary",
                "",
                f"- Classes: `{', '.join(subtype_data.get('classes', []))}`",
                f"- Matched Template Genes: `{subtype_data.get('n_matched_genes', 0)}`",
                f"- Subtype Counts: `{json.dumps(subtype_data.get('subtype_counts', {}))}`",
            ]
        )

    md_text = "\n".join(md_lines) + "\n"
    (out_root / "benchmark_report.md").write_text(md_text, encoding="utf-8")

    # Standalone HTML report
    model_rows_html = "".join(
        f"<tr><td><code>{html.escape(m)}</code></td>"
        f"<td>{s['median_pearson_r']:.4f}</td>"
        f"<td>{s['mean_pearson_r']:.4f}</td>"
        f"<td>{s['median_spearman_rho']:.4f}</td>"
        f"<td>{s['mean_mse']:.4f}</td>"
        f"<td>{s['significant_genes_fdr05']}</td></tr>"
        for m, s in sorted(
            audit_data.get("model_summaries", {}).items(),
            key=lambda kv: -kv[1].get("median_pearson_r", 0.0),
        )
    )
    dom_rows_html = "".join(
        f"<tr><td>{html.escape(str(d['name']))}</td>"
        f"<td>{d['n_genes_present']}</td>"
        f"<td>{d['median_pearson_r']:.4f}</td>"
        f"<td>{d['composite_pearson_r']:.4f}</td>"
        f"<td>{d['composite_p_value']:.4g}</td>"
        f"<td>{d['composite_q_value']:.4g}</td></tr>"
        for d in bio_data.get("domains", {}).values()
    )
    html_doc = (
        "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>"
        "<title>PathoTx-Bench Report</title>"
        "<style>body{font-family:system-ui,sans-serif;max-width:960px;margin:2rem auto;padding:0 1rem;color:#1a1a1a}"
        "table{border-collapse:collapse;width:100%;margin:1rem 0}th,td{border:1px solid #ddd;padding:8px;text-align:left}"
        "th{background:#f5f6f8}</style></head><body>"
        "<h1>PathoTx-Bench Benchmark Report</h1>"
        f"<p><strong>Best Model:</strong> <code>{html.escape(str(audit_data.get('best_model', 'N/A')))}</code></p>"
        "<h2>Model Performance</h2><table><thead><tr><th>Model</th><th>Median r</th><th>Mean r</th>"
        "<th>Median rho</th><th>Mean MSE</th><th>FDR&lt;0.05</th></tr></thead>"
        f"<tbody>{model_rows_html}</tbody></table>"
        "<h2>6-Domain Biological Composites</h2><table><thead><tr><th>Domain</th><th>Genes</th>"
        "<th>Median r</th><th>Composite r</th><th>Composite p</th><th>Composite q</th></tr></thead>"
        f"<tbody>{dom_rows_html}</tbody></table>"
        "</body></html>\n"
    )
    (out_root / "benchmark_report.html").write_text(html_doc, encoding="utf-8")
    return consolidated


# ---------------------------------------------------------------------------
# Subcommand 12: import-tcga
# ---------------------------------------------------------------------------


def run_import_tcga(
    mapping_csv: Union[str, Path],
    wsi_dir: Union[str, Path],
    expr_dir: Union[str, Path],
    out_csv: Union[str, Path],
    cohort_id: str = "tcga",
    tissue_type: str = "tcga",
    skip_missing: bool = False,
) -> pd.DataFrame:
    """Delegate TCGA metadata translation to isolated ``pathotx.io.importers.tcga``."""
    return import_tcga_to_samplesheet(
        mapping_csv=mapping_csv,
        wsi_dir=wsi_dir,
        expr_dir=expr_dir,
        out_csv=out_csv,
        cohort_id=cohort_id,
        tissue_type=tissue_type,
        skip_missing=skip_missing,
    )


# ---------------------------------------------------------------------------
# Subcommand 13: make-synthetic
# ---------------------------------------------------------------------------


def _draw_synthetic_slide_tif(
    out_path: Path,
    z_vec: np.ndarray,
    prep: str,
    tissue_type: str,
    rng: np.random.Generator,
    size: int = 192,
) -> None:
    """Create a fast synthetic RGB TIFF WSI whose histology texture encodes ``z_vec``."""
    # White glass background with an irregular rounded central tissue region
    img = np.full((size, size, 3), 248, dtype=np.float32)
    yy, xx = np.ogrid[:size, :size]
    cy, cx = size / 2.0, size / 2.0
    mask = ((xx - cx) ** 2 + (yy - cy) ** 2) <= (size * 0.42) ** 2

    # Base pink/violet H&E cytoplasm tuned by tissue_type and FFPE vs Frozen prep
    base_r = 215.0 - 25.0 * float(z_vec[2]) + (8.0 if tissue_type == "lung" else -8.0)
    base_g = 175.0 - 30.0 * float(z_vec[0]) + (5.0 if prep == "ffpe" else -5.0)
    base_b = 200.0 - 20.0 * float(z_vec[1]) + (6.0 if prep == "frozen" else -4.0)

    noise = rng.normal(0.0, 10.0, size=(size, size, 3)).astype(np.float32)
    img[mask, 0] = np.clip(base_r + noise[mask, 0], 30, 240)
    img[mask, 1] = np.clip(base_g + noise[mask, 1], 30, 240)
    img[mask, 2] = np.clip(base_b + noise[mask, 2], 30, 240)

    # Crisp dark nuclei speckles & stroma fibers so Laplacian blur filter passes cleanly
    n_nuclei = int(max(40, 110 + 45 * z_vec[0] + 35 * z_vec[1]))
    ny = rng.integers(int(size * 0.16), int(size * 0.84), size=n_nuclei)
    nx = rng.integers(int(size * 0.16), int(size * 0.84), size=n_nuclei)
    for y_c, x_c in zip(ny, nx):
        if mask[y_c, x_c]:
            y1, y2 = max(0, y_c - 2), min(size, y_c + 2)
            x1, x2 = max(0, x_c - 2), min(size, x_c + 2)
            img[y1:y2, x1:x2] = np.array([75.0, 45.0, 125.0], dtype=np.float32)

    rgb = np.clip(img, 0, 255).astype(np.uint8)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if _HAS_TIFFFILE:
        tifffile.imwrite(str(out_path), rgb, compression=None)
    else:
        Image.fromarray(rgb, mode="RGB").save(out_path, format="TIFF")


def run_make_synthetic(
    out_dir: Union[str, Path],
    n_patients: int = 12,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Generate a deterministic synthetic multi-tissue (``lung`` + ``kidney``),
    multi-prep (``ffpe`` + ``frozen``) cohort with real ``.tif`` WSIs, combined
    expression ``.tsv``, subtype template ``.tsv``, ``samplesheet.csv``, and ``config.yaml``.
    """
    if n_patients < 6:
        raise ValueError(f"make-synthetic requires n_patients >= 6, got {n_patients}")

    rng = np.random.default_rng(seed)
    root = Path(out_dir)
    slides_dir = root / "slides"
    slides_dir.mkdir(parents=True, exist_ok=True)

    sites = ("SITE_A", "SITE_B", "SITE_C")
    tissues = ("lung", "kidney")
    preps = ("ffpe", "frozen")

    # 3 subtype archetypes driving expression + morphology
    subtype_names = ("SUBTYPE_IMMUNE", "SUBTYPE_PROLIF", "SUBTYPE_STROMA")
    latent_z = np.zeros((n_patients, 3), dtype=np.float64)
    patient_ids: List[str] = []
    sheet_rows: List[Dict[str, Any]] = []

    for i in range(n_patients):
        pid = f"SYN-PT-{i + 1:03d}"
        patient_ids.append(pid)
        cls_idx = i % 3
        z = np.zeros(3, dtype=np.float64)
        z[cls_idx] = 1.6
        z += rng.normal(0.0, 0.25, size=3)
        latent_z[i] = z

        tissue = tissues[i % len(tissues)]
        site = sites[i % len(sites)]
        sample_id = f"SYN-SMP-{i + 1:03d}"
        for prep in preps:
            slide_id = f"{pid}_{prep}"
            tif_path = slides_dir / f"{slide_id}.tif"
            _draw_synthetic_slide_tif(tif_path, z, prep=prep, tissue_type=tissue, rng=rng)
            sheet_rows.append(
                {
                    "patient_id": pid,
                    "sample_id": sample_id,
                    "slide_id": slide_id,
                    "slide_path": f"slides/{slide_id}.tif",
                    "cohort_id": "synthetic_multi",
                    "tissue_type": tissue,
                    "specimen_prep": prep,
                    "tissue_state": "primary_tumor",
                    "site_id": site,
                    "mpp": 0.5,
                    "split": "",
                }
            )

    samplesheet_path = root / "samplesheet.csv"
    pd.DataFrame(sheet_rows).to_csv(samplesheet_path, index=False)

    # Combined expression matrix (core domains + organ markers + background genes)
    core_groups = [
        (["CD8A", "CD3D", "CD3E", "PTPRC", "CD68", "CD163", "IGKC", "PDCD1", "CTLA4", "CD274"], 0),
        (["MKI67", "PCNA", "TOP2A", "CDK1", "CCNB1", "AURKA"], 1),
        (["COL1A1", "ACTA2", "FAP", "VIM", "VEGFA", "CD34", "PECAM1", "TP53", "BAX", "BCL2"], 2),
        (["NKX2-1", "SFTPB", "PAX8", "CA9"], None),
    ]
    gene_rows: List[Dict[str, Any]] = []
    template_rows: List[Dict[str, str]] = []
    seen_genes: set[str] = set()

    for sym_list, z_dim in core_groups:
        for sym in sym_list:
            seen_genes.add(sym)
            if z_dim is not None:
                signal = 5.0 + 1.8 * latent_z[:, z_dim] + rng.normal(0.0, 0.25, size=n_patients)
                template_rows.append({"gene_id": sym, "subtype_class": subtype_names[z_dim]})
            else:
                tissue_bias = np.array([1.2 if (i % 2 == 0 and sym in {"NKX2-1", "SFTPB"}) or (i % 2 == 1 and sym in {"PAX8", "CA9"}) else -0.8 for i in range(n_patients)])
                signal = 4.5 + tissue_bias + rng.normal(0.0, 0.3, size=n_patients)
            tpm = np.maximum(0.0, np.power(2.0, signal) - 1.0)
            row = {"gene_id": sym, "gene_name": sym, "gene_type": "protein_coding"}
            for p_idx, pid in enumerate(patient_ids):
                row[pid] = round(float(tpm[p_idx]), 4)
            gene_rows.append(row)

    # Add extra synthetic variable genes + multi-hot template entries
    for g_idx in range(1, 35):
        sym = f"SYN_GENE_{g_idx:03d}"
        if sym in seen_genes:
            continue
        z_dim = g_idx % 3
        signal = 4.0 + 1.4 * latent_z[:, z_dim] + rng.normal(0.0, 0.4, size=n_patients)
        tpm = np.maximum(0.0, np.power(2.0, signal) - 1.0)
        row = {"gene_id": sym, "gene_name": sym, "gene_type": "protein_coding"}
        for p_idx, pid in enumerate(patient_ids):
            row[pid] = round(float(tpm[p_idx]), 4)
        gene_rows.append(row)
        template_rows.append({"gene_id": sym, "subtype_class": subtype_names[z_dim]})
        if g_idx % 5 == 0:
            # Multi-hot marker belonging to a second subtype class
            template_rows.append({"gene_id": sym, "subtype_class": subtype_names[(z_dim + 1) % 3]})

    expr_path = root / "expression.tsv"
    pd.DataFrame(gene_rows).to_csv(expr_path, sep="\t", index=False)

    template_path = root / "templates.tsv"
    pd.DataFrame(template_rows).to_csv(template_path, sep="\t", index=False)

    # Balanced split fractions so 12 patients yields 6 train / 3 val / 3 test
    cfg = BenchmarkConfig.from_dict(
        {
            "project_name": "PathoTx-Bench-Synthetic",
            "seed": seed,
            "split": {"train_frac": 0.50, "val_frac": 0.25, "test_frac": 0.25},
            "expression": {
                "expr_matrix": "expression.tsv",
                "transform": "log2_p1",
                "allowed_biotypes": ["protein_coding"],
            },
            "extract": {
                "backbone": "synthetic",
                "tile_size": 64,
                "step_size": 64,
                "tile_um": 32.0,
                "target_mpp": 0.5,
                "fallback_mpp": 0.5,
                "max_patches_per_slide": 16,
            },
            "qc": "standard_he",
            "panels": {"selected_organs": ["lung", "kidney"]},
            "train": {
                "n_genes": 60,
                "max_patches": 16,
                "epochs": 4,
                "batch_size": 3,
                "patience": 0,
                "device": "cpu",
                "linear_models": ["ridge_cv_tuned", "elastic_net_regression", "mean_predictor"],
                "deep_models": ["gated_attention_mil", "patch_gcn_network", "edge_aware_transformer", "foundation_lora_adapter"],
            },
        },
        base_dir=root,
    )
    cfg.expr_matrix = "expression.tsv"
    cfg_path = root / "config.yaml"
    cfg.save_yaml(cfg_path)

    return {
        "out_dir": str(root),
        "n_patients": int(n_patients),
        "n_slides": int(len(sheet_rows)),
        "samplesheet": str(samplesheet_path),
        "expression": str(expr_path),
        "templates": str(template_path),
        "config": str(cfg_path),
    }
