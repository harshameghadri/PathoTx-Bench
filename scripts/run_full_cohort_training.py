#!/usr/bin/env python3
"""
Full Cohort Multi-Model Training and Benchmarking Pipeline (Cohort v3).

Trains and evaluates Linear Baselines (Huber et al., including RidgeCV and
validation-tuned ElasticNet) and 6 Deep MIL / Spatial / Transformer architectures
on tissue-matched, multi-slide aggregated TCGA-COAD/READ Whole-Slide Image bags
and GENCODE v36 protein-coding + IGKC RNA-seq profiles.
"""

import argparse
import json
import logging
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import h5py
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.checkpoint import checkpoint as grad_checkpoint
from torch.utils.data import DataLoader, Dataset

# Ensure project root and src/ are importable regardless of working directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from src.models.linear_baselines import LinearBaseline, MeanPredictor
from src.models.loss_functions import HybridMSEPearsonLoss
from src.models.spatial_graph_models import (
    EdgeAwareSpatialTransformer,
    PatchGCNRegressor,
)
from src.models.transformer_models import (
    CrossModalTransformer,
    FoundationModelAdapter,
    M2OSTRegressor,
)
from src.train_mil import MILRegressor
from src.utils import load_gencode_gene_map, set_random_seeds

# Curated biological signature + Hallmark panel (65 genes across Hypotheses A-E & checkpoints)
CURATED_BIOLOGICAL_PANEL: List[str] = [
    "CD8A", "CD3D", "CD3E", "PTPRC", "CD68", "CD163", "IGKC",
    "MKI67", "PCNA", "TOP2A",
    "COL1A1", "ACTA2", "FAP", "VIM",
    "VEGFA", "CD34", "PECAM1",
    "TP53", "BAX", "BCL2",
    "PDCD1", "CTLA4", "CD274",
    "FN1", "SNAI1", "ZEB1", "MMP2",
    "IFNG", "IL2RA", "TNF", "CXCL9",
    "CDK1", "CCNB1", "AURKA", "PLK1", "E2F1", "MCM2", "MCM6", "TYMS", "CDC6",
    "GZMB", "PRF1", "STAT1", "FASLG",
    "FLT1", "KDR", "ANGPT2", "VWF",
    "IRF1", "CXCL10", "SOCS1",
    "CASP3", "CASP8", "FAS", "BID",
    "HIF1A", "SLC2A1", "LDHA", "ENO1", "CA9",
    "MYC", "NPM1", "ODC1", "CAD", "HNRNPD",
]

SAMPLE_TYPE_PRIORITY: Dict[str, int] = {
    "Primary Tumor": 0,
    "Solid Tissue Normal": 1,
    "Recurrent Tumor": 2,
    "Metastatic": 3,
}


def setup_logging() -> logging.Logger:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - [%(levelname)s] - %(message)s",
    )
    return logging.getLogger("PathoTxBench-CohortTrainingV3")


def compute_patch_normalization_stats(records: List[Dict]) -> Tuple[np.ndarray, np.ndarray]:
    """Compute exact patch-level feature mean and std across all patches of training slides."""
    if not records:
        raise ValueError("Cannot compute patch normalization stats from empty records.")

    sum_x: Optional[np.ndarray] = None
    sum_x2: Optional[np.ndarray] = None
    total_patches = 0

    for rec in records:
        h5_paths = rec.get("h5_paths") or [rec["h5_path"]]
        for h5_path in h5_paths:
            with h5py.File(h5_path, "r") as hf:
                feats = np.asarray(hf["features"][:], dtype=np.float64)
            if feats.ndim == 1:
                feats = feats.reshape(1, -1)
            if feats.shape[0] == 0:
                continue
            if sum_x is None:
                sum_x = feats.sum(axis=0, dtype=np.float64)
                sum_x2 = np.square(feats, dtype=np.float64).sum(axis=0, dtype=np.float64)
            else:
                sum_x += feats.sum(axis=0, dtype=np.float64)
                sum_x2 += np.square(feats, dtype=np.float64).sum(axis=0, dtype=np.float64)
            total_patches += int(feats.shape[0])

    if total_patches == 0 or sum_x is None or sum_x2 is None:
        raise ValueError("No patches found across records when computing normalization stats.")

    feat_mean_64 = sum_x / float(total_patches)
    feat_var_64 = np.maximum(sum_x2 / float(total_patches) - feat_mean_64 ** 2, 0.0)
    feat_mean = feat_mean_64.astype(np.float32)
    feat_std = np.clip(np.sqrt(feat_var_64), 1e-6, None).astype(np.float32)
    return feat_mean, feat_std


class SlideFeatureDataset(Dataset):
    """
    PyTorch Dataset loading multi-slide concatenated HDF5 patch bags per patient,
    applying zero-leakage train-only patch-level standardization, explicit per-patch
    slide_ids, and stochastic bag sampling during training (deterministic during eval).
    """

    def __init__(
        self,
        sample_records: List[Dict],
        expression_df: pd.DataFrame,
        max_patches: int = 512,
        feat_mean: Optional[np.ndarray] = None,
        feat_std: Optional[np.ndarray] = None,
        cache_in_memory: bool = True,
        is_train: bool = False,
        seed: int = 42,
    ):
        self.sample_records = sample_records
        self.expression_df = expression_df
        self.max_patches = max_patches
        self.genes = list(expression_df.index)
        self.feat_mean = feat_mean.astype(np.float32) if feat_mean is not None else None
        self.feat_std = np.clip(feat_std.astype(np.float32), 1e-6, None) if feat_std is not None else None
        self.cache_in_memory = cache_in_memory
        self.is_train = bool(is_train)
        self.rng = np.random.default_rng(seed)
        self._raw_cache: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, str]] = {}

        if self.cache_in_memory:
            for idx in range(len(self.sample_records)):
                self._raw_cache[idx] = self._load_raw_item(idx)

    def _load_raw_item(self, idx: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, str]:
        rec = self.sample_records[idx]
        patient = rec["patient_barcode"]
        h5_paths = rec.get("h5_paths") or [rec["h5_path"]]

        all_feats = []
        all_coords = []
        all_slide_ids = []
        for slide_idx, h5_path in enumerate(h5_paths):
            with h5py.File(h5_path, "r") as hf:
                feats = hf["features"][:].astype(np.float32)
                if feats.ndim == 1:
                    feats = feats.reshape(1, -1)
                if len(feats) == 0:
                    continue
                if "coordinates" in hf:
                    coords = hf["coordinates"][:].astype(np.float32)
                elif "coords" in hf:
                    coords = hf["coords"][:].astype(np.float32)
                else:
                    n_p = len(feats)
                    grid_side = int(np.ceil(np.sqrt(max(1, n_p))))
                    gx = (np.arange(n_p) % grid_side).astype(np.float32) * 512.0
                    gy = (np.arange(n_p) // grid_side).astype(np.float32) * 512.0
                    coords = np.stack([gx, gy], axis=-1)

            all_feats.append(feats)
            all_coords.append(coords)
            all_slide_ids.append(np.full(len(feats), slide_idx, dtype=np.int64))

        if not all_feats:
            raise ValueError(f"Patient {patient} has zero patches across {h5_paths}")

        feats_raw = np.concatenate(all_feats, axis=0)
        coords_raw = np.concatenate(all_coords, axis=0)
        slide_ids_raw = np.concatenate(all_slide_ids, axis=0)
        expr_np = self.expression_df[patient].values.astype(np.float32)
        return feats_raw, coords_raw, slide_ids_raw, expr_np, patient

    def __len__(self) -> int:
        return len(self.sample_records)

    def __getitem__(
        self, idx: int
    ) -> Tuple[torch.Tensor, torch.Tensor, str, torch.Tensor, torch.Tensor]:
        if self.cache_in_memory and idx in self._raw_cache:
            feats_raw, coords_raw, slide_ids_raw, expr_np, patient = self._raw_cache[idx]
        else:
            feats_raw, coords_raw, slide_ids_raw, expr_np, patient = self._load_raw_item(idx)

        n_total = len(feats_raw)
        if n_total > self.max_patches:
            if self.is_train:
                indices = np.sort(
                    self.rng.choice(n_total, size=self.max_patches, replace=False)
                )
            else:
                indices = np.linspace(0, n_total - 1, self.max_patches, dtype=int)
            feats = feats_raw[indices]
            coords = coords_raw[indices]
            slide_ids = slide_ids_raw[indices]
        else:
            feats = feats_raw
            coords = coords_raw
            slide_ids = slide_ids_raw

        if self.feat_mean is not None and self.feat_std is not None:
            feats = (feats - self.feat_mean) / self.feat_std

        return (
            torch.from_numpy(np.ascontiguousarray(feats, dtype=np.float32)),
            torch.from_numpy(np.ascontiguousarray(expr_np, dtype=np.float32)),
            patient,
            torch.from_numpy(np.ascontiguousarray(coords, dtype=np.float32)),
            torch.from_numpy(np.ascontiguousarray(slide_ids, dtype=np.int64)),
        )


def collate_bag(batch):
    feats_list = [item[0] for item in batch]
    exprs = torch.stack([item[1] for item in batch])
    patients = [item[2] for item in batch]
    coords_list = [item[3] for item in batch]
    slide_ids_list = [item[4] for item in batch]
    return feats_list, exprs, patients, coords_list, slide_ids_list


def extract_predictions(pred_output):
    """Safely extract prediction tensor whether model returns Tensor or (Tensor, Attn)."""
    if isinstance(pred_output, tuple):
        return pred_output[0]
    return pred_output


def compute_bh_q_values(p_values: np.ndarray) -> np.ndarray:
    """Compute Benjamini-Hochberg FDR adjusted p-values (q-values)."""
    p_values = np.asarray(p_values, dtype=np.float64)
    n = len(p_values)
    if n == 0:
        return np.array([], dtype=np.float64)
    p_clean = np.where(np.isfinite(p_values), np.clip(p_values, 0.0, 1.0), 1.0)
    sorted_indices = np.argsort(p_clean)
    sorted_p = p_clean[sorted_indices]
    q_values = np.zeros(n, dtype=np.float64)
    cummin = float("inf")
    for i in range(n - 1, -1, -1):
        rank = i + 1
        q = min(cummin, sorted_p[i] * n / rank)
        cummin = q
        q_values[sorted_indices[i]] = min(1.0, max(0.0, q))
    return q_values


def compute_fast_median_pearson(preds: np.ndarray, targets: np.ndarray) -> float:
    """Fast vectorized per-gene median Pearson r for validation checkpoint selection."""
    if preds.shape[0] < 3:
        return 0.0
    p_c = preds - preds.mean(axis=0, keepdims=True)
    t_c = targets - targets.mean(axis=0, keepdims=True)
    p_ss = np.sum(p_c ** 2, axis=0)
    t_ss = np.sum(t_c ** 2, axis=0)
    denom = np.sqrt(p_ss * t_ss)
    valid = denom > 1e-12
    r = np.zeros(preds.shape[1], dtype=np.float64)
    r[valid] = np.sum(p_c[:, valid] * t_c[:, valid], axis=0) / denom[valid]
    return float(np.median(r))


def _one_sided_pearsonr(p: np.ndarray, t: np.ndarray) -> Tuple[float, float]:
    """Compute one-sided (alternative='greater') Pearson correlation and p-value."""
    try:
        r, p_val = stats.pearsonr(p, t, alternative="greater")
    except TypeError:
        r, p_two = stats.pearsonr(p, t)
        if not np.isfinite(r) or not np.isfinite(p_two):
            return 0.0, 1.0
        p_val = p_two / 2.0 if r >= 0 else 1.0 - p_two / 2.0
    r_clean = float(r) if np.isfinite(r) else 0.0
    p_clean = float(np.clip(p_val, 0.0, 1.0)) if np.isfinite(p_val) else 1.0
    return r_clean, p_clean


def _one_sided_spearmanr(p: np.ndarray, t: np.ndarray) -> Tuple[float, float]:
    """Compute one-sided (alternative='greater') Spearman correlation and p-value."""
    n = len(p)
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
    rho_clean = float(rho) if np.isfinite(rho) else 0.0
    sp_clean = float(np.clip(sp_val, 0.0, 1.0)) if np.isfinite(sp_val) else 1.0
    return rho_clean, sp_clean


def evaluate_model_predictions(
    preds: np.ndarray,
    targets: np.ndarray,
    genes: List[str],
    gene_names: List[str],
    gene_types: List[str],
) -> pd.DataFrame:
    """Compute per-gene Pearson, Spearman, MSE, MAE, and one-sided BH-FDR q-values."""
    results = []
    n_genes = min(preds.shape[1], len(genes))
    for i in range(n_genes):
        p = preds[:, i]
        t = targets[:, i]
        mask = np.isfinite(p) & np.isfinite(t)
        if int(mask.sum()) >= 3 and np.std(p[mask]) > 1e-6 and np.std(t[mask]) > 1e-6:
            pearson_r, p_val = _one_sided_pearsonr(p[mask], t[mask])
            spearman_rho, sp_val = _one_sided_spearmanr(p[mask], t[mask])
        else:
            pearson_r, p_val = 0.0, 1.0
            spearman_rho, sp_val = 0.0, 1.0

        mse = float(np.mean((p[mask] - t[mask]) ** 2)) if int(mask.sum()) > 0 else float("nan")
        mae = float(np.mean(np.abs(p[mask] - t[mask]))) if int(mask.sum()) > 0 else float("nan")
        results.append({
            "gene": genes[i],
            "gene_name": gene_names[i],
            "gene_type": gene_types[i],
            "gene_idx": i,
            "pearson_r": float(pearson_r) if np.isfinite(pearson_r) else 0.0,
            "pearson_p": float(p_val) if np.isfinite(p_val) else 1.0,
            "spearman_rho": float(spearman_rho) if np.isfinite(spearman_rho) else 0.0,
            "spearman_p": float(sp_val) if np.isfinite(sp_val) else 1.0,
            "mse": mse,
            "mae": mae,
        })

    df = pd.DataFrame(results)
    df["pearson_q"] = compute_bh_q_values(df["pearson_p"].values)
    df["spearman_q"] = compute_bh_q_values(df["spearman_p"].values)
    df["spearman_significant_fdr"] = df["spearman_q"] < 0.05
    df["pearson_significant_fdr"] = df["pearson_q"] < 0.05
    df["significant_fdr"] = df["spearman_q"] < 0.05
    return df[[
        "gene", "gene_name", "gene_type", "gene_idx",
        "pearson_r", "pearson_p", "pearson_q",
        "spearman_rho", "spearman_p", "spearman_q",
        "mse", "mae", "significant_fdr", "pearson_significant_fdr", "spearman_significant_fdr",
    ]]


def summarize_eval_df(df_eval: pd.DataFrame) -> Dict:
    top_genes = (
        df_eval.sort_values(by="pearson_r", ascending=False)[
            ["gene", "gene_name", "gene_type", "pearson_r", "spearman_rho", "spearman_q"]
        ]
        .head(10)
        .to_dict(orient="records")
    )
    return {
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


def build_patient_records(
    mappings_dir: Path,
    features_dir: Path,
    expression_dir: Path,
    logger: logging.Logger,
) -> Dict[str, Dict]:
    """
    Strictly filter paired_samples_full_cohort.csv to sample_type_wsi == sample_type_rna,
    select each patient's primary matched RNA sample (preferring Primary Tumor), and
    collect ALL tissue-matched .h5 slides for that (patient_barcode, rna_filename) pair.
    """
    paired_df = pd.read_csv(mappings_dir / "paired_samples_full_cohort.csv")
    slide_feat_dir = features_dir / "slide_features"

    total_rows = len(paired_df)
    clean_df = paired_df[paired_df["sample_type_wsi"] == paired_df["sample_type_rna"]].copy()
    logger.info(
        f"Tissue-type strict filter: {len(clean_df)}/{total_rows} rows retained "
        f"({total_rows - len(clean_df)} tissue-mismatched rows removed)."
    )

    clean_df["h5_path"] = clean_df["wsi_filename"].apply(
        lambda w: str(slide_feat_dir / f"{Path(w).stem}.h5")
    )
    clean_df["rna_path"] = clean_df["rna_filename"].apply(
        lambda r: str(expression_dir / r)
    )
    clean_df = clean_df[
        clean_df["h5_path"].apply(lambda p: Path(p).exists())
        & clean_df["rna_path"].apply(lambda p: Path(p).exists())
    ].copy()

    patient_to_record: Dict[str, Dict] = {}
    for patient_barcode, grp in clean_df.groupby("patient_barcode"):
        available_types = grp["sample_type_wsi"].unique()
        best_type = sorted(
            available_types,
            key=lambda t: (SAMPLE_TYPE_PRIORITY.get(t, 99), str(t)),
        )[0]
        sub = grp[grp["sample_type_wsi"] == best_type].copy()
        sub["exact_sample_match"] = (
            sub["wsi_sample_barcode"].astype(str) != sub["rna_sample_barcode"].astype(str)
        ).astype(int)
        sub = sub.sort_values(
            by=["exact_sample_match", "rna_sample_barcode", "rna_filename", "wsi_filename"]
        )
        best_rna = str(sub.iloc[0]["rna_filename"])
        best_rna_barcode = str(sub.iloc[0]["rna_sample_barcode"])

        matched_slides_df = (
            sub[sub["rna_filename"] == best_rna]
            .drop_duplicates(subset=["wsi_filename"])
            .sort_values(by="wsi_filename")
        )
        wsi_filenames = matched_slides_df["wsi_filename"].astype(str).tolist()
        h5_paths = matched_slides_df["h5_path"].astype(str).tolist()
        slide_stems = [Path(w).stem for w in wsi_filenames]

        patient_to_record[str(patient_barcode)] = {
            "patient_barcode": str(patient_barcode),
            "sample_type": str(best_type),
            "rna_sample_barcode": best_rna_barcode,
            "rna_filename": best_rna,
            "wsi_filenames": wsi_filenames,
            "slide_stems": slide_stems,
            "h5_paths": h5_paths,
            "primary_slide_stem": slide_stems[0],
        }

    total_slides = sum(len(r["h5_paths"]) for r in patient_to_record.values())
    multi_slide_patients = sum(1 for r in patient_to_record.values() if len(r["h5_paths"]) > 1)
    logger.info(
        f"Matched {len(patient_to_record)} unique patients across {total_slides} clean WSI bags "
        f"({multi_slide_patients} multi-slide patients)."
    )
    return patient_to_record


def load_candidate_expression_matrix(
    patient_to_record: Dict[str, Dict],
    expression_dir: Path,
    logger: logging.Logger,
) -> Tuple[pd.DataFrame, Dict[str, Dict[str, str]]]:
    """
    Parse GENCODE v36 STAR TSVs (log2(tpm_unstranded + 1)), strip N_* rows,
    and filter to gene_type == 'protein_coding' plus IGKC (IG_C_gene).
    """
    cohort_patients = sorted(patient_to_record.keys())
    first_tsv = expression_dir / patient_to_record[cohort_patients[0]]["rna_filename"]

    gene_meta_all = load_gencode_gene_map(str(first_tsv))
    candidate_gene_ids = [
        gid for gid, meta in gene_meta_all.items()
        if meta.get("gene_type") == "protein_coding"
        or (meta.get("gene_name") == "IGKC" and meta.get("gene_type") == "IG_C_gene")
    ]
    candidate_set = set(candidate_gene_ids)
    gene_meta = {gid: gene_meta_all[gid] for gid in candidate_gene_ids}
    logger.info(
        f"GENCODE v36 candidate genes: {len(candidate_gene_ids)} "
        f"(protein_coding + IGKC from {len(gene_meta_all)} total genes)."
    )

    patient_series: Dict[str, np.ndarray] = {}
    gid_to_pos = {gid: i for i, gid in enumerate(candidate_gene_ids)}
    n_cand = len(candidate_gene_ids)

    for p in cohort_patients:
        rna_path = expression_dir / patient_to_record[p]["rna_filename"]
        df_counts = pd.read_csv(
            rna_path,
            sep="\t",
            comment="#",
            usecols=lambda c: c in {"gene_id", "tpm_unstranded"},
        )
        df_counts = df_counts[~df_counts["gene_id"].astype(str).str.startswith("N_")]
        df_counts = df_counts[df_counts["gene_id"].isin(candidate_set)]

        # Fast-path alignment when row order matches reference GENCODE order
        gids = df_counts["gene_id"].astype(str).tolist()
        vals = np.log2(df_counts["tpm_unstranded"].to_numpy(dtype=np.float32) + 1.0)
        if gids == candidate_gene_ids:
            patient_series[p] = vals
        else:
            arr = np.zeros(n_cand, dtype=np.float32)
            for gid, val in zip(gids, vals):
                arr[gid_to_pos[gid]] = val
            patient_series[p] = arr

    expr_df = pd.DataFrame(patient_series, index=candidate_gene_ids)
    return expr_df, gene_meta


def select_target_genes_zero_leakage(
    expr_df: pd.DataFrame,
    gene_meta: Dict[str, Dict[str, str]],
    train_pids: set,
    n_genes: int,
    logger: logging.Logger,
) -> Tuple[List[str], List[str], List[str]]:
    """
    Select 1,000 target genes strictly using training-patient variance:
    force-include all present genes from CURATED_BIOLOGICAL_PANEL, then fill
    remaining slots with highest-variance protein_coding genes on train split.
    """
    train_cols = [p for p in expr_df.columns if p in train_pids]
    if len(train_cols) == 0:
        raise ValueError("No training patients found in expression matrix.")

    train_var = expr_df[train_cols].var(axis=1, ddof=1)

    # Map HGNC symbol -> candidate Ensembl gene_ids (pick highest train variance if >1)
    symbol_to_gids: Dict[str, List[str]] = {}
    for gid, meta in gene_meta.items():
        gname = meta.get("gene_name", "")
        if gname:
            symbol_to_gids.setdefault(gname, []).append(gid)

    panel_gene_ids: List[str] = []
    seen_gids = set()
    missing_panel: List[str] = []
    for sym in CURATED_BIOLOGICAL_PANEL:
        cands = symbol_to_gids.get(sym, [])
        if not cands:
            missing_panel.append(sym)
            continue
        best_gid = max(cands, key=lambda g: float(train_var.loc[g]))
        if best_gid not in seen_gids:
            panel_gene_ids.append(best_gid)
            seen_gids.add(best_gid)

    logger.info(
        f"Curated biological panel: {len(panel_gene_ids)}/{len(CURATED_BIOLOGICAL_PANEL)} "
        f"genes force-included (missing: {missing_panel if missing_panel else 'none'})."
    )

    if len(panel_gene_ids) >= n_genes:
        target_genes = panel_gene_ids[:n_genes]
    else:
        ranked_gids = train_var.sort_values(ascending=False).index.tolist()
        fill_gids = [
            gid for gid in ranked_gids
            if gid not in seen_gids
            and gid in gene_meta
            and (
                gene_meta[gid].get("gene_type") == "protein_coding"
                or (
                    gene_meta[gid].get("gene_name") == "IGKC"
                    and gene_meta[gid].get("gene_type") == "IG_C_gene"
                )
            )
        ]
        needed = n_genes - len(panel_gene_ids)
        target_genes = panel_gene_ids + fill_gids[:needed]

    target_gene_names = [gene_meta[g]["gene_name"] for g in target_genes]
    target_gene_types = [gene_meta[g]["gene_type"] for g in target_genes]
    return target_genes, target_gene_names, target_gene_types


def compute_weighted_mean_features_and_targets(
    records: List[Dict],
    expression_df: pd.DataFrame,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute patch-count-weighted mean feature vector across all matched slides of each patient."""
    X_list, Y_list = [], []
    for rec in records:
        p = rec["patient_barcode"]
        h5_paths = rec.get("h5_paths") or [rec["h5_path"]]
        feat_sum = None
        total_patches = 0
        for h5_path in h5_paths:
            with h5py.File(h5_path, "r") as hf:
                feats = hf["features"][:]
                if feat_sum is None:
                    feat_sum = feats.sum(axis=0, dtype=np.float64)
                else:
                    feat_sum += feats.sum(axis=0, dtype=np.float64)
                total_patches += len(feats)
        mean_vec = (feat_sum / max(1, total_patches)).astype(np.float32)
        X_list.append(mean_vec)
        Y_list.append(expression_df[p].values.astype(np.float32))
    return np.stack(X_list, axis=0), np.stack(Y_list, axis=0)


def initialize_output_bias(model: nn.Module, y_mean: np.ndarray) -> None:
    """Initialize final regression output bias to Y_train.mean(axis=0) without double-counting residuals."""
    bias_t = torch.tensor(y_mean, dtype=torch.float32)
    with torch.no_grad():
        if isinstance(model, FoundationModelAdapter):
            model.residual_proj.bias.copy_(bias_t)
            model.gene_head[-1].bias.zero_()
        elif isinstance(model, MILRegressor):
            model.residual_proj.bias.copy_(bias_t)
            model.regressor[-1].bias.zero_()
        elif isinstance(model, CrossModalTransformer):
            model.residual_proj.bias.copy_(bias_t)
            model.output_projection.bias.zero_()
        elif isinstance(model, M2OSTRegressor):
            model.residual_proj.bias.copy_(bias_t)
            model.gene_decoder[-1].bias.zero_()
        elif isinstance(model, EdgeAwareSpatialTransformer):
            model.head[-1].bias.copy_(bias_t)
        elif isinstance(model, PatchGCNRegressor):
            model.gene_head[-1].bias.copy_(bias_t)


def instantiate_deep_model(model_name: str, feature_dim: int, n_genes: int) -> Tuple[nn.Module, Dict]:
    """Instantiate a deep architecture and return (model, serializable model_config)."""
    specs = {
        "foundation_lora_adapter": {
            "class": "FoundationModelAdapter",
            "kwargs": {"foundation_dim": feature_dim, "n_genes": n_genes, "adapter_rank": 32, "dropout": 0.15},
            "builder": lambda kw: FoundationModelAdapter(**kw),
        },
        "gated_attention_mil": {
            "class": "MILRegressor",
            "kwargs": {"input_dim": feature_dim, "hidden_dim": 512, "output_dim": n_genes, "dropout": 0.25},
            "builder": lambda kw: MILRegressor(**kw),
        },
        "cross_modal_transformer": {
            "class": "CrossModalTransformer",
            "kwargs": {"image_dim": feature_dim, "genomic_dim": n_genes, "d_model": 256, "n_heads": 8, "n_layers": 3, "dropout": 0.15},
            "builder": lambda kw: CrossModalTransformer(**kw),
        },
        "m2ost_transformer": {
            "class": "M2OSTRegressor",
            "kwargs": {"input_dim": feature_dim, "d_model": 256, "n_heads": 8, "n_layers": 3, "n_genes": n_genes, "dropout": 0.15},
            "builder": lambda kw: M2OSTRegressor(**kw),
        },
        "edge_aware_transformer": {
            "class": "EdgeAwareSpatialTransformer",
            "kwargs": {"input_dim": feature_dim, "d_model": 256, "n_heads": 8, "n_layers": 3, "n_genes": n_genes, "dropout": 0.15},
            "builder": lambda kw: EdgeAwareSpatialTransformer(**kw),
        },
        "patch_gcn_network": {
            "class": "PatchGCNRegressor",
            "kwargs": {"input_dim": feature_dim, "hidden_dim": 256, "n_genes": n_genes, "n_layers": 3, "k_neighbors": 8, "dropout": 0.2},
            "builder": lambda kw: PatchGCNRegressor(**kw),
        },
    }
    spec = specs[model_name]
    return spec["builder"](spec["kwargs"]), {"class": spec["class"], "kwargs": spec["kwargs"]}


def forward_deep_batch(
    model: nn.Module,
    feats_list: List[torch.Tensor],
    coords_list: List[torch.Tensor],
    device: torch.device,
    use_checkpoint: bool = False,
    slide_ids_list: Optional[List[torch.Tensor]] = None,
) -> torch.Tensor:
    """Run forward pass for any of the 6 deep architectures over a batch of slide bags."""
    if isinstance(model, (FoundationModelAdapter, CrossModalTransformer, M2OSTRegressor)):
        out = model(feats_list)
        return extract_predictions(out)
    if isinstance(model, MILRegressor):
        gpu_feats = [f.to(device) for f in feats_list]
        out = model(gpu_feats)
        return extract_predictions(out)
    if isinstance(model, (PatchGCNRegressor, EdgeAwareSpatialTransformer)):
        preds = []
        is_gcn = isinstance(model, PatchGCNRegressor)
        s_iter = slide_ids_list if slide_ids_list is not None else [None] * len(feats_list)
        for f, c, s in zip(feats_list, coords_list, s_iter):
            f_dev = f.to(device)
            c_dev = (c / 512.0).to(device) if (c is not None and is_gcn) else (c.to(device) if c is not None else None)
            s_dev = s.to(device) if s is not None else None
            if use_checkpoint and model.training:
                p = grad_checkpoint(model, f_dev, c_dev, s_dev, use_reentrant=False)
            else:
                p = model(f_dev, coords=c_dev, slide_ids=s_dev)
            preds.append(extract_predictions(p))
        return torch.cat(preds, dim=0)
    raise TypeError(f"Unsupported model type: {type(model)}")


def _unpack_bag_batch(batch):
    """Unpack DataLoader bag tuple supporting both 5-tuples (with slide_ids) and 4-tuples."""
    if len(batch) == 5:
        return batch
    feats_list, targets, patients, coords_list = batch
    return feats_list, targets, patients, coords_list, None


def predict_loader(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    """Run inference over a DataLoader and return (preds_np, targets_np)."""
    model.eval()
    all_preds, all_targets = [], []
    with torch.no_grad():
        for batch in loader:
            feats_list, targets, _, coords_list, slide_ids_list = _unpack_bag_batch(batch)
            preds = forward_deep_batch(
                model,
                feats_list,
                coords_list,
                device,
                use_checkpoint=False,
                slide_ids_list=slide_ids_list,
            )
            all_preds.append(preds.cpu().numpy())
            all_targets.append(targets.numpy())
    return np.vstack(all_preds), np.vstack(all_targets)


def train_deep_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    epochs: int = 45,
    lr: float = 3e-4,
    weight_decay: float = 1e-3,
    model_name: str = "Model",
) -> Tuple[nn.Module, Dict]:
    """Train a deep model with HybridMSEPearsonLoss and select best checkpoint by val median Pearson r."""
    model = model.to(device)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = HybridMSEPearsonLoss(lambda_mse=0.25, lambda_corr=0.75)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    use_ckpt = isinstance(model, (EdgeAwareSpatialTransformer, PatchGCNRegressor))

    best_val_median_r = -float("inf")
    best_epoch = 0
    best_state = None
    start_time = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        train_losses = []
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

        # Full-cohort validation evaluation
        val_preds, val_targets = predict_loader(model, val_loader, device)
        val_median_r = compute_fast_median_pearson(val_preds, val_targets)
        with torch.no_grad():
            val_loss = float(
                criterion(torch.from_numpy(val_preds), torch.from_numpy(val_targets)).item()
            )
        avg_train = float(np.mean(train_losses))

        if val_median_r > best_val_median_r:
            best_val_median_r = val_median_r
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            print(
                f"   [{model_name}] Epoch {epoch:02d}/{epochs:02d} | "
                f"Train Loss: {avg_train:.4f} | Val Loss: {val_loss:.4f} | "
                f"Val Median r: {val_median_r:.4f} (Best: {best_val_median_r:.4f} @ Ep{best_epoch})"
            )

    if best_state is not None:
        model.load_state_dict(best_state)

    elapsed = time.time() - start_time
    return model, {
        "best_val_median_r": float(best_val_median_r),
        "best_epoch": int(best_epoch),
        "training_seconds": round(elapsed, 2),
    }


def extract_tss_code(patient_barcode: str) -> str:
    """Extract TCGA Tissue Source Site (TSS) hospital code from TCGA-XX-XXXX barcode."""
    parts = str(patient_barcode).strip().split("-")
    if len(parts) >= 2 and parts[1]:
        return parts[1].upper()
    return "UNKNOWN"


def compute_tss_hospital_audit(
    cohort_records: List[Dict],
    X_all: np.ndarray,
    Y_all: np.ndarray,
    test_records: List[Dict],
    test_preds_by_model: Dict[str, np.ndarray],
) -> Dict:
    """
    Audit hospital / Tissue Source Site (TSS) confounding via:
      1. Within-TSS held-out test median Pearson r for every TSS with >= 5 test patients.
      2. Site-disjoint GroupKFold cross-validation across all cohort patients using RidgeCV.
    """
    patient_to_row = {rec["patient_barcode"]: idx for idx, rec in enumerate(cohort_records)}
    test_tss_codes = [extract_tss_code(rec["patient_barcode"]) for rec in test_records]

    # 1. Within-TSS test evaluation (n_patients >= 5)
    tss_to_test_indices: Dict[str, List[int]] = {}
    for pos, tss in enumerate(test_tss_codes):
        tss_to_test_indices.setdefault(tss, []).append(pos)

    test_tss_counts = {
        tss: len(idxs)
        for tss, idxs in sorted(tss_to_test_indices.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    }

    within_tss_by_site: Dict[str, Dict] = {}
    best_model_name: Optional[str] = None
    if test_records and test_preds_by_model:
        test_row_indices = [patient_to_row[rec["patient_barcode"]] for rec in test_records]
        Y_test_aligned = np.asarray(Y_all[test_row_indices], dtype=np.float64)

        overall_model_medians = {
            m_name: compute_fast_median_pearson(np.asarray(preds, dtype=np.float64), Y_test_aligned)
            for m_name, preds in test_preds_by_model.items()
            if m_name != "mean_predictor"
        }
        if overall_model_medians:
            best_model_name = max(overall_model_medians, key=overall_model_medians.get)

        for tss, idxs in sorted(tss_to_test_indices.items(), key=lambda kv: (-len(kv[1]), kv[0])):
            if len(idxs) < 5:
                continue
            y_sub = Y_test_aligned[idxs]
            per_model_r: Dict[str, float] = {}
            for m_name, preds in test_preds_by_model.items():
                if m_name == "mean_predictor":
                    continue
                p_sub = np.asarray(preds, dtype=np.float64)[idxs]
                per_model_r[m_name] = compute_fast_median_pearson(p_sub, y_sub)
            within_tss_by_site[tss] = {
                "n_patients": int(len(idxs)),
                "best_model_median_pearson_r": float(
                    per_model_r.get(best_model_name, 0.0) if best_model_name else 0.0
                ),
                "models": per_model_r,
            }

    # 2. Site-disjoint GroupKFold across full cohort using RidgeCV + StandardScaler
    cohort_groups = np.array([extract_tss_code(rec["patient_barcode"]) for rec in cohort_records])
    cohort_tss_counts = {}
    for g in cohort_groups:
        cohort_tss_counts[str(g)] = cohort_tss_counts.get(str(g), 0) + 1
    cohort_tss_counts = dict(sorted(cohort_tss_counts.items(), key=lambda kv: (-kv[1], kv[0])))

    n_unique_tss = len(cohort_tss_counts)
    folds_out: List[Dict] = []
    X_arr = np.asarray(X_all, dtype=np.float64)
    Y_arr = np.asarray(Y_all, dtype=np.float64)

    if n_unique_tss >= 2 and len(cohort_records) >= 4:
        n_splits = min(5, n_unique_tss)
        gkf = GroupKFold(n_splits=n_splits)
        alphas = np.logspace(-1, 5, 25)
        for fold_idx, (tr_idx, te_idx) in enumerate(gkf.split(X_arr, Y_arr, groups=cohort_groups), start=1):
            scaler = StandardScaler()
            X_tr = scaler.fit_transform(X_arr[tr_idx])
            X_te = scaler.transform(X_arr[te_idx])
            Y_tr = Y_arr[tr_idx]
            Y_te = Y_arr[te_idx]

            if len(tr_idx) >= 2:
                model = RidgeCV(alphas=alphas, alpha_per_target=True)
            else:
                model = Ridge(alpha=1.0)
            y_fit = Y_tr[:, 0] if Y_tr.shape[1] == 1 else Y_tr
            model.fit(X_tr, y_fit)
            preds_fold = np.asarray(model.predict(X_te), dtype=np.float64)
            if preds_fold.ndim == 1:
                preds_fold = preds_fold.reshape(-1, 1)

            fold_med_r = compute_fast_median_pearson(preds_fold, Y_te)
            held_out_tss = sorted(set(str(g) for g in cohort_groups[te_idx]))
            folds_out.append({
                "fold": int(fold_idx),
                "n_train": int(len(tr_idx)),
                "n_test": int(len(te_idx)),
                "n_held_out_tss": int(len(held_out_tss)),
                "held_out_tss": held_out_tss,
                "median_r": float(fold_med_r),
            })

    fold_rs = [f["median_r"] for f in folds_out]
    return {
        "n_unique_tss_cohort": int(n_unique_tss),
        "cohort_tss_counts": cohort_tss_counts,
        "within_tss_test": {
            "best_model": best_model_name,
            "min_patients_per_tss": 5,
            "tss_patient_counts": test_tss_counts,
            "by_tss": within_tss_by_site,
        },
        "site_disjoint_group_kfold": {
            "estimator": "RidgeCV(alphas=logspace(-1,5,25), alpha_per_target=True) + StandardScaler",
            "n_splits": int(len(folds_out)),
            "group_kfold_mean_median_r": float(np.mean(fold_rs)) if fold_rs else None,
            "group_kfold_std_median_r": float(np.std(fold_rs)) if fold_rs else None,
            "folds": folds_out,
        },
    }


def _classify_slide_modality(slide_identifier: str) -> str:
    """Classify TCGA slide modality (-TS, -BS, -DX, -MS, OTHER) from stem or filename."""
    stem = Path(str(slide_identifier)).stem.split(".")[0].upper()
    parts = stem.split("-")
    tag = parts[-1] if parts else ""
    if tag.startswith("TS") or "-TS" in stem:
        return "TS"
    if tag.startswith("BS") or "-BS" in stem:
        return "BS"
    if tag.startswith("DX") or "-DX" in stem:
        return "DX"
    if tag.startswith("MS") or "-MS" in stem:
        return "MS"
    return "OTHER"


def _normalize_objective_power(raw_val) -> Optional[str]:
    """Normalize objective_power metadata, returning None for NaN/empty/null sentinels."""
    if raw_val is None:
        return None
    if isinstance(raw_val, (float, np.floating)) and not np.isfinite(float(raw_val)):
        return None
    text = str(raw_val).strip()
    if not text or text.lower() in {"nan", "none", "null", "na", "unknown"}:
        return None
    num_text = text[:-1].strip() if text.lower().endswith("x") else text
    try:
        val = float(num_text)
        if not np.isfinite(val) or val <= 0:
            return None
        return f"{int(round(val))}x"
    except (TypeError, ValueError):
        return text


def _normalize_mpp_value(raw_val) -> Optional[float]:
    """Normalize mpp_x metadata, returning None for NaN or non-positive values."""
    if raw_val is None:
        return None
    try:
        val = float(raw_val)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(val) or val <= 0:
        return None
    return val


def infer_backbone_label(cohort_records: List[Dict], feature_dim: int) -> str:
    """Infer feature backbone label from .h5 attributes, falling back to feature_dim."""
    found_backbones: List[str] = []
    seen = set()
    for rec in cohort_records:
        h5_paths = rec.get("h5_paths") or ([rec["h5_path"]] if "h5_path" in rec else [])
        for h5_path in h5_paths:
            if not Path(h5_path).exists():
                continue
            try:
                with h5py.File(h5_path, "r") as hf:
                    raw_bb = hf.attrs.get("backbone", hf.attrs.get("model_id"))
                if raw_bb is not None:
                    bb = str(raw_bb).strip()
                    if bb and bb.lower() not in {"nan", "none", "null"} and bb not in seen:
                        seen.add(bb)
                        found_backbones.append(bb)
            except Exception:
                continue
            if found_backbones:
                break
        if found_backbones:
            break

    if found_backbones:
        label = ", ".join(found_backbones)
        return label if f"{feature_dim}D" in label else f"{label} ({feature_dim}D)"

    dim_defaults = {2048: "ResNet-50", 768: "Phikon", 512: "ResNet-18", 1024: "UNI", 1536: "Prov-GigaPath", 2560: "Virchow"}
    base_name = dim_defaults.get(int(feature_dim), "Backbone")
    return f"{base_name} ({feature_dim}D)"


def compute_slide_modality_audit(
    cohort_records: List[Dict],
    wsi_dir: Optional[Path] = None,
) -> Dict:
    """
    Audit slide preparation modalities (-TS, -BS, -DX, -MS) across matched .h5 bags
    and summarize magnification / MPP metadata when fast/cached.
    """
    modality_counts: Dict[str, int] = {"TS": 0, "BS": 0, "DX": 0, "MS": 0, "OTHER": 0}
    mag_counts: Dict[str, int] = {}
    mpp_values: List[float] = []
    seen_slides = set()
    total_slides = 0

    try:
        import openslide  # type: ignore
        has_openslide = True
    except ImportError:
        openslide = None
        has_openslide = False

    wsi_dir_exists = wsi_dir is not None and Path(wsi_dir).exists()

    for rec in cohort_records:
        h5_paths = rec.get("h5_paths") or ([rec["h5_path"]] if "h5_path" in rec else [])
        slide_stems = rec.get("slide_stems") or [Path(p).stem for p in h5_paths]
        for h5_path, stem in zip(h5_paths, slide_stems):
            key = str(h5_path)
            if key in seen_slides:
                continue
            seen_slides.add(key)
            total_slides += 1

            modality = _classify_slide_modality(stem)
            modality_counts[modality] = modality_counts.get(modality, 0) + 1

            # Check fast cached .h5 attributes first
            obj_power: Optional[str] = None
            mpp_x: Optional[float] = None
            if Path(h5_path).exists():
                try:
                    with h5py.File(h5_path, "r") as hf:
                        if "objective_power" in hf.attrs:
                            obj_power = _normalize_objective_power(hf.attrs["objective_power"])
                        if "mpp_x" in hf.attrs:
                            mpp_x = _normalize_mpp_value(hf.attrs["mpp_x"])
                except Exception:
                    pass

            if obj_power is None and has_openslide and wsi_dir_exists:
                svs_path = Path(wsi_dir) / f"{stem}.svs"
                if svs_path.exists():
                    try:
                        slide = openslide.OpenSlide(str(svs_path))
                        try:
                            raw_obj = slide.properties.get("openslide.objective-power")
                            if raw_obj is not None:
                                obj_power = _normalize_objective_power(raw_obj)
                            raw_mpp = slide.properties.get("openslide.mpp-x")
                            if raw_mpp is not None and mpp_x is None:
                                mpp_x = _normalize_mpp_value(raw_mpp)
                        finally:
                            slide.close()
                    except Exception:
                        pass

            if obj_power is not None:
                mag_counts[obj_power] = mag_counts.get(obj_power, 0) + 1
            if mpp_x is not None and np.isfinite(mpp_x):
                mpp_values.append(float(mpp_x))

    denom = max(1, total_slides)
    modality_pcts = {
        k: round(100.0 * v / denom, 2) for k, v in modality_counts.items()
    }
    mpp_summary = (
        {
            "n_slides_with_mpp": int(len(mpp_values)),
            "median_mpp_x": float(np.median(mpp_values)),
            "min_mpp_x": float(np.min(mpp_values)),
            "max_mpp_x": float(np.max(mpp_values)),
        }
        if mpp_values
        else {"n_slides_with_mpp": 0}
    )

    frozen_slides_total = int(
        modality_counts.get("TS", 0) + modality_counts.get("BS", 0) + modality_counts.get("MS", 0)
    )
    ffpe_slides_total = int(modality_counts.get("DX", 0))

    return {
        "total_slides": int(total_slides),
        "counts": modality_counts,
        "percentages": modality_pcts,
        "frozen_slides_total": frozen_slides_total,
        "ffpe_slides_total": ffpe_slides_total,
        "ms_is_frozen_middle_section": True,
        "magnification_counts": mag_counts,
        "mpp_summary": mpp_summary,
    }


def main():
    parser = argparse.ArgumentParser(description="Run Full Cohort v3 Multi-Model Benchmark")
    parser.add_argument("--features-dir", default="data/features", help="Path to features directory")
    parser.add_argument("--expression-dir", default="data/expression", help="Path to expression counts")
    parser.add_argument("--splits-dir", default="splits", help="Path to patient split definitions")
    parser.add_argument("--mappings-dir", default="data/mappings", help="Path to mapping tables")
    parser.add_argument("--wsi-dir", default="data/wsi", help="Path to .svs WSIs for magnification audit")
    parser.add_argument("--out-dir", default="results/full_cohort_v3", help="Output directory")
    parser.add_argument("--n-genes", type=int, default=1000, help="Target gene panel size")
    parser.add_argument("--max-patches", type=int, default=512, help="Max patches per patient bag")
    parser.add_argument("--epochs", type=int, default=45, help="Epochs for deep models")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size of patients")
    parser.add_argument("--lr", type=float, default=3e-4, help="AdamW learning rate")
    parser.add_argument("--weight-decay", type=float, default=1e-3, help="AdamW weight decay")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--device", default="cuda", help="Computation device (cuda, cpu)")
    parser.add_argument("--skip-rf", action="store_true", help="Skip CPU Random Forest baseline")
    parser.add_argument("--deep-only", action="store_true", help="Skip linear baselines and train deep GPU models only")
    parser.add_argument("--linear-only", action="store_true", help="Run only linear baselines and skip deep models")
    args = parser.parse_args()

    logger = setup_logging()
    set_random_seeds(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() and args.device == "cuda" else "cpu")
    logger.info(f"Target execution device: {device}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # 1. Strict Tissue-Type Matching & Multi-Slide Patient Records
    logger.info("Step 1: Building tissue-matched multi-slide patient records...")
    patient_to_record = build_patient_records(
        Path(args.mappings_dir),
        Path(args.features_dir),
        Path(args.expression_dir),
        logger,
    )
    if not patient_to_record:
        logger.error("No matched patient records found. Aborting.")
        return
    cohort_patients = sorted(patient_to_record.keys())

    # 2. Load GENCODE v36 Expression Matrix (protein_coding + IGKC)
    logger.info("Step 2: Ingesting STAR gene counts (log2(TPM+1), protein_coding + IGKC)...")
    candidate_expr_df, gene_meta = load_candidate_expression_matrix(
        patient_to_record, Path(args.expression_dir), logger
    )

    # 3. Partition Train / Val / Test & Zero-Leakage Gene Panel Selection
    logger.info("Step 3: Partitioning cohort & selecting 1,000-gene panel on train split only...")
    with open(Path(args.splits_dir) / "train_patients.json") as f:
        train_pids = set(json.load(f))
    with open(Path(args.splits_dir) / "val_patients.json") as f:
        val_pids = set(json.load(f))
    with open(Path(args.splits_dir) / "test_patients.json") as f:
        test_pids = set(json.load(f))

    target_genes, target_gene_names, target_gene_types = select_target_genes_zero_leakage(
        candidate_expr_df, gene_meta, train_pids, args.n_genes, logger
    )
    full_expr_df = candidate_expr_df.loc[target_genes]
    logger.info(f"Target expression matrix: {full_expr_df.shape[0]} genes x {full_expr_df.shape[1]} patients")

    train_records = [patient_to_record[p] for p in cohort_patients if p in train_pids and p in full_expr_df.columns]
    val_records = [patient_to_record[p] for p in cohort_patients if p in val_pids and p in full_expr_df.columns]
    test_records = [patient_to_record[p] for p in cohort_patients if p in test_pids and p in full_expr_df.columns]

    if len(val_records) == 0 and len(train_records) > 5:
        n_split = max(1, int(len(train_records) * 0.15))
        val_records = train_records[-n_split:]
        train_records = train_records[:-n_split]

    logger.info(f"Split sizes: Train={len(train_records)}, Val={len(val_records)}, Test={len(test_records)}")

    # 4. Patch-Count-Weighted Slide Mean Features & True Patch-Level Train Standardization
    logger.info("Step 4: Computing weighted slide features and true patch-level train-only scaling...")
    X_train, Y_train = compute_weighted_mean_features_and_targets(train_records, full_expr_df)
    X_val, Y_val = compute_weighted_mean_features_and_targets(val_records, full_expr_df)
    X_test, Y_test = compute_weighted_mean_features_and_targets(test_records, full_expr_df)

    feat_mean, feat_std = compute_patch_normalization_stats(train_records)
    y_train_mean = Y_train.mean(axis=0).astype(np.float32)

    feature_dim = int(X_train.shape[1])
    logger.info(f"Slide Feature Dimension: {feature_dim}D (patch-level mean/std computed on train split)")

    # Initialize or load existing test predictions container
    npz_path = out_dir / "test_predictions.npz"
    test_pred_arrays: Dict[str, np.ndarray] = {
        "patients": np.array([r["patient_barcode"] for r in test_records]),
        "slide_stems": np.array([r["primary_slide_stem"] for r in test_records]),
        "patient_all_slides": np.array([";".join(r["slide_stems"]) for r in test_records]),
        "genes": np.array(target_genes),
        "gene_names": np.array(target_gene_names),
        "gene_types": np.array(target_gene_types),
        "targets": Y_test.astype(np.float32),
    }
    if npz_path.exists() and (args.deep_only or args.linear_only):
        with np.load(npz_path, allow_pickle=False) as prev_npz:
            for k in prev_npz.files:
                if k.endswith("_preds"):
                    test_pred_arrays[k] = prev_npz[k]

    # 5. Linear Baselines (Wolfgang Huber Suite + Fair Tuned RidgeCV / ElasticNet)
    linear_results: Dict[str, Dict] = {}
    linear_json_path = out_dir / "linear_baselines_results.json"
    if args.deep_only:
        logger.info("Skipping linear baselines (--deep-only flag set).")
        if linear_json_path.exists():
            with open(linear_json_path) as f:
                linear_results = json.load(f)
    else:
        logger.info("Step 5: Running Wolfgang Huber Linear Baselines...")
        models_to_run = {
            "ridge_regression": LinearBaseline(model_type="ridge", alpha=1.0, normalize_features=True),
            "ridge_strong_regression": LinearBaseline(model_type="ridge", alpha=10.0, normalize_features=True),
            "ridge_cv_tuned": LinearBaseline(
                model_type="ridge_cv",
                alphas=np.logspace(-1, 5, 25),
                normalize_features=True,
            ),
            "elastic_net_regression": LinearBaseline(model_type="elastic_net", alpha=0.1, l1_ratio=0.5, normalize_features=True),
            "elastic_net_tuned": LinearBaseline(model_type="elastic_net", max_iter=3000, normalize_features=True),
            "random_forest": LinearBaseline(model_type="random_forest", n_estimators=100, normalize_features=True),
            "mean_predictor": MeanPredictor(),
        }
        if args.skip_rf:
            models_to_run.pop("random_forest", None)

        elastic_val_grid = [
            {"alpha": a, "l1_ratio": l1}
            for a in (0.01, 0.05, 0.1, 0.2, 0.5)
            for l1 in (0.2, 0.5)
        ]

        for name, model in models_to_run.items():
            logger.info(f"Fitting {name} across {Y_train.shape[1]} genes...")
            t0 = time.time()
            if name == "elastic_net_tuned":
                model.fit_with_validation(
                    X_train, Y_train, X_val, Y_val, param_grid=elastic_val_grid
                )
            else:
                model.fit(X_train, Y_train)
            preds_test = model.predict(X_test).astype(np.float32)
            test_pred_arrays[f"{name}_preds"] = preds_test

            df_eval = evaluate_model_predictions(
                preds_test, Y_test, target_genes, target_gene_names, target_gene_types
            )
            df_eval.to_csv(out_dir / f"{name}_gene_evaluations.csv", index=False)

            summary = summarize_eval_df(df_eval)
            summary["training_seconds"] = round(time.time() - t0, 2)
            if getattr(model, "best_params_", None) is not None:
                summary["best_params"] = model.best_params_
            if getattr(model, "best_val_score_", None) is not None:
                summary["best_val_median_r"] = float(model.best_val_score_)
            if name == "ridge_cv_tuned" and getattr(model, "multi_model", None) is not None:
                if hasattr(model.multi_model, "alpha_"):
                    alpha_arr = np.asarray(model.multi_model.alpha_, dtype=np.float64)
                    summary["best_params"] = {
                        "alpha_median": float(np.median(alpha_arr)),
                        "alpha_min": float(np.min(alpha_arr)),
                        "alpha_max": float(np.max(alpha_arr)),
                    }
            linear_results[name] = summary
            logger.info(
                f"   [{name.upper()}] Test Mean r: {summary['mean_pearson_r']:.4f} | "
                f"Median r: {summary['median_pearson_r']:.4f} | "
                f"Median rho: {summary['median_spearman_rho']:.4f} | "
                f"FDR<0.05: {summary['significant_genes_fdr05']}"
            )

        with open(linear_json_path, "w") as f:
            json.dump(linear_results, f, indent=2)

    # 6. Deep MIL, Spatial Graph & Transformer Architectures
    deep_results: Dict[str, Dict] = {}
    report_path = out_dir / "final_benchmark_report.json"
    if args.linear_only:
        logger.info("Skipping deep architectures (--linear-only flag set).")
        if report_path.exists():
            with open(report_path) as f:
                deep_results = json.load(f).get("deep_architectures", {})
    else:
        logger.info("Step 6: Building standardized multi-slide bag datasets (max_patches=%d)...", args.max_patches)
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

        deep_model_names = [
            "foundation_lora_adapter",
            "gated_attention_mil",
            "cross_modal_transformer",
            "m2ost_transformer",
            "edge_aware_transformer",
            "patch_gcn_network",
        ]

        for model_name in deep_model_names:
            set_random_seeds(args.seed)
            train_dataset.rng = np.random.default_rng(args.seed)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            model, model_config = instantiate_deep_model(model_name, feature_dim, len(target_genes))
            initialize_output_bias(model, y_train_mean)

            logger.info(f"\nTraining {model_name} on {device} (epochs={args.epochs}, batch_size={args.batch_size})...")
            trained_model, train_meta = train_deep_model(
                model,
                train_loader,
                val_loader,
                device,
                epochs=args.epochs,
                lr=args.lr,
                weight_decay=args.weight_decay,
                model_name=model_name,
            )

            # Save checkpoint with zero-leakage normalization params and gene panel metadata
            cpu_state = {k: v.detach().cpu().clone() for k, v in trained_model.state_dict().items()}
            torch.save(
                {
                    "model_state_dict": cpu_state,
                    "state_dict": cpu_state,
                    "feat_mean": torch.from_numpy(feat_mean),
                    "feat_std": torch.from_numpy(feat_std),
                    "target_genes": target_genes,
                    "gene_names": target_gene_names,
                    "gene_types": target_gene_types,
                    "model_config": model_config,
                    **train_meta,
                },
                ckpt_dir / f"{model_name}.pt",
            )

            # Test evaluation
            preds_np, targets_np = predict_loader(trained_model, test_loader, device)
            test_pred_arrays[f"{model_name}_preds"] = preds_np.astype(np.float32)

            df_eval = evaluate_model_predictions(
                preds_np, targets_np, target_genes, target_gene_names, target_gene_types
            )
            df_eval.to_csv(out_dir / f"{model_name}_gene_evaluations.csv", index=False)

            summary = summarize_eval_df(df_eval)
            summary.update(train_meta)
            deep_results[model_name] = summary

            print(
                f"   [{model_name}] Test Mean r: {summary['mean_pearson_r']:.4f} | "
                f"Median r: {summary['median_pearson_r']:.4f} | "
                f"Median rho: {summary['median_spearman_rho']:.4f} | "
                f"FDR<0.05: {summary['significant_genes_fdr05']}"
            )

            del trained_model, model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # Save test_predictions.npz
    np.savez_compressed(npz_path, **test_pred_arrays)
    logger.info(f"Saved test predictions archive to {npz_path}")

    # 7. Hospital / TSS Sensitivity Audit & Slide Modality Audit
    logger.info("Step 7: Running TSS hospital sensitivity audit and slide modality audit...")
    cohort_records = train_records + val_records + test_records
    X_all = np.vstack([X_train, X_val, X_test])
    Y_all = np.vstack([Y_train, Y_val, Y_test])
    test_preds_by_model = {
        k[:-len("_preds")]: v
        for k, v in test_pred_arrays.items()
        if k.endswith("_preds") and k != "mean_predictor_preds"
    }
    tss_hospital_audit = compute_tss_hospital_audit(
        cohort_records=cohort_records,
        X_all=X_all,
        Y_all=Y_all,
        test_records=test_records,
        test_preds_by_model=test_preds_by_model,
    )
    slide_modality_audit = compute_slide_modality_audit(
        cohort_records=cohort_records,
        wsi_dir=Path(args.wsi_dir) if args.wsi_dir else None,
    )

    # Save master benchmark report
    panel_present = [sym for sym in CURATED_BIOLOGICAL_PANEL if sym in set(target_gene_names)]
    feature_backbone_label = infer_backbone_label(cohort_records, feature_dim)
    final_report = {
        "pipeline_version": "cohort_v3",
        "n_patients_cohort": len(cohort_patients),
        "split_counts": {
            "train": len(train_records),
            "val": len(val_records),
            "test": len(test_records),
        },
        "n_slides_matched": sum(len(r["h5_paths"]) for r in patient_to_record.values()),
        "n_genes_evaluated": len(target_genes),
        "feature_backbone": feature_backbone_label,
        "feature_standardization": "train_patch_level_zscore",
        "bag_sampling_train": "stochastic_without_replacement",
        "bag_sampling_eval": "deterministic_evenly_spaced",
        "fdr_test_sidedness": "one_sided_greater_spearman_and_pearson",
        "loss_function": "HybridMSEPearsonLoss(lambda_mse=0.25, lambda_corr=0.75)",
        "tissue_matching": "strict_same_sample_type (sample_type_wsi == sample_type_rna)",
        "max_patches_per_patient": args.max_patches,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "biological_panel_matched_count": len(panel_present),
        "biological_panel_matched": panel_present,
        "tss_hospital_audit": tss_hospital_audit,
        "slide_modality_audit": slide_modality_audit,
        "linear_baselines": linear_results,
        "deep_architectures": deep_results,
    }

    with open(report_path, "w") as f:
        json.dump(final_report, f, indent=2)

    logger.info(f"Multi-Model Benchmark Complete! Saved to: {report_path}")


if __name__ == "__main__":
    main()
