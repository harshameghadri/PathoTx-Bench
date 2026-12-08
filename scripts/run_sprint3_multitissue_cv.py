#!/usr/bin/env python3
"""
Sprint 3 Multi-Tissue (TCGA-LUAD & TCGA-BRCA) 3-Backbone (ResNet-50, DINOv2, Phikon)
5-Fold Cross-Validation, Cross-Modality Transfer, 2x-View/2-Seed Ensemble Controls,
and Consistent-Model Cross-Tissue Biological Validation Pipeline.

Stages:
  - extract: Extract 768D facebook/dinov2-base patch embeddings using exact saved
             coordinates & physical MPP read_size from Phikon H5 bags.
  - cv:      5-fold TSS-balanced outer CV (nested 80/20 inner_train/inner_val early
             stopping) across 3 backbones x 2 modalities x 6 models, plus pooled OOF
             evaluation on the 5-fold train-selected gene intersection & patient-swap tests.
  - transfer_and_ensembles:
             Cross-modality Frozen <-> FFPE transfer (Zero-Shot & fold-train Target-Norm)
             and fair 50/50 2x-view & 2-seed controls (50/50 Frozen+FFPE pred average,
             concatenated Frozen+FFPE multi-slide bag with strict intra-slide slide_ids,
             and same-modality s42+s123 2-seed ensembles).
  - biology: Consistent-model 6-domain biological validation (HypothesisTester composite
             scores, 95% patient bootstrap CIs, 6-domain BH-FDR) for all 4 canonical
             models identically across COAD v4 20x + LUAD/BRCA 5-fold OOF arms.
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import h5py
import numpy as np
import pandas as pd
from scipy import stats
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))


def _configure_cache_env() -> None:
    """Default HF/Torch/Temp caches to sibling scratch dirs when present without hardcoding host paths."""
    scratch_base = PROJECT_ROOT.parent.parent
    for env_key, subdir in (
        ("HF_HOME", "hf_cache"),
        ("TORCH_HOME", "torch_cache"),
        ("TMPDIR", "tmp"),
    ):
        if env_key not in os.environ:
            candidate = scratch_base / subdir
            if candidate.is_dir():
                os.environ.setdefault(env_key, str(candidate))


def _default_data_root() -> Path:
    """Resolve default multi-tissue data root cleanly without hardcoding user-specific paths."""
    env_val = os.environ.get("PATHOTX_DATA_ROOT")
    if env_val:
        return Path(env_val)
    storage_root = Path("/storage")
    if storage_root.is_dir():
        for cand in sorted(storage_root.glob("*/pathotx_multitissue")):
            if cand.is_dir():
                return cand
    return Path("./data/multitissue")


_configure_cache_env()

from scripts.extract_wsi_features_direct import (  # noqa: E402
    read_patches_parallel,
    run_batched_inference,
)
from scripts.run_full_cohort_training import (  # noqa: E402
    CURATED_BIOLOGICAL_PANEL,
    SlideFeatureDataset,
    _normalize_mpp_value,
    collate_bag,
    evaluate_model_predictions,
    extract_tss_code,
    initialize_output_bias,
    instantiate_deep_model,
    load_candidate_expression_matrix,
    predict_loader,
    select_target_genes_zero_leakage,
    summarize_eval_df,
)
from scripts.run_multitissue_pipeline import (  # noqa: E402
    COHORT_RAW_DIRS,
    _build_aligned_cohort_records,
    _h5_is_valid,
    _make_modality_records,
    _predict_linear_cross_modality,
    _write_slide_h5_atomic,
    create_tss_stratified_splits,
    train_deep_model_early_stopping,
)
from src.hypothesis_test import BIOLOGICAL_HYPOTHESES, HypothesisTester  # noqa: E402
from src.models.foundation_models import (  # noqa: E402
    FoundationBackboneRegistry,
    load_foundation_extractor,
)
from src.models.linear_baselines import LinearBaseline  # noqa: E402
from src.stats_eval import (  # noqa: E402
    compute_calibration_metrics,
    paired_patient_bootstrap_and_swap,
    patient_bootstrap_ci,
    vectorized_pearson_r,
)
from src.utils import apply_fdr_correction, set_random_seeds  # noqa: E402

try:
    import openslide
    OPENSLIDE_AVAILABLE = True
except ImportError:
    openslide = None
    OPENSLIDE_AVAILABLE = False

DEFAULT_COHORTS = ("luad", "brca")
DEFAULT_MODALITIES = ("frozen", "ffpe")
DEFAULT_BACKBONES = ("resnet50", "dinov2", "phikon")

LINEAR_MODELS_2 = ("ridge_cv_tuned", "elastic_net_tuned")
DEEP_MODELS_4 = (
    "gated_attention_mil",
    "foundation_lora_adapter",
    "patch_gcn_network",
    "edge_aware_transformer",
)
ALL_MODELS_6 = (*LINEAR_MODELS_2, *DEEP_MODELS_4)
CANONICAL_BIOLOGY_MODELS = (
    "ridge_cv_tuned",
    "gated_attention_mil",
    "patch_gcn_network",
    "edge_aware_transformer",
)

ELASTIC_VAL_GRID = [
    {"alpha": a, "l1_ratio": l1}
    for a in (0.05, 0.1, 0.2, 0.5, 1.0)
    for l1 in (0.2, 0.5)
]
ELASTIC_SMOKE_GRID = [
    {"alpha": a, "l1_ratio": l1}
    for a in (0.1, 0.5)
    for l1 in (0.2, 0.5)
]

BACKBONE_SWAP_PAIRS = (
    ("phikon", "dinov2"),
    ("phikon", "resnet50"),
    ("dinov2", "resnet50"),
)
MODEL_VS_RIDGE_CANDIDATES = (
    "edge_aware_transformer",
    "patch_gcn_network",
    "gated_attention_mil",
    "foundation_lora_adapter",
)

FOLD_SUMMARY_METRICS = (
    "median_pearson_r",
    "mean_pearson_r",
    "median_spearman_rho",
    "mean_spearman_rho",
    "mean_r2",
    "pct_r2_gt_0",
    "median_mse",
    "median_ols_slope",
    "significant_genes_fdr05",
)


def setup_logging() -> logging.Logger:
    """Configure logger for Sprint 3 multi-tissue CV pipeline."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - [%(levelname)s] - %(message)s",
    )
    return logging.getLogger("PathoTx-Sprint3MultitissueCV")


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


def _atomic_write_torch(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def _atomic_write_joblib(path: Path, model: LinearBaseline) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    model.save(str(tmp))
    os.replace(tmp, path)


def _cleanup_gpu(device: Optional[torch.device] = None) -> None:
    """Release CUDA cache (and collect Python refs when running on GPU)."""
    if device is not None and device.type != "cuda":
        return
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _drop_last_for_singleton(n_samples: int, batch_size: int) -> bool:
    """Drop last mini-batch only if it would leave a singleton 1-sample batch."""
    return bool(n_samples > batch_size and (n_samples % batch_size == 1))


def _resolve_input_path(path: Path) -> Path:
    """Resolve input path directly or relative to PROJECT_ROOT."""
    p = Path(path)
    if p.is_absolute() or p.exists():
        return p
    alt = PROJECT_ROOT / p
    return alt if alt.exists() else p


def _update_master_summary(out_dir: Path, section: str, payload: Any) -> Dict[str, Any]:
    """Merge a stage payload into multitissue_cv_master_summary.json atomically."""
    master_path = out_dir / "multitissue_cv_master_summary.json"
    master: Dict[str, Any] = {}
    if master_path.is_file():
        try:
            master = json.loads(master_path.read_text(encoding="utf-8"))
        except Exception:
            master = {}
    master[section] = payload
    _atomic_write_json(master_path, master)
    return master


def _read_paired_manifest(manifests_dir: Path, cohort: str) -> pd.DataFrame:
    """Load cohort paired metadata CSV preserving zero-padded TSS codes."""
    key = cohort.lower()
    if key not in COHORT_RAW_DIRS:
        raise ValueError(f"Unsupported cohort '{cohort}'; expected one of {sorted(COHORT_RAW_DIRS)}")
    csv_path = _resolve_input_path(manifests_dir) / COHORT_RAW_DIRS[key]["paired_csv"]
    if not csv_path.is_file():
        raise FileNotFoundError(f"Paired manifest CSV not found: {csv_path}")
    df = pd.read_csv(csv_path, dtype={"tss_code": str})
    df["tss_code"] = [
        str(t).strip() if pd.notna(t) and str(t).strip() else extract_tss_code(p)
        for t, p in zip(df.get("tss_code", pd.Series([None] * len(df))), df["patient_barcode"])
    ]
    return df


def _select_smoke_patient_ids(
    aligned: Dict[str, Dict[str, Any]],
    max_patients: Optional[int],
) -> Dict[str, Dict[str, Any]]:
    """Deterministically restrict aligned patients when --max-patients / --smoke-test is active."""
    if max_patients is None or len(aligned) <= max_patients:
        return aligned
    keep = sorted(aligned.keys())[:max_patients]
    return {pid: aligned[pid] for pid in keep}


def _load_or_cache_expression(
    cohort: str,
    expr_dir: Path,
    aligned: Dict[str, Dict[str, Any]],
    cache_dir: Path,
    logger: logging.Logger,
    no_resume: bool = False,
) -> Tuple[pd.DataFrame, Dict[str, Dict[str, str]]]:
    """Load GENCODE protein_coding + IGKC STAR counts once and cache compressed locally."""
    patients_sorted = sorted(aligned.keys())
    npz_cache = cache_dir / f"{cohort}_candidate_expr.npz"
    meta_cache = cache_dir / f"{cohort}_gene_meta.json"

    if not no_resume and npz_cache.is_file() and meta_cache.is_file():
        try:
            with np.load(npz_cache, allow_pickle=False) as nf:
                cached_pts = [str(x) for x in nf["patients"]]
                if cached_pts == patients_sorted:
                    gids = [str(x) for x in nf["genes"]]
                    mat = nf["expr"].astype(np.float32)
                    gene_meta = json.loads(meta_cache.read_text(encoding="utf-8"))
                    expr_df = pd.DataFrame(mat, index=gids, columns=cached_pts)
                    return expr_df, gene_meta
        except Exception:
            pass

    expr_input = {p: {"rna_filename": aligned[p]["rna_filename"]} for p in patients_sorted}
    expr_df, gene_meta = load_candidate_expression_matrix(expr_input, expr_dir, logger)
    expr_df = expr_df[patients_sorted]
    _atomic_write_json(meta_cache, gene_meta)
    _atomic_write_npz(
        npz_cache,
        {
            "patients": np.asarray(patients_sorted),
            "genes": np.asarray(expr_df.index.astype(str).tolist()),
            "expr": expr_df.to_numpy(dtype=np.float32),
        },
    )
    return expr_df, gene_meta


def _preload_h5_bag_cache(records: Sequence[Dict[str, Any]]) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Read each unique HDF5 slide feature bag once into memory with finite validation."""
    cache: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for rec in records:
        h5_paths = rec.get("h5_paths") or [rec["h5_path"]]
        for h5_path in h5_paths:
            key = str(h5_path)
            if key in cache:
                continue
            with h5py.File(key, "r") as hf:
                feats = np.asarray(hf["features"][:], dtype=np.float32)
                if feats.ndim == 1:
                    feats = feats.reshape(1, -1)
                if feats.shape[0] == 0 or not np.isfinite(feats).all():
                    raise ValueError(f"Invalid or non-finite features in H5 bag: {key}")
                if "coordinates" in hf:
                    coords = np.asarray(hf["coordinates"][:], dtype=np.float32)
                elif "coords" in hf:
                    coords = np.asarray(hf["coords"][:], dtype=np.float32)
                else:
                    n_p = len(feats)
                    grid_side = int(np.ceil(np.sqrt(max(1, n_p))))
                    gx = (np.arange(n_p) % grid_side).astype(np.float32) * 512.0
                    gy = (np.arange(n_p) // grid_side).astype(np.float32) * 512.0
                    coords = np.stack([gx, gy], axis=-1)
                if len(coords) != len(feats):
                    raise ValueError(f"Coordinate length mismatch in H5 bag: {key}")
            cache[key] = (feats, coords)
    return cache


def compute_patch_norm_from_cache(
    records: Sequence[Dict[str, Any]],
    h5_cache: Dict[str, Tuple[np.ndarray, np.ndarray]],
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute exact patch-level float64 feature mean and std from preloaded H5 bags."""
    if not records:
        raise ValueError("Cannot compute patch normalization stats from empty records.")
    sum_x: Optional[np.ndarray] = None
    sum_x2: Optional[np.ndarray] = None
    total_patches = 0
    for rec in records:
        h5_paths = rec.get("h5_paths") or [rec["h5_path"]]
        for h5_path in h5_paths:
            feats, _ = h5_cache[str(h5_path)]
            f64 = np.asarray(feats, dtype=np.float64)
            if f64.shape[0] == 0:
                continue
            if sum_x is None:
                sum_x = f64.sum(axis=0, dtype=np.float64)
                sum_x2 = np.square(f64, dtype=np.float64).sum(axis=0, dtype=np.float64)
            else:
                sum_x += f64.sum(axis=0, dtype=np.float64)
                sum_x2 += np.square(f64, dtype=np.float64).sum(axis=0, dtype=np.float64)
            total_patches += int(f64.shape[0])
    if total_patches == 0 or sum_x is None or sum_x2 is None:
        raise ValueError("Zero patches found across records for normalization.")
    mean_64 = sum_x / float(total_patches)
    var_64 = np.maximum(sum_x2 / float(total_patches) - mean_64 ** 2, 0.0)
    return mean_64.astype(np.float32), np.clip(np.sqrt(var_64), 1e-6, None).astype(np.float32)


def compute_weighted_mean_from_cache(
    records: Sequence[Dict[str, Any]],
    expression_df: pd.DataFrame,
    h5_cache: Dict[str, Tuple[np.ndarray, np.ndarray]],
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute patch-count-weighted slide mean features and target vectors from cache."""
    X_list, Y_list = [], []
    for rec in records:
        pid = rec["patient_barcode"]
        h5_paths = rec.get("h5_paths") or [rec["h5_path"]]
        feat_sum: Optional[np.ndarray] = None
        total_patches = 0
        for h5_path in h5_paths:
            feats, _ = h5_cache[str(h5_path)]
            if feat_sum is None:
                feat_sum = feats.sum(axis=0, dtype=np.float64)
            else:
                feat_sum += feats.sum(axis=0, dtype=np.float64)
            total_patches += int(len(feats))
        if feat_sum is None or total_patches == 0:
            raise ValueError(f"Patient {pid} has zero patches.")
        X_list.append((feat_sum / float(total_patches)).astype(np.float32))
        Y_list.append(expression_df[pid].to_numpy(dtype=np.float32))
    return np.stack(X_list, axis=0), np.stack(Y_list, axis=0)


def build_cached_bag_dataset(
    records: List[Dict[str, Any]],
    expression_df: pd.DataFrame,
    h5_cache: Dict[str, Tuple[np.ndarray, np.ndarray]],
    max_patches: int,
    feat_mean: Optional[np.ndarray],
    feat_std: Optional[np.ndarray],
    is_train: bool,
    seed: int,
) -> SlideFeatureDataset:
    """Instantiate canonical SlideFeatureDataset backed by preloaded in-memory H5 bags."""
    ds = SlideFeatureDataset(
        records,
        expression_df,
        max_patches=max_patches,
        feat_mean=feat_mean,
        feat_std=feat_std,
        cache_in_memory=False,
        is_train=is_train,
        seed=seed,
    )
    for idx, rec in enumerate(records):
        pid = rec["patient_barcode"]
        h5_paths = rec.get("h5_paths") or [rec["h5_path"]]
        all_feats, all_coords, all_sids = [], [], []
        for s_idx, h5_path in enumerate(h5_paths):
            feats, coords = h5_cache[str(h5_path)]
            all_feats.append(feats)
            all_coords.append(coords)
            all_sids.append(np.full(len(feats), s_idx, dtype=np.int64))
        feats_raw = np.concatenate(all_feats, axis=0)
        coords_raw = np.concatenate(all_coords, axis=0)
        sids_raw = np.concatenate(all_sids, axis=0)
        expr_np = expression_df[pid].to_numpy(dtype=np.float32)
        ds._raw_cache[idx] = (feats_raw, coords_raw, sids_raw, expr_np, pid)
    ds.cache_in_memory = True
    return ds


def create_tss_balanced_kfold_splits(
    patient_tss_df: pd.DataFrame,
    n_splits: int = 5,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """
    Deterministically partition aligned patients into `n_splits` TSS-balanced outer folds
    where every patient appears in test exactly once and fold sizes differ by at most 1.
    """
    dedup = (
        patient_tss_df[["patient_barcode", "tss_code"]]
        .drop_duplicates(subset=["patient_barcode"])
        .sort_values(by=["tss_code", "patient_barcode"])
        .reset_index(drop=True)
    )
    n_total = len(dedup)
    if n_splits < 2 or n_total < n_splits:
        raise ValueError(f"Need at least n_splits={n_splits} patients, got {n_total}")

    rng = np.random.default_rng(seed)
    tss_to_pids: Dict[str, List[str]] = {}
    for tss, grp in dedup.groupby("tss_code", sort=True):
        pids = grp["patient_barcode"].astype(str).tolist()
        perm = rng.permutation(len(pids))
        tss_to_pids[str(tss)] = [pids[int(i)] for i in perm]

    fold_buckets: List[List[str]] = [[] for _ in range(n_splits)]
    for tss, pids in sorted(tss_to_pids.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        q, r = divmod(len(pids), n_splits)
        cursor = 0
        if q > 0:
            fold_order = rng.permutation(n_splits)
            for f in fold_order:
                fold_buckets[int(f)].extend(pids[cursor:cursor + q])
                cursor += q
        if r > 0:
            tie_noise = rng.random(n_splits)
            ranked_folds = sorted(range(n_splits), key=lambda f: (len(fold_buckets[f]), float(tie_noise[f])))
            for f in ranked_folds[:r]:
                fold_buckets[int(f)].append(pids[cursor])
                cursor += 1

    all_patients = sorted(dedup["patient_barcode"].astype(str).tolist())
    folds: List[Dict[str, Any]] = []
    seen_test: List[str] = []
    for f_idx in range(n_splits):
        te = sorted(fold_buckets[f_idx])
        te_set = set(te)
        tr = [p for p in all_patients if p not in te_set]
        seen_test.extend(te)
        folds.append({"fold": f_idx + 1, "train_patients": tr, "test_patients": te})

    if len(seen_test) != n_total or sorted(seen_test) != all_patients:
        raise AssertionError("K-fold partition failed completeness/disjointness invariant.")
    return folds


def create_inner_train_val_split(
    outer_train_df: pd.DataFrame,
    val_frac: float = 0.20,
    seed: int = 42,
) -> Tuple[List[str], List[str]]:
    """TSS-stratified 80/20 nested split on outer_train patients (zero outer-test leakage)."""
    splits = create_tss_stratified_splits(
        outer_train_df,
        seed=seed,
        train_frac=1.0 - val_frac,
        val_frac=val_frac,
    )
    if splits["test"]:
        raise AssertionError(f"Expected empty nested test split, got {len(splits['test'])}")
    return splits["train"], splits["val"]


# ---------------------------------------------------------------------------
# Stage 1: DINOv2-Base Extraction on Exact Phikon Patch Coordinates
# ---------------------------------------------------------------------------

def _read_phikon_coords_and_attrs(phikon_h5_path: Path) -> Dict[str, Any]:
    """Read coordinates and physical MPP/tiling attributes from an existing Phikon H5 bag."""
    with h5py.File(phikon_h5_path, "r") as hf:
        coord_key = "coordinates" if "coordinates" in hf else ("coords" if "coords" in hf else None)
        if coord_key is None:
            raise KeyError(f"Missing 'coordinates' dataset in {phikon_h5_path}")
        coords = np.asarray(hf[coord_key][:], dtype=np.int32)
        if coords.ndim != 2 or coords.shape[0] == 0 or coords.shape[1] != 2:
            raise ValueError(f"Invalid coordinates shape {coords.shape} in {phikon_h5_path}")

        tile_size = int(hf.attrs.get("tile_size", 512))
        mpp_x = _normalize_mpp_value(hf.attrs.get("mpp_x"))
        target_mpp = _normalize_mpp_value(hf.attrs.get("target_mpp"))

        raw_obj = hf.attrs.get("objective_power")
        objective_power: Optional[float] = None
        if raw_obj is not None:
            try:
                v = float(raw_obj)
                if np.isfinite(v) and v > 0:
                    objective_power = v
            except (TypeError, ValueError):
                pass

        raw_rs = hf.attrs.get("read_size")
        read_size: Optional[int] = None
        if raw_rs is not None:
            try:
                v_rs = int(raw_rs)
                if v_rs > 0:
                    read_size = v_rs
            except (TypeError, ValueError):
                pass
        if read_size is None:
            if target_mpp is not None and mpp_x is not None and mpp_x > 0:
                read_size = max(1, int(round(tile_size * float(target_mpp) / mpp_x)))
            else:
                read_size = tile_size

    return {
        "coordinates": coords,
        "tile_size": tile_size,
        "read_size": read_size,
        "mpp_x": mpp_x,
        "objective_power": objective_power,
        "target_mpp": target_mpp,
    }


def _dinov2_h5_matches_phikon(out_h5: Path, expected_dim: int, phikon_coords: np.ndarray) -> Optional[int]:
    """Verify existing DINOv2 H5 is finite, matches expected_dim, and has identical coordinates."""
    cnt = _h5_is_valid(out_h5, expected_dim=expected_dim)
    if cnt is None or cnt != len(phikon_coords):
        return None
    try:
        with h5py.File(out_h5, "r") as hf:
            ck = "coordinates" if "coordinates" in hf else "coords"
            out_coords = np.asarray(hf[ck][:], dtype=np.int32)
        if np.array_equal(out_coords, phikon_coords):
            return cnt
    except Exception:
        return None
    return None


def extract_dinov2_for_arm(
    phikon_feat_dir: Path,
    wsi_dir: Path,
    out_feat_dir: Path,
    backbone: str = "facebook/dinov2-base",
    batch_size: int = 128,
    num_workers: int = 8,
    device_str: str = "cuda",
    use_amp: bool = True,
    max_slides: Optional[int] = None,
    slide_stems: Optional[Sequence[str]] = None,
    no_resume: bool = False,
    extractor_loader: Callable[..., Any] = load_foundation_extractor,
    patch_reader: Callable[..., Tuple[List[Any], List[List[int]]]] = read_patches_parallel,
) -> Dict[str, Any]:
    """
    Extract DINOv2-base features for one (cohort, modality) arm using exact coordinates,
    read_size, and tile_size from Phikon H5 bags.
    """
    logger = setup_logging()
    device = torch.device(device_str if (device_str == "cuda" and torch.cuda.is_available()) else "cpu")
    out_feat_dir.mkdir(parents=True, exist_ok=True)

    if slide_stems is not None:
        phikon_files = [phikon_feat_dir / f"{s}.h5" for s in slide_stems if (phikon_feat_dir / f"{s}.h5").is_file()]
    else:
        phikon_files = sorted(phikon_feat_dir.glob("*.h5"))
    if max_slides is not None:
        phikon_files = phikon_files[:max_slides]
    if not phikon_files:
        raise FileNotFoundError(f"No Phikon H5 files found in {phikon_feat_dir}")

    expected_dim = FoundationBackboneRegistry.get_dimension(backbone)
    if expected_dim == 2048 and "dinov2" in backbone.lower():
        expected_dim = 768

    pending: List[Tuple[Path, Dict[str, Any]]] = []
    cached_count = 0
    patch_counts: List[int] = []
    t_start = time.time()

    for ph_h5 in phikon_files:
        meta = _read_phikon_coords_and_attrs(ph_h5)
        out_h5 = out_feat_dir / ph_h5.name
        if not no_resume:
            hit = _dinov2_h5_matches_phikon(out_h5, expected_dim, meta["coordinates"])
            if hit is not None:
                cached_count += 1
                patch_counts.append(hit)
                continue
        pending.append((ph_h5, meta))

    processed = 0
    failed: List[str] = []
    extractor = None

    if pending:
        if patch_reader is read_patches_parallel and not OPENSLIDE_AVAILABLE:
            raise RuntimeError("openslide-python is required to read .svs WSIs during extraction.")
        _configure_cache_env()

        extractor = extractor_loader(backbone, device=device)
        expected_dim = int(extractor.feature_dim)

        try:
            for idx, (ph_h5, meta) in enumerate(pending, 1):
                stem = ph_h5.stem
                wsi_file = wsi_dir / f"{stem}.svs"
                if not wsi_file.is_file():
                    raise FileNotFoundError(f"Missing WSI for Phikon H5 {stem}: {wsi_file}")

                coords_np = meta["coordinates"]
                tile_size = int(meta["tile_size"])
                read_size = int(meta["read_size"])
                coords_tuples = [(int(x), int(y)) for x, y in coords_np]
                chunk_size = max(batch_size * 4, 256)
                feat_chunks: List[np.ndarray] = []
                read_coords: List[List[int]] = []

                t0 = time.time()
                for c_start in range(0, len(coords_tuples), chunk_size):
                    chunk_xy = coords_tuples[c_start:c_start + chunk_size]
                    imgs, valid_xy = patch_reader(
                        wsi_path=wsi_file,
                        coords=chunk_xy,
                        tile_size=tile_size,
                        num_workers=num_workers,
                        filter_blur=False,
                        read_size=read_size,
                    )
                    if len(imgs) != len(chunk_xy) or len(valid_xy) != len(chunk_xy):
                        raise RuntimeError(
                            f"Patch read mismatch for {stem}: requested {len(chunk_xy)}, got {len(imgs)}."
                        )
                    chunk_feats = run_batched_inference(
                        extractor=extractor,
                        images=imgs,
                        batch_size=batch_size,
                        device=device,
                        use_amp=use_amp,
                    )
                    feat_chunks.append(chunk_feats)
                    read_coords.extend(valid_xy)

                feats_np = np.vstack(feat_chunks).astype(np.float32, copy=False)
                read_coords_np = np.asarray(read_coords, dtype=np.int32)
                if feats_np.shape != (len(coords_np), expected_dim) or not np.isfinite(feats_np).all():
                    raise RuntimeError(f"Invalid extracted DINOv2 tensor for {stem}: shape={feats_np.shape}")
                if not np.array_equal(read_coords_np, coords_np):
                    raise RuntimeError(f"Extracted coordinate drift detected for {stem}")

                _write_slide_h5_atomic(
                    out_feat_dir / f"{stem}.h5",
                    feats_np=feats_np,
                    coords_np=coords_np,
                    slide_name=stem,
                    model_id=str(getattr(extractor, "model_id", backbone)),
                    mpp_x=meta["mpp_x"],
                    objective_power=meta["objective_power"],
                    target_mpp=meta["target_mpp"],
                    tile_size=tile_size,
                    read_size=read_size,
                )
                processed += 1
                patch_counts.append(int(len(coords_np)))
                if idx == 1 or idx % 20 == 0 or idx == len(pending):
                    elapsed = time.time() - t0
                    logger.info(
                        "[DINOv2 %d/%d] %s: %d patches (%dD, read=%d->%d) in %.2fs",
                        idx, len(pending), stem, len(coords_np), expected_dim, read_size, tile_size, elapsed,
                    )
        finally:
            del extractor
            _cleanup_gpu()

    summary = {
        "phikon_feat_dir": str(phikon_feat_dir),
        "wsi_dir": str(wsi_dir),
        "out_feat_dir": str(out_feat_dir),
        "backbone": backbone,
        "feature_dim": int(expected_dim),
        "total_slides": int(len(phikon_files)),
        "newly_extracted": int(processed),
        "cached": int(cached_count),
        "failed_count": int(len(failed)),
        "failed_slides": failed,
        "median_patches": float(np.median(patch_counts)) if patch_counts else 0.0,
        "elapsed_seconds": round(time.time() - t_start, 2),
    }
    _atomic_write_json(out_feat_dir.parent / "extraction_summary.json", summary)
    return summary


def run_extract_stage(args: argparse.Namespace, out_dir: Path, logger: logging.Logger) -> Dict[str, Any]:
    """Run Stage 1 DINOv2 extraction across cohorts and modalities."""
    data_root = Path(args.data_root)
    manifests_dir = _resolve_input_path(args.manifests_dir)
    arm_summaries: Dict[str, Any] = {}

    for cohort in args.cohorts_list:
        cohort_dir = data_root / cohort
        slide_stems_by_mod: Dict[str, Optional[List[str]]] = {"frozen": None, "ffpe": None}
        if args.smoke_test and args.max_slides is None:
            paired_df = _read_paired_manifest(manifests_dir, cohort)
            aligned = _build_aligned_cohort_records(
                paired_df, cohort_dir, modalities=args.modalities_list, backbones=("resnet50", "phikon")
            )
            aligned = _select_smoke_patient_ids(aligned, args.max_patients)
            for mod in args.modalities_list:
                slide_stems_by_mod[mod] = [aligned[p]["stems_by_mod"][mod] for p in sorted(aligned)]

        for mod in args.modalities_list:
            key = f"{cohort}_{mod}"
            logger.info("=== [extract] %s ===", key)
            arm_summaries[key] = extract_dinov2_for_arm(
                phikon_feat_dir=cohort_dir / f"features_{mod}" / "phikon" / "slide_features",
                wsi_dir=cohort_dir / f"wsi_{mod}",
                out_feat_dir=cohort_dir / f"features_{mod}" / "dinov2" / "slide_features",
                backbone="facebook/dinov2-base",
                batch_size=args.extract_batch_size,
                num_workers=args.num_workers,
                device_str=args.device,
                use_amp=not args.no_amp,
                max_slides=args.max_slides,
                slide_stems=slide_stems_by_mod.get(mod),
                no_resume=args.no_resume,
            )

    _atomic_write_json(out_dir / "dinov2_extraction_summary.json", arm_summaries)
    _update_master_summary(out_dir, "extract", arm_summaries)
    return arm_summaries


# ---------------------------------------------------------------------------
# Shared Training / Evaluation / Metric / OOF Helpers
# ---------------------------------------------------------------------------

def _fast_evaluate_summary_metrics(preds: np.ndarray, targets: np.ndarray) -> Dict[str, Any]:
    """
    Fast vectorized per-fold summary matching `evaluate_model_predictions` + `compute_calibration_metrics`
    (one-sided alternative='greater' Pearson/Spearman + BH-FDR q<0.05, zero-variance -> r=0.0).
    """
    p64 = np.asarray(preds, dtype=np.float64)
    t64 = np.asarray(targets, dtype=np.float64)
    n, g = p64.shape
    calib = compute_calibration_metrics(p64, t64)

    if n < 3 or g == 0:
        return {
            "mean_pearson_r": 0.0,
            "median_pearson_r": 0.0,
            "mean_spearman_rho": 0.0,
            "median_spearman_rho": 0.0,
            "significant_genes_fdr05": 0,
            "significant_genes_pearson_fdr05": 0,
            "mean_r2": float(calib["mean_r2"]),
            "median_r2": float(calib["median_r2"]),
            "pct_r2_gt_0": float(calib["pct_r2_gt_0"]),
            "mean_mse": float(calib["mean_mse"]),
            "median_mse": float(calib["median_mse"]),
            "median_ols_slope": float(calib["median_ols_slope"]),
            "mean_ols_slope": float(calib["mean_ols_slope"]),
        }

    r = vectorized_pearson_r(p64, t64)
    valid = (
        np.all(np.isfinite(p64), axis=0)
        & np.all(np.isfinite(t64), axis=0)
        & (np.std(p64, axis=0) > 1e-6)
        & (np.std(t64, axis=0) > 1e-6)
    )
    r = np.where(valid, r, 0.0)

    rank_p = stats.rankdata(p64, axis=0)
    rank_t = stats.rankdata(t64, axis=0)
    rho = np.where(valid, vectorized_pearson_r(rank_p, rank_t), 0.0)

    def _one_sided_t_pvals(corr: np.ndarray) -> np.ndarray:
        denom = np.maximum(1e-12, 1.0 - np.square(corr))
        t_vals = corr * np.sqrt(float(n - 2) / denom)
        p_raw = stats.t.sf(t_vals, df=n - 2)
        p_out = np.where(
            ~valid,
            1.0,
            np.where(corr >= 1.0 - 1e-12, 0.0, np.where(corr <= -1.0 + 1e-12, 1.0, p_raw)),
        )
        return np.clip(np.where(np.isfinite(p_out), p_out, 1.0), 0.0, 1.0)

    p_pearson = _one_sided_t_pvals(r)
    p_spearman = _one_sided_t_pvals(rho)
    _, q_pearson = apply_fdr_correction(p_pearson)
    _, q_spearman = apply_fdr_correction(p_spearman)

    return {
        "mean_pearson_r": float(np.mean(r)),
        "median_pearson_r": float(np.median(r)),
        "mean_spearman_rho": float(np.mean(rho)),
        "median_spearman_rho": float(np.median(rho)),
        "significant_genes_fdr05": int(np.sum(q_spearman < 0.05)),
        "significant_genes_pearson_fdr05": int(np.sum(q_pearson < 0.05)),
        "mean_r2": float(calib["mean_r2"]),
        "median_r2": float(calib["median_r2"]),
        "pct_r2_gt_0": float(calib["pct_r2_gt_0"]),
        "mean_mse": float(calib["mean_mse"]),
        "median_mse": float(calib["median_mse"]),
        "median_ols_slope": float(calib["median_ols_slope"]),
        "mean_ols_slope": float(calib["mean_ols_slope"]),
    }


def _compute_full_model_metrics(
    preds: np.ndarray,
    targets: np.ndarray,
    genes: List[str],
    gene_names: List[str],
    gene_types: List[str],
) -> Tuple[Dict[str, Any], pd.DataFrame]:
    """Compute one-sided Pearson/Spearman, BH-FDR, and full calibration metrics."""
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


def _mean_std_across_folds(rows: Sequence[Dict[str, Any]], keys: Sequence[str] = FOLD_SUMMARY_METRICS) -> Dict[str, float]:
    """Compute mean and sample std (ddof=1) across folds for numeric summary keys."""
    out: Dict[str, float] = {}
    for k in keys:
        vals = np.asarray([float(r[k]) for r in rows], dtype=np.float64)
        out[f"fold_{k}_mean"] = float(np.mean(vals)) if len(vals) else 0.0
        out[f"fold_{k}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
    return out


def _fit_and_eval_fold_models(
    outer_train_recs: List[Dict[str, Any]],
    inner_train_recs: List[Dict[str, Any]],
    inner_val_recs: List[Dict[str, Any]],
    outer_test_recs: List[Dict[str, Any]],
    fold_expr_df: pd.DataFrame,
    target_genes: List[str],
    target_gene_names: List[str],
    target_gene_types: List[str],
    h5_cache: Dict[str, Tuple[np.ndarray, np.ndarray]],
    models_to_run: Sequence[str],
    max_patches: int,
    epochs: int,
    cosine_t_max: int,
    patience: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    run_seed: int,
    device: torch.device,
    elastic_grid: List[Dict[str, float]],
    label_prefix: str,
    ckpt_prefix: Optional[Path] = None,
) -> Tuple[Dict[str, np.ndarray], np.ndarray, Dict[str, Dict[str, Any]], Dict[str, Any]]:
    """
    Fit and evaluate requested linear + deep models on a single fold split with strict
    zero outer-test leakage, returning predictions, targets, metrics, and train metadata.
    """
    X_outer_tr, Y_outer_tr = compute_weighted_mean_from_cache(outer_train_recs, fold_expr_df, h5_cache)
    X_inner_tr, Y_inner_tr = compute_weighted_mean_from_cache(inner_train_recs, fold_expr_df, h5_cache)
    X_inner_va, Y_inner_va = compute_weighted_mean_from_cache(inner_val_recs, fold_expr_df, h5_cache)
    X_outer_te, Y_outer_te = compute_weighted_mean_from_cache(outer_test_recs, fold_expr_df, h5_cache)

    feat_mean, feat_std = compute_patch_norm_from_cache(inner_train_recs, h5_cache)
    y_inner_mean = Y_inner_tr.mean(axis=0).astype(np.float32)
    feature_dim = int(X_outer_tr.shape[1])
    n_genes = int(Y_outer_tr.shape[1])

    preds_by_model: Dict[str, np.ndarray] = {}
    metrics_by_model: Dict[str, Dict[str, Any]] = {}
    stats_payload: Dict[str, Any] = {
        "feat_mean": feat_mean.astype(np.float32),
        "feat_std": feat_std.astype(np.float32),
        "y_inner_mean": y_inner_mean.astype(np.float32),
    }

    for m_name in models_to_run:
        if m_name not in LINEAR_MODELS_2:
            continue
        t0 = time.time()
        if m_name == "ridge_cv_tuned":
            mdl = LinearBaseline(model_type="ridge_cv", alphas=np.logspace(-1, 5, 25), normalize_features=True)
            mdl.fit(X_outer_tr, Y_outer_tr)
            fit_split = "outer_train"
        elif m_name == "elastic_net_tuned":
            mdl = LinearBaseline(model_type="elastic_net", max_iter=1500, tol=1e-3, normalize_features=True)
            mdl.fit_with_validation(X_inner_tr, Y_inner_tr, X_inner_va, Y_inner_va, param_grid=elastic_grid)
            fit_split = "inner_train_val_tuned"
        else:
            raise ValueError(f"Unsupported linear model: {m_name}")

        preds_np = np.asarray(mdl.predict(X_outer_te), dtype=np.float32)
        if not np.isfinite(preds_np).all():
            raise RuntimeError(f"Non-finite predictions in {label_prefix}_{m_name}")
        preds_by_model[m_name] = preds_np

        m_metrics = _fast_evaluate_summary_metrics(preds_np, Y_outer_te)
        m_metrics.update(
            {
                "best_val_median_r": float(mdl.best_val_score_) if getattr(mdl, "best_val_score_", None) is not None else float("nan"),
                "best_epoch": 0,
                "stopped_epoch": 0,
                "early_stopped": False,
                "training_seconds": round(time.time() - t0, 2),
                "fit_split": fit_split,
            }
        )
        metrics_by_model[m_name] = m_metrics
        if ckpt_prefix is not None:
            _atomic_write_joblib(ckpt_prefix.parent / f"{ckpt_prefix.name}_{m_name}.joblib", mdl)

    deep_requested = [m for m in models_to_run if m in DEEP_MODELS_4]
    if deep_requested:
        inner_tr_ds = build_cached_bag_dataset(
            inner_train_recs, fold_expr_df, h5_cache, max_patches=max_patches,
            feat_mean=feat_mean, feat_std=feat_std, is_train=True, seed=run_seed,
        )
        inner_va_ds = build_cached_bag_dataset(
            inner_val_recs, fold_expr_df, h5_cache, max_patches=max_patches,
            feat_mean=feat_mean, feat_std=feat_std, is_train=False, seed=run_seed,
        )
        outer_te_ds = build_cached_bag_dataset(
            outer_test_recs, fold_expr_df, h5_cache, max_patches=max_patches,
            feat_mean=feat_mean, feat_std=feat_std, is_train=False, seed=run_seed,
        )
        va_loader = DataLoader(inner_va_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_bag)
        te_loader = DataLoader(outer_te_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_bag)

        for m_name in deep_requested:
            set_random_seeds(run_seed)
            inner_tr_ds.rng = np.random.default_rng(run_seed)
            g = torch.Generator().manual_seed(run_seed)
            tr_loader = DataLoader(
                inner_tr_ds,
                batch_size=batch_size,
                shuffle=True,
                drop_last=_drop_last_for_singleton(len(inner_tr_ds), batch_size),
                collate_fn=collate_bag,
                generator=g,
            )
            _cleanup_gpu(device)

            model, model_config = instantiate_deep_model(m_name, feature_dim=feature_dim, n_genes=n_genes)
            initialize_output_bias(model, y_inner_mean)
            trained_model, train_info = train_deep_model_early_stopping(
                model,
                tr_loader,
                va_loader,
                device,
                epochs=epochs,
                cosine_t_max=cosine_t_max,
                patience=patience,
                lr=lr,
                weight_decay=weight_decay,
                model_name=f"{label_prefix}_{m_name}",
            )
            preds_np, targets_te_deep = predict_loader(trained_model, te_loader, device)
            preds_np = np.asarray(preds_np, dtype=np.float32)
            if not np.isfinite(preds_np).all():
                raise RuntimeError(f"Non-finite deep predictions in {label_prefix}_{m_name}")
            preds_by_model[m_name] = preds_np

            m_metrics = _fast_evaluate_summary_metrics(preds_np, targets_te_deep)
            m_metrics.update(
                {
                    "best_val_median_r": float(train_info["best_val_median_r"]),
                    "best_epoch": int(train_info["best_epoch"]),
                    "stopped_epoch": int(train_info["stopped_epoch"]),
                    "early_stopped": bool(train_info["early_stopped"]),
                    "training_seconds": float(train_info["training_seconds"]),
                    "fit_split": "inner_train_early_stop_inner_val",
                }
            )
            metrics_by_model[m_name] = m_metrics

            if ckpt_prefix is not None:
                cpu_state = {k: v.detach().cpu().clone() for k, v in trained_model.state_dict().items()}
                _atomic_write_torch(
                    ckpt_prefix.parent / f"{ckpt_prefix.name}_{m_name}.pt",
                    {
                        "model_name": m_name,
                        "model_config": model_config,
                        "model_state_dict": cpu_state,
                        "feat_mean": feat_mean,
                        "feat_std": feat_std,
                    },
                )

            del trained_model, model
            _cleanup_gpu(device)

    return preds_by_model, Y_outer_te.astype(np.float32), metrics_by_model, stats_payload


def assemble_oof_predictions(
    fold_payloads: Sequence[Dict[str, Any]],
    aligned_patients: Sequence[str],
    model_names: Sequence[str],
) -> Dict[str, Any]:
    """
    Pool out-of-fold test predictions across all K folds strictly over the intersection
    of genes selected inside all K folds' training panels (zero test leakage).
    """
    if not fold_payloads:
        raise ValueError("Cannot assemble OOF predictions from empty fold_payloads.")

    gene_sets = [set(str(g) for g in fp["genes"]) for fp in fold_payloads]
    inter_set = set.intersection(*gene_sets)
    if not inter_set:
        raise RuntimeError("Zero intersecting genes across folds' train-selected panels.")

    first_genes = [str(g) for g in fold_payloads[0]["genes"]]
    first_gnames = [str(x) for x in fold_payloads[0]["gene_names"]]
    first_gtypes = [str(x) for x in fold_payloads[0]["gene_types"]]
    keep_first_idx = [i for i, g in enumerate(first_genes) if g in inter_set]

    oof_genes = [first_genes[i] for i in keep_first_idx]
    oof_gene_names = [first_gnames[i] for i in keep_first_idx]
    oof_gene_types = [first_gtypes[i] for i in keep_first_idx]

    patient_rows_targets: Dict[str, np.ndarray] = {}
    patient_rows_stem: Dict[str, str] = {}
    patient_rows_preds: Dict[str, Dict[str, np.ndarray]] = {m: {} for m in model_names}

    for fp in fold_payloads:
        fold_g = [str(g) for g in fp["genes"]]
        g_to_col = {g: idx for idx, g in enumerate(fold_g)}
        col_slice = [g_to_col[g] for g in oof_genes]

        pts = [str(p) for p in fp["patients"]]
        stems = [str(s) for s in fp.get("slide_stems", pts)]
        t_mat = np.asarray(fp["targets"], dtype=np.float32)[:, col_slice]

        for row_i, (pid, stem) in enumerate(zip(pts, stems)):
            if pid in patient_rows_targets:
                raise AssertionError(f"Duplicate patient {pid} in OOF pooling.")
            patient_rows_targets[pid] = t_mat[row_i]
            patient_rows_stem[pid] = stem

        for m_name in model_names:
            p_mat = np.asarray(fp["preds"][m_name], dtype=np.float32)[:, col_slice]
            for row_i, pid in enumerate(pts):
                patient_rows_preds[m_name][pid] = p_mat[row_i]

    ordered_patients = sorted(aligned_patients)
    if sorted(patient_rows_targets.keys()) != ordered_patients:
        raise AssertionError(
            f"OOF patients mismatch: got {len(patient_rows_targets)}, expected {len(ordered_patients)}"
        )

    oof_targets = np.stack([patient_rows_targets[p] for p in ordered_patients], axis=0).astype(np.float32)
    oof_stems = [patient_rows_stem[p] for p in ordered_patients]
    oof_preds = {
        m_name: np.stack([patient_rows_preds[m_name][p] for p in ordered_patients], axis=0).astype(np.float32)
        for m_name in model_names
    }
    curated_set = set(CURATED_BIOLOGICAL_PANEL)
    curated_present = sum(1 for sym in oof_gene_names if sym in curated_set)

    return {
        "patients": ordered_patients,
        "slide_stems": oof_stems,
        "genes": oof_genes,
        "gene_names": oof_gene_names,
        "gene_types": oof_gene_types,
        "targets": oof_targets,
        "preds": oof_preds,
        "curated_panel_count": int(curated_present),
    }


def _evaluate_oof_and_ci(
    oof_preds: np.ndarray,
    oof_targets: np.ndarray,
    oof_genes: List[str],
    oof_gene_names: List[str],
    oof_gene_types: List[str],
    n_boot: int,
    seed: int,
) -> Tuple[Dict[str, Any], pd.DataFrame]:
    """Compute OOF gene evaluation metrics, calibration metrics, and patient bootstrap 95% CIs."""
    metrics, df_eval = _compute_full_model_metrics(
        oof_preds, oof_targets, oof_genes, oof_gene_names, oof_gene_types
    )
    ci = patient_bootstrap_ci(oof_preds, oof_targets, n_boot=n_boot, seed=seed)
    out = {
        "oof_n_patients": int(ci["n_patients"]),
        "oof_n_genes": int(ci["n_genes"]),
        "oof_median_pearson_r": float(metrics["median_pearson_r"]),
        "oof_ci95_low": float(ci["ci95_low"]),
        "oof_ci95_high": float(ci["ci95_high"]),
        "oof_mean_pearson_r": float(metrics["mean_pearson_r"]),
        "oof_mean_ci95_low": float(ci["mean_ci95_low"]),
        "oof_mean_ci95_high": float(ci["mean_ci95_high"]),
        "oof_median_spearman_rho": float(metrics["median_spearman_rho"]),
        "oof_mean_spearman_rho": float(metrics["mean_spearman_rho"]),
        "oof_mean_r2": float(metrics["mean_r2"]),
        "oof_median_r2": float(metrics["median_r2"]),
        "oof_pct_r2_gt_0": float(metrics["pct_r2_gt_0"]),
        "oof_mean_mse": float(metrics["mean_mse"]),
        "oof_median_mse": float(metrics["median_mse"]),
        "oof_median_ols_slope": float(metrics["median_ols_slope"]),
        "oof_mean_ols_slope": float(metrics["mean_ols_slope"]),
        "oof_significant_genes_fdr05": int(metrics["significant_genes_fdr05"]),
        "oof_significant_genes_pearson_fdr05": int(metrics["significant_genes_pearson_fdr05"]),
    }
    return out, df_eval


# ---------------------------------------------------------------------------
# Stage 2: 5-Fold TSS-Balanced Multi-Tissue Cross-Validation
# ---------------------------------------------------------------------------

def _load_fold_npz(npz_path: Path, models_to_run: Sequence[str]) -> Dict[str, Any]:
    with np.load(npz_path, allow_pickle=False) as nf:
        return {
            "patients": [str(x) for x in nf["patients"]],
            "slide_stems": [str(x) for x in nf["slide_stems"]] if "slide_stems" in nf.files else [str(x) for x in nf["patients"]],
            "genes": [str(x) for x in nf["genes"]],
            "gene_names": [str(x) for x in nf["gene_names"]],
            "gene_types": [str(x) for x in nf["gene_types"]],
            "targets": nf["targets"].astype(np.float32),
            "preds": {m: nf[f"{m}_preds"].astype(np.float32) for m in models_to_run},
        }


def _cv_fold_cache_complete(
    preds_npz: Path,
    meta_json: Path,
    stats_npz: Path,
    ckpt_prefix: Path,
    models_to_run: Sequence[str],
) -> bool:
    if not (preds_npz.is_file() and meta_json.is_file() and stats_npz.is_file()):
        return False
    for m_name in models_to_run:
        ext = ".joblib" if m_name in LINEAR_MODELS_2 else ".pt"
        if not (ckpt_prefix.parent / f"{ckpt_prefix.name}_{m_name}{ext}").is_file():
            return False
    return True


def run_cv_stage(
    args: argparse.Namespace,
    out_dir: Path,
    device: torch.device,
    logger: logging.Logger,
) -> Dict[str, Any]:
    """Run 5-fold TSS-balanced CV across cohorts, modalities, backbones, and 6 models."""
    data_root = Path(args.data_root)
    manifests_dir = _resolve_input_path(args.manifests_dir)
    cache_dir = out_dir / "cv_cache"
    ckpt_dir = cache_dir / "checkpoints"
    oof_root = out_dir / "oof_predictions"
    cache_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    oof_root.mkdir(parents=True, exist_ok=True)

    models_to_run = list(args.models_list)
    elastic_grid = ELASTIC_SMOKE_GRID if args.smoke_test else ELASTIC_VAL_GRID

    fold_table_rows: List[Dict[str, Any]] = []
    summary_table_rows: List[Dict[str, Any]] = []
    swap_table_rows: List[Dict[str, Any]] = []
    cohort_summaries: Dict[str, Any] = {}

    for cohort in args.cohorts_list:
        cohort_dir = data_root / cohort
        paired_df = _read_paired_manifest(manifests_dir, cohort)
        aligned = _build_aligned_cohort_records(
            paired_df, cohort_dir, modalities=args.modalities_list, backbones=args.backbones_list
        )
        aligned = _select_smoke_patient_ids(aligned, args.max_patients)
        aligned_patients = sorted(aligned.keys())
        if len(aligned_patients) < args.n_folds * 3:
            raise RuntimeError(
                f"Insufficient aligned patients for {cohort}: {len(aligned_patients)} across {args.modalities_list} x {args.backbones_list}"
            )

        patient_tss_df = pd.DataFrame(
            [{"patient_barcode": p, "tss_code": aligned[p]["tss_code"]} for p in aligned_patients]
        )
        folds = create_tss_balanced_kfold_splits(patient_tss_df, n_splits=args.n_folds, seed=args.seed)

        expr_df, gene_meta = _load_or_cache_expression(
            cohort, cohort_dir / "expression", aligned, cache_dir, logger, no_resume=args.no_resume
        )

        # Precompute deterministic per-fold inner splits and outer-train gene panels
        fold_specs: Dict[int, Dict[str, Any]] = {}
        for f_spec in folds:
            f_idx = int(f_spec["fold"])
            outer_tr_pids = f_spec["train_patients"]
            outer_te_pids = f_spec["test_patients"]
            outer_tr_df = patient_tss_df[patient_tss_df["patient_barcode"].isin(outer_tr_pids)].copy()
            inner_tr_pids, inner_va_pids = create_inner_train_val_split(
                outer_tr_df, val_frac=0.20, seed=args.seed + f_idx
            )
            if not set(inner_tr_pids).isdisjoint(inner_va_pids) or not set(outer_tr_pids).isdisjoint(outer_te_pids):
                raise AssertionError(f"Fold {f_idx}: patient overlap detected!")

            target_genes, target_gene_names, target_gene_types = select_target_genes_zero_leakage(
                expr_df, gene_meta, set(outer_tr_pids), args.n_genes, logger
            )
            fold_specs[f_idx] = {
                "outer_train": outer_tr_pids,
                "inner_train": inner_tr_pids,
                "inner_val": inner_va_pids,
                "outer_test": outer_te_pids,
                "target_genes": target_genes,
                "target_gene_names": target_gene_names,
                "target_gene_types": target_gene_types,
            }

        # Store OOF per (modality, backbone)
        oof_bundles: Dict[Tuple[str, str], Dict[str, Any]] = {}

        for mod in args.modalities_list:
            for bb in args.backbones_list:
                all_recs = _make_modality_records(aligned, aligned_patients, cohort_dir, mod, bb)
                h5_cache: Optional[Dict[str, Tuple[np.ndarray, np.ndarray]]] = None
                fold_payloads: List[Dict[str, Any]] = []
                fold_rows_by_model: Dict[str, List[Dict[str, Any]]] = {m: [] for m in models_to_run}

                for f_spec in folds:
                    f_idx = int(f_spec["fold"])
                    fs = fold_specs[f_idx]
                    preds_npz = cache_dir / f"{cohort}_fold{f_idx}_{mod}_{bb}_preds.npz"
                    meta_json = cache_dir / f"{cohort}_fold{f_idx}_{mod}_{bb}_meta.json"
                    stats_npz = cache_dir / f"{cohort}_fold{f_idx}_{mod}_{bb}_stats.npz"
                    ckpt_prefix = ckpt_dir / f"{cohort}_fold{f_idx}_{mod}_{bb}"

                    if not args.no_resume and _cv_fold_cache_complete(
                        preds_npz, meta_json, stats_npz, ckpt_prefix, models_to_run
                    ):
                        logger.info("[cv] Resuming %s fold=%d %s %s", cohort.upper(), f_idx, mod, bb)
                        fp = _load_fold_npz(preds_npz, models_to_run)
                        cached_meta = json.loads(meta_json.read_text(encoding="utf-8"))
                        fold_payloads.append(fp)
                        for m_name in models_to_run:
                            row = {
                                "cohort": cohort,
                                "fold": f_idx,
                                "n_outer_train": len(fs["outer_train"]),
                                "n_inner_train": len(fs["inner_train"]),
                                "n_inner_val": len(fs["inner_val"]),
                                "n_outer_test": len(fs["outer_test"]),
                                "n_genes_fold": len(fs["target_genes"]),
                                "modality": mod,
                                "backbone": bb,
                                "model": m_name,
                                **cached_meta["models"][m_name],
                            }
                            fold_table_rows.append(row)
                            fold_rows_by_model[m_name].append(row)
                        continue

                    if h5_cache is None:
                        h5_cache = _preload_h5_bag_cache(all_recs)

                    logger.info(
                        "[cv] Training %s fold=%d/%d | mod=%s | bb=%s | Tr=%d (in_tr=%d/in_val=%d) Te=%d",
                        cohort.upper(), f_idx, args.n_folds, mod, bb,
                        len(fs["outer_train"]), len(fs["inner_train"]), len(fs["inner_val"]), len(fs["outer_test"]),
                    )
                    outer_tr_recs = _make_modality_records(aligned, fs["outer_train"], cohort_dir, mod, bb)
                    inner_tr_recs = _make_modality_records(aligned, fs["inner_train"], cohort_dir, mod, bb)
                    inner_va_recs = _make_modality_records(aligned, fs["inner_val"], cohort_dir, mod, bb)
                    outer_te_recs = _make_modality_records(aligned, fs["outer_test"], cohort_dir, mod, bb)
                    fold_expr_df = expr_df.loc[fs["target_genes"]]

                    preds_by_model, y_te_np, metrics_by_model, stats_payload = _fit_and_eval_fold_models(
                        outer_train_recs=outer_tr_recs,
                        inner_train_recs=inner_tr_recs,
                        inner_val_recs=inner_va_recs,
                        outer_test_recs=outer_te_recs,
                        fold_expr_df=fold_expr_df,
                        target_genes=fs["target_genes"],
                        target_gene_names=fs["target_gene_names"],
                        target_gene_types=fs["target_gene_types"],
                        h5_cache=h5_cache,
                        models_to_run=models_to_run,
                        max_patches=args.max_patches,
                        epochs=args.epochs,
                        cosine_t_max=args.cosine_t_max,
                        patience=args.patience,
                        batch_size=args.batch_size,
                        lr=args.lr,
                        weight_decay=args.weight_decay,
                        run_seed=args.seed + f_idx,
                        device=device,
                        elastic_grid=elastic_grid,
                        label_prefix=f"{cohort}_f{f_idx}_{mod}_{bb}",
                        ckpt_prefix=ckpt_prefix,
                    )

                    npz_dict: Dict[str, np.ndarray] = {
                        "patients": np.asarray([r["patient_barcode"] for r in outer_te_recs]),
                        "slide_stems": np.asarray([r["primary_slide_stem"] for r in outer_te_recs]),
                        "genes": np.asarray(fs["target_genes"]),
                        "gene_names": np.asarray(fs["target_gene_names"]),
                        "gene_types": np.asarray(fs["target_gene_types"]),
                        "targets": y_te_np,
                    }
                    for m_name, p_arr in preds_by_model.items():
                        npz_dict[f"{m_name}_preds"] = p_arr
                    _atomic_write_npz(preds_npz, npz_dict)
                    _atomic_write_npz(stats_npz, stats_payload)
                    _atomic_write_json(meta_json, {"fold": f_idx, "models": metrics_by_model})

                    fold_payloads.append(
                        {
                            "patients": [r["patient_barcode"] for r in outer_te_recs],
                            "slide_stems": [r["primary_slide_stem"] for r in outer_te_recs],
                            "genes": fs["target_genes"],
                            "gene_names": fs["target_gene_names"],
                            "gene_types": fs["target_gene_types"],
                            "targets": y_te_np,
                            "preds": preds_by_model,
                        }
                    )
                    for m_name in models_to_run:
                        row = {
                            "cohort": cohort,
                            "fold": f_idx,
                            "n_outer_train": len(fs["outer_train"]),
                            "n_inner_train": len(fs["inner_train"]),
                            "n_inner_val": len(fs["inner_val"]),
                            "n_outer_test": len(fs["outer_test"]),
                            "n_genes_fold": len(fs["target_genes"]),
                            "modality": mod,
                            "backbone": bb,
                            "model": m_name,
                            **metrics_by_model[m_name],
                        }
                        fold_table_rows.append(row)
                        fold_rows_by_model[m_name].append(row)

                if h5_cache is not None:
                    del h5_cache
                    gc.collect()

                # Pooled OOF evaluation over 5-fold intersection panel
                oof = assemble_oof_predictions(fold_payloads, aligned_patients, models_to_run)
                oof_arm_dir = oof_root / f"{cohort}_{mod}_{bb}"
                oof_arm_dir.mkdir(parents=True, exist_ok=True)
                oof_npz_payload: Dict[str, np.ndarray] = {
                    "patients": np.asarray(oof["patients"]),
                    "slide_stems": np.asarray(oof["slide_stems"]),
                    "genes": np.asarray(oof["genes"]),
                    "gene_names": np.asarray(oof["gene_names"]),
                    "gene_types": np.asarray(oof["gene_types"]),
                    "targets": oof["targets"],
                }

                arm_report: Dict[str, Any] = {
                    "cohort": cohort,
                    "modality": mod,
                    "backbone": bb,
                    "n_patients_oof": len(oof["patients"]),
                    "n_genes_oof_intersection": len(oof["genes"]),
                    "oof_curated_panel_count": oof["curated_panel_count"],
                    "linear_baselines": {},
                    "deep_architectures": {},
                }
                for m_name in models_to_run:
                    oof_preds_m = oof["preds"][m_name]
                    oof_npz_payload[f"{m_name}_preds"] = oof_preds_m
                    oof_stats, df_oof_eval = _evaluate_oof_and_ci(
                        oof_preds_m,
                        oof["targets"],
                        oof["genes"],
                        oof["gene_names"],
                        oof["gene_types"],
                        n_boot=args.n_boot,
                        seed=args.seed,
                    )
                    _atomic_write_csv(oof_arm_dir / f"{m_name}_gene_evaluations.csv", df_oof_eval)
                    fold_agg = _mean_std_across_folds(fold_rows_by_model[m_name])
                    row_sum = {
                        "cohort": cohort,
                        "modality": mod,
                        "backbone": bb,
                        "model": m_name,
                        "n_folds": args.n_folds,
                        "oof_curated_panel_count": oof["curated_panel_count"],
                        **fold_agg,
                        **oof_stats,
                    }
                    summary_table_rows.append(row_sum)
                    sec_key = "linear_baselines" if m_name in LINEAR_MODELS_2 else "deep_architectures"
                    arm_report[sec_key][m_name] = {
                        "median_pearson_r": oof_stats["oof_median_pearson_r"],
                        **oof_stats,
                        **fold_agg,
                    }

                _atomic_write_npz(oof_arm_dir / "test_predictions.npz", oof_npz_payload)
                _atomic_write_json(oof_arm_dir / "final_benchmark_report.json", arm_report)
                oof_bundles[(mod, bb)] = oof

        # Paired patient-swap tests on pooled OOF
        cohort_swaps: List[Dict[str, Any]] = []
        for mod in args.modalities_list:
            for bb_a, bb_b in BACKBONE_SWAP_PAIRS:
                if bb_a not in args.backbones_list or bb_b not in args.backbones_list:
                    continue
                oof_a = oof_bundles[(mod, bb_a)]
                oof_b = oof_bundles[(mod, bb_b)]
                if oof_a["patients"] != oof_b["patients"] or oof_a["genes"] != oof_b["genes"]:
                    raise AssertionError("Backbone OOF bundles must share identical patients and genes.")
                for m_name in models_to_run:
                    cmp = paired_patient_bootstrap_and_swap(
                        oof_a["preds"][m_name],
                        oof_b["preds"][m_name],
                        oof_a["targets"],
                        n_boot=args.n_boot,
                        n_perm=args.n_perm,
                        seed=args.seed,
                    )
                    cohort_swaps.append(
                        {
                            "cohort": cohort,
                            "modality": mod,
                            "comparison_type": "backbone_swap",
                            "comparison_label": f"{bb_a}_vs_{bb_b}",
                            "backbone_a": bb_a,
                            "model_a": m_name,
                            "backbone_b": bb_b,
                            "model_b": m_name,
                            **cmp,
                        }
                    )

            for bb in args.backbones_list:
                oof_b = oof_bundles[(mod, bb)]
                if "ridge_cv_tuned" not in oof_b["preds"]:
                    continue
                for m_deep in MODEL_VS_RIDGE_CANDIDATES:
                    if m_deep not in oof_b["preds"]:
                        continue
                    cmp = paired_patient_bootstrap_and_swap(
                        oof_b["preds"][m_deep],
                        oof_b["preds"]["ridge_cv_tuned"],
                        oof_b["targets"],
                        n_boot=args.n_boot,
                        n_perm=args.n_perm,
                        seed=args.seed,
                    )
                    cohort_swaps.append(
                        {
                            "cohort": cohort,
                            "modality": mod,
                            "comparison_type": "model_vs_ridge",
                            "comparison_label": f"{m_deep}_vs_ridge_cv_tuned",
                            "backbone_a": bb,
                            "model_a": m_deep,
                            "backbone_b": bb,
                            "model_b": "ridge_cv_tuned",
                            **cmp,
                        }
                    )

        # Apply BH-FDR within each (cohort, comparison_type)
        for cmp_type in ("backbone_swap", "model_vs_ridge"):
            sub_idxs = [i for i, r in enumerate(cohort_swaps) if r["comparison_type"] == cmp_type]
            if sub_idxs:
                _, q_vals = apply_fdr_correction([cohort_swaps[i]["swap_p_value"] for i in sub_idxs])
                for i, qv in zip(sub_idxs, q_vals):
                    cohort_swaps[i]["bh_q_value"] = float(qv)
        swap_table_rows.extend(cohort_swaps)

        first_oof = next(iter(oof_bundles.values()))
        cohort_summaries[cohort] = {
            "n_aligned_patients": len(aligned_patients),
            "n_folds": args.n_folds,
            "fold_test_sizes": [len(f["test_patients"]) for f in folds],
            "oof_n_genes_intersection": len(first_oof["genes"]),
            "oof_curated_panel_count": first_oof["curated_panel_count"],
        }

    _atomic_write_csv(out_dir / "multitissue_cv_fold_table.csv", pd.DataFrame(fold_table_rows))
    _atomic_write_csv(out_dir / "multitissue_cv_summary_table.csv", pd.DataFrame(summary_table_rows))
    _atomic_write_csv(out_dir / "multitissue_oof_backbone_swap_table.csv", pd.DataFrame(swap_table_rows))

    cv_payload = {
        "cohorts": cohort_summaries,
        "models": models_to_run,
        "backbones": list(args.backbones_list),
        "modalities": list(args.modalities_list),
        "n_cv_summary_rows": len(summary_table_rows),
        "n_oof_swap_rows": len(swap_table_rows),
        "cv_summary_rows": summary_table_rows,
        "oof_swap_rows": swap_table_rows,
    }
    _update_master_summary(out_dir, "cv", cv_payload)
    logger.info("Saved 5-fold CV tables and OOF summaries to %s", out_dir)
    return cv_payload


# ---------------------------------------------------------------------------
# Stage 3: Cross-Modality Transfer & Fair 50/50 2x-View / 2-Seed Controls
# ---------------------------------------------------------------------------

def _make_concat_records(
    aligned_patients: Dict[str, Dict[str, Any]],
    patient_ids: Sequence[str],
    cohort_dir: Path,
    backbone: str,
) -> List[Dict[str, Any]]:
    """Construct paired Frozen+FFPE multi-slide bag records preserving intra-slide order."""
    records: List[Dict[str, Any]] = []
    for pid in patient_ids:
        info = aligned_patients[pid]
        f_stem = info["stems_by_mod"]["frozen"]
        x_stem = info["stems_by_mod"]["ffpe"]
        f_h5 = str(cohort_dir / "features_frozen" / backbone / "slide_features" / f"{f_stem}.h5")
        x_h5 = str(cohort_dir / "features_ffpe" / backbone / "slide_features" / f"{x_stem}.h5")
        records.append(
            {
                "patient_barcode": pid,
                "tss_code": info["tss_code"],
                "rna_filename": info["rna_filename"],
                "slide_stems": [f_stem, x_stem],
                "h5_paths": [f_h5, x_h5],
                "h5_path": f_h5,
                "primary_slide_stem": f_stem,
            }
        )
    return records


def _eval_cross_modality_transfer_fold(
    src_ckpt_prefix: Path,
    tgt_ckpt_prefix: Path,
    src_stats_npz: Path,
    tgt_stats_npz: Path,
    tgt_test_recs: List[Dict[str, Any]],
    fold_expr_df: pd.DataFrame,
    tgt_h5_cache: Dict[str, Tuple[np.ndarray, np.ndarray]],
    models_to_run: Sequence[str],
    max_patches: int,
    batch_size: int,
    seed: int,
    device: torch.device,
) -> Tuple[Dict[str, Dict[str, np.ndarray]], np.ndarray]:
    """
    Evaluate source-trained models on target-modality outer-test patients under:
      - zeroshot: standardized using source fold training mean/std
      - target_norm: standardized using target fold training mean/std (never test stats)
    """
    with np.load(src_stats_npz, allow_pickle=False) as sf:
        src_mean = sf["feat_mean"].astype(np.float32)
        src_std = sf["feat_std"].astype(np.float32)
    with np.load(tgt_stats_npz, allow_pickle=False) as tf:
        tgt_mean = tf["feat_mean"].astype(np.float32)
        tgt_std = tf["feat_std"].astype(np.float32)

    X_tgt_te, Y_tgt_te = compute_weighted_mean_from_cache(tgt_test_recs, fold_expr_df, tgt_h5_cache)
    out: Dict[str, Dict[str, np.ndarray]] = {"zeroshot": {}, "target_norm": {}}

    for m_name in models_to_run:
        if m_name not in LINEAR_MODELS_2:
            continue
        src_mdl = LinearBaseline.load(str(src_ckpt_prefix.parent / f"{src_ckpt_prefix.name}_{m_name}.joblib"))
        tgt_mdl = LinearBaseline.load(str(tgt_ckpt_prefix.parent / f"{tgt_ckpt_prefix.name}_{m_name}.joblib"))
        out["zeroshot"][m_name] = _predict_linear_cross_modality(
            src_mdl, X_tgt_te, tgt_mdl.scaler, use_target_norm=False
        )
        out["target_norm"][m_name] = _predict_linear_cross_modality(
            src_mdl, X_tgt_te, tgt_mdl.scaler, use_target_norm=True
        )

    deep_requested = [m for m in models_to_run if m in DEEP_MODELS_4]
    if deep_requested:
        ds_zero = build_cached_bag_dataset(
            tgt_test_recs, fold_expr_df, tgt_h5_cache, max_patches=max_patches,
            feat_mean=src_mean, feat_std=src_std, is_train=False, seed=seed,
        )
        ds_tnorm = build_cached_bag_dataset(
            tgt_test_recs, fold_expr_df, tgt_h5_cache, max_patches=max_patches,
            feat_mean=tgt_mean, feat_std=tgt_std, is_train=False, seed=seed,
        )
        loader_zero = DataLoader(ds_zero, batch_size=batch_size, shuffle=False, collate_fn=collate_bag)
        loader_tnorm = DataLoader(ds_tnorm, batch_size=batch_size, shuffle=False, collate_fn=collate_bag)

        for m_name in deep_requested:
            ckpt = torch.load(
                src_ckpt_prefix.parent / f"{src_ckpt_prefix.name}_{m_name}.pt",
                map_location="cpu",
                weights_only=False,
            )
            cfg = ckpt["model_config"]
            kwargs = cfg.get("kwargs", cfg)
            # Re-instantiate canonical architecture via Single Source of Truth
            in_dim = int(kwargs.get("input_dim", kwargs.get("foundation_dim", kwargs.get("image_dim", X_tgt_te.shape[1]))))
            n_g = int(kwargs.get("n_genes", kwargs.get("output_dim", kwargs.get("genomic_dim", Y_tgt_te.shape[1]))))
            model, _ = instantiate_deep_model(m_name, feature_dim=in_dim, n_genes=n_g)
            model.load_state_dict(ckpt["model_state_dict"], strict=True)
            model = model.to(device).eval()

            p_zero, _ = predict_loader(model, loader_zero, device)
            p_tnorm, _ = predict_loader(model, loader_tnorm, device)
            out["zeroshot"][m_name] = np.asarray(p_zero, dtype=np.float32)
            out["target_norm"][m_name] = np.asarray(p_tnorm, dtype=np.float32)

            del model, ckpt
            _cleanup_gpu(device)

    return out, Y_tgt_te.astype(np.float32)


def run_transfer_and_ensembles_stage(
    args: argparse.Namespace,
    out_dir: Path,
    device: torch.device,
    logger: logging.Logger,
) -> Dict[str, Any]:
    """Run Stage 3 cross-modality transfer & fair 50/50 2x-view / 2-seed ensemble controls."""
    data_root = Path(args.data_root)
    manifests_dir = _resolve_input_path(args.manifests_dir)
    cv_cache_dir = out_dir / "cv_cache"
    cv_ckpt_dir = cv_cache_dir / "checkpoints"
    te_cache_dir = out_dir / "transfer_ensembles_cache"
    te_cache_dir.mkdir(parents=True, exist_ok=True)

    models_to_run = list(args.models_list)
    elastic_grid = ELASTIC_SMOKE_GRID if args.smoke_test else ELASTIC_VAL_GRID
    second_seed = 123

    transfer_rows: List[Dict[str, Any]] = []
    ensemble_rows: List[Dict[str, Any]] = []

    for cohort in args.cohorts_list:
        cohort_dir = data_root / cohort
        paired_df = _read_paired_manifest(manifests_dir, cohort)
        aligned = _build_aligned_cohort_records(
            paired_df, cohort_dir, modalities=args.modalities_list, backbones=args.backbones_list
        )
        aligned = _select_smoke_patient_ids(aligned, args.max_patients)
        aligned_patients = sorted(aligned.keys())

        patient_tss_df = pd.DataFrame(
            [{"patient_barcode": p, "tss_code": aligned[p]["tss_code"]} for p in aligned_patients]
        )
        folds = create_tss_balanced_kfold_splits(patient_tss_df, n_splits=args.n_folds, seed=args.seed)
        expr_df, gene_meta = _load_or_cache_expression(
            cohort, cohort_dir / "expression", aligned, cv_cache_dir, logger, no_resume=args.no_resume
        )

        fold_specs: Dict[int, Dict[str, Any]] = {}
        for f_spec in folds:
            f_idx = int(f_spec["fold"])
            outer_tr_pids = f_spec["train_patients"]
            outer_te_pids = f_spec["test_patients"]
            outer_tr_df = patient_tss_df[patient_tss_df["patient_barcode"].isin(outer_tr_pids)].copy()
            inner_tr_pids, inner_va_pids = create_inner_train_val_split(
                outer_tr_df, val_frac=0.20, seed=args.seed + f_idx
            )
            target_genes, target_gene_names, target_gene_types = select_target_genes_zero_leakage(
                expr_df, gene_meta, set(outer_tr_pids), args.n_genes, logger
            )
            fold_specs[f_idx] = {
                "outer_train": outer_tr_pids,
                "inner_train": inner_tr_pids,
                "inner_val": inner_va_pids,
                "outer_test": outer_te_pids,
                "target_genes": target_genes,
                "target_gene_names": target_gene_names,
                "target_gene_types": target_gene_types,
            }

        for bb in args.backbones_list:
            # Verify cv cache exists for both modalities across all folds
            for mod in ("frozen", "ffpe"):
                for f_spec in folds:
                    f_idx = int(f_spec["fold"])
                    p_npz = cv_cache_dir / f"{cohort}_fold{f_idx}_{mod}_{bb}_preds.npz"
                    if not p_npz.is_file():
                        raise FileNotFoundError(
                            f"Missing CV fold cache {p_npz}. Run --stage cv before --stage transfer_and_ensembles."
                        )

            h5_caches: Optional[Dict[str, Dict[str, Tuple[np.ndarray, np.ndarray]]]] = None

            def _ensure_h5_caches() -> Dict[str, Dict[str, Tuple[np.ndarray, np.ndarray]]]:
                nonlocal h5_caches
                if h5_caches is None:
                    f_recs = _make_modality_records(aligned, aligned_patients, cohort_dir, "frozen", bb)
                    x_recs = _make_modality_records(aligned, aligned_patients, cohort_dir, "ffpe", bb)
                    h5_caches = {
                        "frozen": _preload_h5_bag_cache(f_recs),
                        "ffpe": _preload_h5_bag_cache(x_recs),
                    }
                return h5_caches

            # Collect CV baseline fold payloads (seed=42)
            cv_fold_payloads: Dict[str, List[Dict[str, Any]]] = {"frozen": [], "ffpe": []}
            for mod in ("frozen", "ffpe"):
                for f_spec in folds:
                    f_idx = int(f_spec["fold"])
                    fp = _load_fold_npz(cv_cache_dir / f"{cohort}_fold{f_idx}_{mod}_{bb}_preds.npz", models_to_run)
                    cv_fold_payloads[mod].append(fp)

            cv_oof = {
                mod: assemble_oof_predictions(cv_fold_payloads[mod], aligned_patients, models_to_run)
                for mod in ("frozen", "ffpe")
            }

            # --- Part A: Cross-Modality Transfer (Frozen <-> FFPE) ---
            for src_mod, tgt_mod in (("frozen", "ffpe"), ("ffpe", "frozen")):
                direction = f"{src_mod}_to_{tgt_mod}"
                transfer_fold_payloads: Dict[str, List[Dict[str, Any]]] = {"zeroshot": [], "target_norm": []}
                transfer_fold_rows: Dict[Tuple[str, str], List[Dict[str, Any]]] = {
                    (reg, m): [] for reg in ("zeroshot", "target_norm") for m in models_to_run
                }

                for f_spec in folds:
                    f_idx = int(f_spec["fold"])
                    fs = fold_specs[f_idx]
                    tr_cache_npz = te_cache_dir / f"{cohort}_fold{f_idx}_{bb}_{direction}.npz"

                    if not args.no_resume and tr_cache_npz.is_file():
                        with np.load(tr_cache_npz, allow_pickle=False) as nf:
                            pts = [str(x) for x in nf["patients"]]
                            stems = [str(x) for x in nf["slide_stems"]]
                            gids = [str(x) for x in nf["genes"]]
                            gnames = [str(x) for x in nf["gene_names"]]
                            gtypes = [str(x) for x in nf["gene_types"]]
                            y_te = nf["targets"].astype(np.float32)
                            reg_preds = {
                                reg: {m: nf[f"{reg}__{m}_preds"].astype(np.float32) for m in models_to_run}
                                for reg in ("zeroshot", "target_norm")
                            }
                    else:
                        caches = _ensure_h5_caches()
                        tgt_te_recs = _make_modality_records(aligned, fs["outer_test"], cohort_dir, tgt_mod, bb)
                        fold_expr_df = expr_df.loc[fs["target_genes"]]
                        reg_preds, y_te = _eval_cross_modality_transfer_fold(
                            src_ckpt_prefix=cv_ckpt_dir / f"{cohort}_fold{f_idx}_{src_mod}_{bb}",
                            tgt_ckpt_prefix=cv_ckpt_dir / f"{cohort}_fold{f_idx}_{tgt_mod}_{bb}",
                            src_stats_npz=cv_cache_dir / f"{cohort}_fold{f_idx}_{src_mod}_{bb}_stats.npz",
                            tgt_stats_npz=cv_cache_dir / f"{cohort}_fold{f_idx}_{tgt_mod}_{bb}_stats.npz",
                            tgt_test_recs=tgt_te_recs,
                            fold_expr_df=fold_expr_df,
                            tgt_h5_cache=caches[tgt_mod],
                            models_to_run=models_to_run,
                            max_patches=args.max_patches,
                            batch_size=args.batch_size,
                            seed=args.seed + f_idx,
                            device=device,
                        )
                        pts = [r["patient_barcode"] for r in tgt_te_recs]
                        stems = [r["primary_slide_stem"] for r in tgt_te_recs]
                        gids = fs["target_genes"]
                        gnames = fs["target_gene_names"]
                        gtypes = fs["target_gene_types"]
                        save_npz: Dict[str, np.ndarray] = {
                            "patients": np.asarray(pts),
                            "slide_stems": np.asarray(stems),
                            "genes": np.asarray(gids),
                            "gene_names": np.asarray(gnames),
                            "gene_types": np.asarray(gtypes),
                            "targets": y_te,
                        }
                        for reg in ("zeroshot", "target_norm"):
                            for m_name in models_to_run:
                                save_npz[f"{reg}__{m_name}_preds"] = reg_preds[reg][m_name]
                        _atomic_write_npz(tr_cache_npz, save_npz)

                    for reg in ("zeroshot", "target_norm"):
                        transfer_fold_payloads[reg].append(
                            {
                                "patients": pts,
                                "slide_stems": stems,
                                "genes": gids,
                                "gene_names": gnames,
                                "gene_types": gtypes,
                                "targets": y_te,
                                "preds": reg_preds[reg],
                            }
                        )
                        for m_name in models_to_run:
                            f_met = _fast_evaluate_summary_metrics(reg_preds[reg][m_name], y_te)
                            transfer_fold_rows[(reg, m_name)].append(f_met)

                oof_zero = assemble_oof_predictions(transfer_fold_payloads["zeroshot"], aligned_patients, models_to_run)
                oof_tnorm = assemble_oof_predictions(transfer_fold_payloads["target_norm"], aligned_patients, models_to_run)
                oof_tgt_indomain = cv_oof[tgt_mod]

                for reg, oof_reg in (("zeroshot", oof_zero), ("target_norm", oof_tnorm)):
                    for m_name in models_to_run:
                        oof_stats, _ = _evaluate_oof_and_ci(
                            oof_reg["preds"][m_name],
                            oof_reg["targets"],
                            oof_reg["genes"],
                            oof_reg["gene_names"],
                            oof_reg["gene_types"],
                            n_boot=args.n_boot,
                            seed=args.seed,
                        )
                        fold_agg = _mean_std_across_folds(transfer_fold_rows[(reg, m_name)])
                        vs_tgt = paired_patient_bootstrap_and_swap(
                            oof_reg["preds"][m_name],
                            oof_tgt_indomain["preds"][m_name],
                            oof_reg["targets"],
                            n_boot=args.n_boot,
                            n_perm=args.n_perm,
                            seed=args.seed,
                        )
                        vs_zero = (
                            paired_patient_bootstrap_and_swap(
                                oof_tnorm["preds"][m_name],
                                oof_zero["preds"][m_name],
                                oof_tnorm["targets"],
                                n_boot=args.n_boot,
                                n_perm=args.n_perm,
                                seed=args.seed,
                            )
                            if reg == "target_norm"
                            else None
                        )
                        transfer_rows.append(
                            {
                                "cohort": cohort,
                                "backbone": bb,
                                "direction": direction,
                                "source_modality": src_mod,
                                "target_modality": tgt_mod,
                                "regime": reg,
                                "model": m_name,
                                **fold_agg,
                                **oof_stats,
                                "target_in_domain_oof_median_r": float(vs_tgt["median_r_b"]),
                                "delta_vs_target_in_domain": float(vs_tgt["delta_median_r"]),
                                "vs_target_ci95_low": float(vs_tgt["ci95_low"]),
                                "vs_target_ci95_high": float(vs_tgt["ci95_high"]),
                                "vs_target_swap_p": float(vs_tgt["swap_p_value"]),
                                "delta_target_norm_minus_zeroshot": float(vs_zero["delta_median_r"]) if vs_zero else 0.0,
                                "tnorm_vs_zero_ci95_low": float(vs_zero["ci95_low"]) if vs_zero else 0.0,
                                "tnorm_vs_zero_ci95_high": float(vs_zero["ci95_high"]) if vs_zero else 0.0,
                                "tnorm_vs_zero_swap_p": float(vs_zero["swap_p_value"]) if vs_zero else 1.0,
                            }
                        )

            # --- Part B: Fair 50/50 2x-View & 2-Seed Ensemble Controls ---
            ctrl_names = (
                "frozen_s42",
                "ffpe_s42",
                "frozen_s123",
                "ffpe_s123",
                "frozen_2seed_s42_s123",
                "ffpe_2seed_s42_s123",
                "pred_avg_frozen_ffpe",
                "concat_frozen_ffpe_bag",
            )
            ctrl_fold_payloads: Dict[str, List[Dict[str, Any]]] = {c: [] for c in ctrl_names}
            ctrl_fold_rows: Dict[Tuple[str, str], List[Dict[str, Any]]] = {
                (c, m): [] for c in ctrl_names for m in models_to_run
            }

            for fold_idx_0, f_spec in enumerate(folds):
                f_idx = int(f_spec["fold"])
                fs = fold_specs[f_idx]
                fp_f42 = cv_fold_payloads["frozen"][fold_idx_0]
                fp_x42 = cv_fold_payloads["ffpe"][fold_idx_0]
                if fp_f42["patients"] != fp_x42["patients"] or fp_f42["genes"] != fp_x42["genes"]:
                    raise AssertionError("Frozen and FFPE CV folds must align identically.")

                pts = fp_f42["patients"]
                gids = fp_f42["genes"]
                gnames = fp_f42["gene_names"]
                gtypes = fp_f42["gene_types"]
                y_te = fp_f42["targets"]

                # 1. Single-modality seed=123 deep training (linear models are deterministic)
                fp_s123: Dict[str, Dict[str, Any]] = {}
                for mod in ("frozen", "ffpe"):
                    s123_npz = te_cache_dir / f"{cohort}_fold{f_idx}_{mod}_{bb}_seed{second_seed}.npz"
                    if not args.no_resume and s123_npz.is_file():
                        fp_s123[mod] = _load_fold_npz(s123_npz, models_to_run)
                    else:
                        caches = _ensure_h5_caches()
                        deep_only = [m for m in models_to_run if m in DEEP_MODELS_4]
                        preds_s123: Dict[str, np.ndarray] = {}
                        for m_lin in models_to_run:
                            if m_lin in LINEAR_MODELS_2:
                                preds_s123[m_lin] = (fp_f42 if mod == "frozen" else fp_x42)["preds"][m_lin]
                        if deep_only:
                            logger.info(
                                "[ensemble s123] %s fold=%d/%d | mod=%s | bb=%s",
                                cohort.upper(), f_idx, args.n_folds, mod, bb,
                            )
                            preds_deep, _, _, _ = _fit_and_eval_fold_models(
                                outer_train_recs=_make_modality_records(aligned, fs["outer_train"], cohort_dir, mod, bb),
                                inner_train_recs=_make_modality_records(aligned, fs["inner_train"], cohort_dir, mod, bb),
                                inner_val_recs=_make_modality_records(aligned, fs["inner_val"], cohort_dir, mod, bb),
                                outer_test_recs=_make_modality_records(aligned, fs["outer_test"], cohort_dir, mod, bb),
                                fold_expr_df=expr_df.loc[fs["target_genes"]],
                                target_genes=fs["target_genes"],
                                target_gene_names=fs["target_gene_names"],
                                target_gene_types=fs["target_gene_types"],
                                h5_cache=caches[mod],
                                models_to_run=deep_only,
                                max_patches=args.max_patches,
                                epochs=args.epochs,
                                cosine_t_max=args.cosine_t_max,
                                patience=args.patience,
                                batch_size=args.batch_size,
                                lr=args.lr,
                                weight_decay=args.weight_decay,
                                run_seed=second_seed + f_idx,
                                device=device,
                                elastic_grid=elastic_grid,
                                label_prefix=f"{cohort}_f{f_idx}_{mod}_{bb}_s{second_seed}",
                                ckpt_prefix=None,
                            )
                            preds_s123.update(preds_deep)
                        save_s123: Dict[str, np.ndarray] = {
                            "patients": np.asarray(pts),
                            "slide_stems": np.asarray((fp_f42 if mod == "frozen" else fp_x42)["slide_stems"]),
                            "genes": np.asarray(gids),
                            "gene_names": np.asarray(gnames),
                            "gene_types": np.asarray(gtypes),
                            "targets": y_te,
                        }
                        for m_name in models_to_run:
                            save_s123[f"{m_name}_preds"] = preds_s123[m_name]
                        _atomic_write_npz(s123_npz, save_s123)
                        fp_s123[mod] = {
                            "patients": pts,
                            "slide_stems": (fp_f42 if mod == "frozen" else fp_x42)["slide_stems"],
                            "genes": gids,
                            "gene_names": gnames,
                            "gene_types": gtypes,
                            "targets": y_te,
                            "preds": preds_s123,
                        }

                # 2. Concatenated Frozen+FFPE multi-slide bag (strict intra-slide slide_ids)
                concat_npz = te_cache_dir / f"{cohort}_fold{f_idx}_{bb}_concat_frozen_ffpe.npz"
                if not args.no_resume and concat_npz.is_file():
                    fp_concat = _load_fold_npz(concat_npz, models_to_run)
                else:
                    caches = _ensure_h5_caches()
                    merged_cache = {**caches["frozen"], **caches["ffpe"]}
                    logger.info(
                        "[ensemble concat] %s fold=%d/%d | bb=%s",
                        cohort.upper(), f_idx, args.n_folds, bb,
                    )
                    concat_outer_tr = _make_concat_records(aligned, fs["outer_train"], cohort_dir, bb)
                    concat_inner_tr = _make_concat_records(aligned, fs["inner_train"], cohort_dir, bb)
                    concat_inner_va = _make_concat_records(aligned, fs["inner_val"], cohort_dir, bb)
                    concat_outer_te = _make_concat_records(aligned, fs["outer_test"], cohort_dir, bb)
                    preds_concat, y_concat, _, _ = _fit_and_eval_fold_models(
                        outer_train_recs=concat_outer_tr,
                        inner_train_recs=concat_inner_tr,
                        inner_val_recs=concat_inner_va,
                        outer_test_recs=concat_outer_te,
                        fold_expr_df=expr_df.loc[fs["target_genes"]],
                        target_genes=fs["target_genes"],
                        target_gene_names=fs["target_gene_names"],
                        target_gene_types=fs["target_gene_types"],
                        h5_cache=merged_cache,
                        models_to_run=models_to_run,
                        max_patches=args.max_patches,
                        epochs=args.epochs,
                        cosine_t_max=args.cosine_t_max,
                        patience=args.patience,
                        batch_size=args.batch_size,
                        lr=args.lr,
                        weight_decay=args.weight_decay,
                        run_seed=args.seed + f_idx,
                        device=device,
                        elastic_grid=elastic_grid,
                        label_prefix=f"{cohort}_f{f_idx}_{bb}_concat",
                        ckpt_prefix=None,
                    )
                    save_concat: Dict[str, np.ndarray] = {
                        "patients": np.asarray(pts),
                        "slide_stems": np.asarray([";".join(r["slide_stems"]) for r in concat_outer_te]),
                        "genes": np.asarray(gids),
                        "gene_names": np.asarray(gnames),
                        "gene_types": np.asarray(gtypes),
                        "targets": y_concat,
                    }
                    for m_name in models_to_run:
                        save_concat[f"{m_name}_preds"] = preds_concat[m_name]
                    _atomic_write_npz(concat_npz, save_concat)
                    fp_concat = {
                        "patients": pts,
                        "slide_stems": [";".join(r["slide_stems"]) for r in concat_outer_te],
                        "genes": gids,
                        "gene_names": gnames,
                        "gene_types": gtypes,
                        "targets": y_concat,
                        "preds": preds_concat,
                    }

                # Build all 8 control fold payloads cleanly
                fold_arm_preds: Dict[str, Dict[str, np.ndarray]] = {
                    "frozen_s42": fp_f42["preds"],
                    "ffpe_s42": fp_x42["preds"],
                    "frozen_s123": fp_s123["frozen"]["preds"],
                    "ffpe_s123": fp_s123["ffpe"]["preds"],
                    "frozen_2seed_s42_s123": {
                        m: 0.5 * (fp_f42["preds"][m] + fp_s123["frozen"]["preds"][m]) for m in models_to_run
                    },
                    "ffpe_2seed_s42_s123": {
                        m: 0.5 * (fp_x42["preds"][m] + fp_s123["ffpe"]["preds"][m]) for m in models_to_run
                    },
                    "pred_avg_frozen_ffpe": {
                        m: 0.5 * (fp_f42["preds"][m] + fp_x42["preds"][m]) for m in models_to_run
                    },
                    "concat_frozen_ffpe_bag": fp_concat["preds"],
                }
                for c_name in ctrl_names:
                    ctrl_fold_payloads[c_name].append(
                        {
                            "patients": pts,
                            "slide_stems": fp_f42["slide_stems"],
                            "genes": gids,
                            "gene_names": gnames,
                            "gene_types": gtypes,
                            "targets": y_te,
                            "preds": fold_arm_preds[c_name],
                        }
                    )
                    for m_name in models_to_run:
                        f_met = _fast_evaluate_summary_metrics(fold_arm_preds[c_name][m_name], y_te)
                        ctrl_fold_rows[(c_name, m_name)].append(f_met)

            if h5_caches is not None:
                del h5_caches
                gc.collect()

            ctrl_oofs = {
                c_name: assemble_oof_predictions(ctrl_fold_payloads[c_name], aligned_patients, models_to_run)
                for c_name in ctrl_names
            }
            for m_name in models_to_run:
                oof_targets_ref = ctrl_oofs["frozen_s42"]["targets"]
                med_f42 = float(
                    _evaluate_oof_and_ci(
                        ctrl_oofs["frozen_s42"]["preds"][m_name], oof_targets_ref,
                        ctrl_oofs["frozen_s42"]["genes"], ctrl_oofs["frozen_s42"]["gene_names"],
                        ctrl_oofs["frozen_s42"]["gene_types"], n_boot=args.n_boot, seed=args.seed,
                    )[0]["oof_median_pearson_r"]
                )
                med_x42 = float(
                    _evaluate_oof_and_ci(
                        ctrl_oofs["ffpe_s42"]["preds"][m_name], oof_targets_ref,
                        ctrl_oofs["ffpe_s42"]["genes"], ctrl_oofs["ffpe_s42"]["gene_names"],
                        ctrl_oofs["ffpe_s42"]["gene_types"], n_boot=args.n_boot, seed=args.seed,
                    )[0]["oof_median_pearson_r"]
                )
                best_single_arm = "frozen_s42" if med_f42 >= med_x42 else "ffpe_s42"

                med_f2 = float(
                    _evaluate_oof_and_ci(
                        ctrl_oofs["frozen_2seed_s42_s123"]["preds"][m_name], oof_targets_ref,
                        ctrl_oofs["frozen_s42"]["genes"], ctrl_oofs["frozen_s42"]["gene_names"],
                        ctrl_oofs["frozen_s42"]["gene_types"], n_boot=args.n_boot, seed=args.seed,
                    )[0]["oof_median_pearson_r"]
                )
                med_x2 = float(
                    _evaluate_oof_and_ci(
                        ctrl_oofs["ffpe_2seed_s42_s123"]["preds"][m_name], oof_targets_ref,
                        ctrl_oofs["ffpe_s42"]["genes"], ctrl_oofs["ffpe_s42"]["gene_names"],
                        ctrl_oofs["ffpe_s42"]["gene_types"], n_boot=args.n_boot, seed=args.seed,
                    )[0]["oof_median_pearson_r"]
                )
                best_2seed_arm = "frozen_2seed_s42_s123" if med_f2 >= med_x2 else "ffpe_2seed_s42_s123"

                for c_name in ctrl_names:
                    oof_c = ctrl_oofs[c_name]
                    oof_stats, _ = _evaluate_oof_and_ci(
                        oof_c["preds"][m_name],
                        oof_c["targets"],
                        oof_c["genes"],
                        oof_c["gene_names"],
                        oof_c["gene_types"],
                        n_boot=args.n_boot,
                        seed=args.seed,
                    )
                    fold_agg = _mean_std_across_folds(ctrl_fold_rows[(c_name, m_name)])
                    vs_single = paired_patient_bootstrap_and_swap(
                        oof_c["preds"][m_name],
                        ctrl_oofs[best_single_arm]["preds"][m_name],
                        oof_targets_ref,
                        n_boot=args.n_boot,
                        n_perm=args.n_perm,
                        seed=args.seed,
                    )
                    vs_2seed = paired_patient_bootstrap_and_swap(
                        oof_c["preds"][m_name],
                        ctrl_oofs[best_2seed_arm]["preds"][m_name],
                        oof_targets_ref,
                        n_boot=args.n_boot,
                        n_perm=args.n_perm,
                        seed=args.seed,
                    )
                    vs_pred_avg = paired_patient_bootstrap_and_swap(
                        oof_c["preds"][m_name],
                        ctrl_oofs["pred_avg_frozen_ffpe"]["preds"][m_name],
                        oof_targets_ref,
                        n_boot=args.n_boot,
                        n_perm=args.n_perm,
                        seed=args.seed,
                    )
                    ensemble_rows.append(
                        {
                            "cohort": cohort,
                            "backbone": bb,
                            "control_arm": c_name,
                            "model": m_name,
                            **fold_agg,
                            **oof_stats,
                            "best_single_arm": best_single_arm,
                            "delta_vs_best_single": float(vs_single["delta_median_r"]),
                            "vs_best_single_ci95_low": float(vs_single["ci95_low"]),
                            "vs_best_single_ci95_high": float(vs_single["ci95_high"]),
                            "vs_best_single_swap_p": float(vs_single["swap_p_value"]),
                            "best_2seed_arm": best_2seed_arm,
                            "delta_vs_best_2seed": float(vs_2seed["delta_median_r"]),
                            "vs_best_2seed_ci95_low": float(vs_2seed["ci95_low"]),
                            "vs_best_2seed_ci95_high": float(vs_2seed["ci95_high"]),
                            "vs_best_2seed_swap_p": float(vs_2seed["swap_p_value"]),
                            "delta_vs_pred_avg": float(vs_pred_avg["delta_median_r"]),
                            "vs_pred_avg_swap_p": float(vs_pred_avg["swap_p_value"]),
                        }
                    )

    _atomic_write_csv(out_dir / "multitissue_transfer_table.csv", pd.DataFrame(transfer_rows))
    _atomic_write_csv(out_dir / "multitissue_ensemble_controls_table.csv", pd.DataFrame(ensemble_rows))

    payload = {
        "n_transfer_rows": len(transfer_rows),
        "n_ensemble_control_rows": len(ensemble_rows),
        "transfer_rows": transfer_rows,
        "ensemble_control_rows": ensemble_rows,
    }
    _update_master_summary(out_dir, "transfer_and_ensembles", payload)
    logger.info("Saved cross-modality transfer & ensemble control tables to %s", out_dir)
    return payload


# ---------------------------------------------------------------------------
# Stage 4: Consistent-Model Cross-Tissue 6-Domain Biological Validation
# ---------------------------------------------------------------------------

def _compute_domain_composite_arrays(
    targets: np.ndarray,
    preds: np.ndarray,
    gene_indices: Sequence[int],
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute patient-level z-scored domain composite arrays matching HypothesisTester."""
    unique_indices = list(dict.fromkeys(int(i) for i in gene_indices))
    if not unique_indices:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)

    t_sub = np.asarray(targets[:, unique_indices], dtype=np.float64)
    p_sub = np.asarray(preds[:, unique_indices], dtype=np.float64)

    def _zscore_cols(mat: np.ndarray) -> np.ndarray:
        out = np.full_like(mat, np.nan, dtype=np.float64)
        for col in range(mat.shape[1]):
            vals = mat[:, col]
            fin = np.isfinite(vals)
            if not np.any(fin):
                continue
            clean = vals[fin]
            mu = float(np.mean(clean))
            sd = float(np.std(clean))
            out[fin, col] = (clean - mu) / sd if sd > 1e-8 else 0.0
        return out

    zt = _zscore_cols(t_sub)
    zp = _zscore_cols(p_sub)
    valid_t = np.any(np.isfinite(zt), axis=1)
    valid_p = np.any(np.isfinite(zp), axis=1)
    zt_dom = np.full(t_sub.shape[0], np.nan, dtype=np.float64)
    zp_dom = np.full(p_sub.shape[0], np.nan, dtype=np.float64)
    if np.any(valid_t):
        zt_dom[valid_t] = np.nanmean(zt[valid_t], axis=1)
    if np.any(valid_p):
        zp_dom[valid_p] = np.nanmean(zp[valid_p], axis=1)
    mask = np.isfinite(zt_dom) & np.isfinite(zp_dom)
    return zt_dom[mask], zp_dom[mask]


def run_biology_stage(
    args: argparse.Namespace,
    out_dir: Path,
    logger: logging.Logger,
) -> Dict[str, Any]:
    """
    Evaluate all 4 canonical models identically across COAD v4 20x and all LUAD/BRCA
    5-fold OOF arms (zero post-hoc model switching) over all 6 biological domains.
    """
    arms: List[Dict[str, Any]] = []
    coad_dir = _resolve_input_path(args.coad_v4_dir) if args.coad_v4_dir else None
    if coad_dir is not None and (coad_dir / "test_predictions.npz").is_file():
        arms.append(
            {
                "arm": "coad_v4_20x",
                "cohort": "coad",
                "modality": "mixed_v4_20x",
                "backbone": "resnet50",
                "dir": coad_dir,
            }
        )
    elif args.coad_v4_dir:
        logger.warning("COAD v4 directory missing test_predictions.npz (%s); skipping COAD arm.", coad_dir)

    oof_root = out_dir / "oof_predictions"
    for cohort in args.cohorts_list:
        for mod in args.modalities_list:
            for bb in args.backbones_list:
                arm_name = f"{cohort}_{mod}_{bb}"
                arm_dir = oof_root / arm_name
                if (arm_dir / "test_predictions.npz").is_file():
                    arms.append(
                        {
                            "arm": arm_name,
                            "cohort": cohort,
                            "modality": mod,
                            "backbone": bb,
                            "dir": arm_dir,
                        }
                    )

    if not arms:
        raise FileNotFoundError(
            f"No evaluation arms found for biology stage (checked {coad_dir} and {oof_root})."
        )

    bio_models = [m for m in CANONICAL_BIOLOGY_MODELS if m in args.models_list]
    if not bio_models:
        bio_models = list(CANONICAL_BIOLOGY_MODELS)

    rows: List[Dict[str, Any]] = []
    for arm_spec in arms:
        tester = HypothesisTester(str(arm_spec["dir"]))
        missing_models = [m for m in bio_models if m not in tester.available_models]
        if missing_models:
            raise ValueError(
                f"Arm '{arm_spec['arm']}' missing required canonical models {missing_models} "
                f"(available: {tester.available_models})"
            )

        for m_name in bio_models:
            tester.select_model(m_name)
            hyp_results = tester.test_all_hypotheses(alpha=0.05)
            for dom_key in BIOLOGICAL_HYPOTHESES:
                if dom_key not in hyp_results:
                    continue
                dom = hyp_results[dom_key]
                gene_idxs = [int(g["gene_idx"]) for g in dom["gene_results"]]
                zt_dom, zp_dom = _compute_domain_composite_arrays(tester.targets, tester.predictions, gene_idxs)
                if len(zt_dom) >= 3:
                    ci = patient_bootstrap_ci(
                        zp_dom[:, None], zt_dom[:, None], n_boot=args.n_boot, seed=args.seed
                    )
                    ci_low, ci_high = float(ci["ci95_low"]), float(ci["ci95_high"])
                else:
                    ci_low, ci_high = 0.0, 0.0

                rows.append(
                    {
                        "arm": arm_spec["arm"],
                        "cohort": arm_spec["cohort"],
                        "modality": arm_spec["modality"],
                        "backbone": arm_spec["backbone"],
                        "model": m_name,
                        "domain_key": dom_key,
                        "domain_name": str(dom["hypothesis_description"]),
                        "n_patients": int(tester.targets.shape[0]),
                        "n_genes": int(dom["n_genes"]),
                        "genes_tested": ",".join(dom["genes_tested"]),
                        "median_pearson_r": float(dom["median_pearson"]),
                        "mean_pearson_r": float(dom["mean_pearson"]),
                        "median_spearman_rho": float(dom["median_spearman"]),
                        "n_significant_panel_fdr": int(dom["n_significant_fdr"]),
                        "n_significant_within_fdr": int(dom["n_significant_within_fdr"]),
                        "composite_pearson_r": float(dom["composite_pearson_r"]),
                        "composite_ci95_low": ci_low,
                        "composite_ci95_high": ci_high,
                        "composite_p_value": float(dom["composite_p_value"]),
                        "composite_q_value": float(dom.get("composite_q_value", dom["composite_p_value"])),
                        "composite_spearman_rho": float(dom["composite_spearman_rho"]),
                        "composite_spearman_p": float(dom["composite_spearman_p"]),
                        "overall_significant_fdr": bool(dom.get("overall_significant_fdr", False)),
                    }
                )

    df_bio = pd.DataFrame(rows)
    _atomic_write_csv(out_dir / "consistent_cross_tissue_biology_table.csv", df_bio)

    # Compact per-(arm, model) summary inside master JSON
    arm_model_summary: Dict[str, Any] = {}
    if not df_bio.empty:
        for (arm, model), grp in df_bio.groupby(["arm", "model"], sort=False):
            arm_model_summary[f"{arm}__{model}"] = {
                "arm": arm,
                "model": model,
                "n_domains_tested": int(len(grp)),
                "n_domains_significant_fdr05": int(grp["overall_significant_fdr"].sum()),
                "mean_composite_r": float(grp["composite_pearson_r"].mean()),
                "median_composite_r": float(grp["composite_pearson_r"].median()),
            }

    bio_payload = {
        "canonical_models": bio_models,
        "arms": [a["arm"] for a in arms],
        "n_rows": int(len(rows)),
        "arm_model_summary": arm_model_summary,
        "rows": rows,
    }
    _update_master_summary(out_dir, "biology", bio_payload)
    logger.info("Saved consistent cross-tissue biology validation (%d rows) to %s", len(rows), out_dir)
    return bio_payload


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Sprint 3 Multi-Tissue (LUAD/BRCA) DINOv2 + 5-Fold CV + Transfer + Biology Pipeline"
    )
    parser.add_argument(
        "--stage",
        default="all",
        choices=["all", "extract", "cv", "transfer_and_ensembles", "biology"],
    )
    parser.add_argument("--data-root", type=Path, default=_default_data_root())
    parser.add_argument("--manifests-dir", type=Path, default=Path("manifests"))
    parser.add_argument("--coad-v4-dir", type=Path, default=Path("results/full_cohort_v4_20x"))
    parser.add_argument("--out-dir", type=Path, default=Path("results/sprint3_multitissue_cv"))
    parser.add_argument("--cohorts", type=str, default=",".join(DEFAULT_COHORTS))
    parser.add_argument("--modalities", type=str, default=",".join(DEFAULT_MODALITIES))
    parser.add_argument("--backbones", type=str, default=",".join(DEFAULT_BACKBONES))
    parser.add_argument("--models", type=str, default=",".join(ALL_MODELS_6))
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--n-genes", type=int, default=1000)
    parser.add_argument("--max-patches", type=int, default=512)
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--cosine-t-max", type=int, default=45)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument("--extract-batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--max-slides", type=int, default=None)
    parser.add_argument("--max-patients", type=int, default=None)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--n-perm", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--no-resume", action="store_true")

    args = parser.parse_args(argv)
    args.cohorts_list = [c.strip().lower() for c in args.cohorts.split(",") if c.strip()]
    args.modalities_list = [m.strip().lower() for m in args.modalities.split(",") if m.strip()]
    args.backbones_list = [b.strip() for b in args.backbones.split(",") if b.strip()]
    args.models_list = [m.strip() for m in args.models.split(",") if m.strip()]

    if args.smoke_test:
        if args.max_patients is None:
            args.max_patients = 20
        args.epochs = min(args.epochs, 2)
        args.cosine_t_max = min(args.cosine_t_max, 2)
        args.patience = min(args.patience, 2)
        args.n_genes = min(args.n_genes, 80)
        args.max_patches = min(args.max_patches, 32)
        args.batch_size = min(args.batch_size, 8)
        args.n_boot = min(args.n_boot, 50)
        args.n_perm = min(args.n_perm, 50)
    return args


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    logger = setup_logging()
    set_random_seeds(args.seed)
    device = torch.device(args.device if (args.device == "cuda" and torch.cuda.is_available()) else "cpu")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    logger.info(
        "Sprint 3 Multi-Tissue CV | Stage=%s | Device=%s | Out=%s | Smoke=%s",
        args.stage, device, out_dir, args.smoke_test,
    )

    _update_master_summary(
        out_dir,
        "config",
        {
            "stage": args.stage,
            "data_root": str(args.data_root),
            "manifests_dir": str(args.manifests_dir),
            "coad_v4_dir": str(args.coad_v4_dir),
            "cohorts": args.cohorts_list,
            "modalities": args.modalities_list,
            "backbones": args.backbones_list,
            "models": args.models_list,
            "n_folds": int(args.n_folds),
            "n_genes": int(args.n_genes),
            "max_patches": int(args.max_patches),
            "epochs": int(args.epochs),
            "cosine_t_max": int(args.cosine_t_max),
            "patience": int(args.patience),
            "batch_size": int(args.batch_size),
            "lr": float(args.lr),
            "weight_decay": float(args.weight_decay),
            "n_boot": int(args.n_boot),
            "n_perm": int(args.n_perm),
            "seed": int(args.seed),
            "device": str(device),
            "smoke_test": bool(args.smoke_test),
        },
    )

    if args.stage in ("all", "extract"):
        run_extract_stage(args, out_dir, logger)
    if args.stage in ("all", "cv"):
        run_cv_stage(args, out_dir, device, logger)
    if args.stage in ("all", "transfer_and_ensembles"):
        run_transfer_and_ensembles_stage(args, out_dir, device, logger)
    if args.stage in ("all", "biology"):
        run_biology_stage(args, out_dir, logger)

    logger.info("Sprint 3 Multi-Tissue CV pipeline finished cleanly.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
