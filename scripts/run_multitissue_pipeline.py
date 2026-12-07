#!/usr/bin/env python3
"""
Multi-Tissue (TCGA-LUAD & TCGA-BRCA) Dual-Backbone (ResNet-50 + Phikon) and
Paired Frozen (TS/BS) vs. FFPE (DX) Benchmark Pipeline for PathoTx-Bench.

Modes:
  - prepare: verify raw files under PATHOTX_DATA_ROOT (default ./data/multitissue), create idempotent symlinks,
             and build deterministic TSS-stratified 140/30/30 train/val/test splits.
  - extract: extract ResNet-50 (2048D) and Phikon (768D) patch bags in a single
             OpenSlide pass over identical coordinates with physical MPP standardization.
  - benchmark: run zero-leakage linear baselines (RidgeCV, ElasticNet, MeanPredictor)
               and 4 deep MIL/Spatial/Transformer architectures with early stopping across
               cohorts, modalities, and backbones, plus Frozen <-> FFPE cross-modality
               transfer, paired ensembles, Wilcoxon tests, TSS audits, and Hypothesis A-E.
"""

from __future__ import annotations

import argparse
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
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from scripts.extract_wsi_features_direct import (  # noqa: E402
    extract_valid_tile_coords,
    get_slide_mpp_metadata,
    read_patches_parallel,
    run_batched_inference,
)
from scripts.run_full_cohort_training import (  # noqa: E402
    SlideFeatureDataset,
    _unpack_bag_batch,
    collate_bag,
    compute_fast_median_pearson,
    compute_patch_normalization_stats,
    compute_slide_modality_audit,
    compute_tss_hospital_audit,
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
from src.hypothesis_test import HypothesisTester  # noqa: E402
from src.models.foundation_models import load_foundation_extractor  # noqa: E402
from src.models.linear_baselines import LinearBaseline, MeanPredictor  # noqa: E402
from src.models.loss_functions import HybridMSEPearsonLoss  # noqa: E402
from src.models.spatial_graph_models import EdgeAwareSpatialTransformer, PatchGCNRegressor  # noqa: E402
from src.utils import set_random_seeds  # noqa: E402

try:
    import openslide
    OPENSLIDE_AVAILABLE = True
except ImportError:
    openslide = None
    OPENSLIDE_AVAILABLE = False

DEFAULT_RAW_ROOT = Path(os.environ.get("PATHOTX_DATA_ROOT", "./data/multitissue"))
DEFAULT_WORKSPACE_ROOT = DEFAULT_RAW_ROOT / "workspace"
COHORT_RAW_DIRS = {
    "luad": {"paired_csv": "tcga_luad_paired_200pt.csv", "frozen_raw": "tcga_luad_raw", "ffpe_raw": "tcga_luad_ffpe_raw"},
    "brca": {"paired_csv": "tcga_brca_paired_200pt.csv", "frozen_raw": "tcga_brca_raw", "ffpe_raw": "tcga_brca_ffpe_raw"},
}
DEFAULT_DEEP_MODELS = (
    "gated_attention_mil",
    "foundation_lora_adapter",
    "patch_gcn_network",
    "edge_aware_transformer",
)


def setup_logging() -> logging.Logger:
    """Configure pipeline logger."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - [%(levelname)s] - %(message)s",
    )
    return logging.getLogger("PathoTx-Multitissue")


def _hamilton_apportion(
    group_caps: Dict[str, int],
    total_target: int,
    rng: np.random.Generator,
) -> Dict[str, int]:
    """Allocate `total_target` slots across groups proportionally with exact sum."""
    total_cap = sum(group_caps.values())
    if total_target < 0 or total_target > total_cap:
        raise ValueError(f"Cannot apportion {total_target} items across total capacity {total_cap}")
    if total_cap == 0:
        return {g: 0 for g in group_caps}

    exact = {g: group_caps[g] * total_target / float(total_cap) for g in group_caps}
    alloc = {g: min(group_caps[g], int(np.floor(exact[g]))) for g in group_caps}
    remainder = total_target - sum(alloc.values())
    if remainder > 0:
        tie_breaks = {g: float(rng.random()) for g in sorted(group_caps.keys())}
        candidates = sorted(
            [g for g in group_caps if alloc[g] < group_caps[g]],
            key=lambda g: (-(exact[g] - alloc[g]), tie_breaks[g], g),
        )
        for g in candidates[:remainder]:
            alloc[g] += 1
    return alloc


def create_tss_stratified_splits(
    paired_df: pd.DataFrame,
    seed: int = 42,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
) -> Dict[str, List[str]]:
    """
    Deterministically partition patients into exact train/val/test counts stratified
    by Tissue Source Site (TSS) with zero overlap across splits.
    """
    dedup = (
        paired_df[["patient_barcode", "tss_code"]]
        .drop_duplicates(subset=["patient_barcode"])
        .sort_values(by=["tss_code", "patient_barcode"])
        .reset_index(drop=True)
    )
    n_total = len(dedup)
    if n_total < 3:
        raise ValueError(f"Need at least 3 patients to split, got {n_total}")

    n_train = int(round(n_total * train_frac))
    n_val = int(round(n_total * val_frac))
    n_test = n_total - n_train - n_val
    n_holdout = n_val + n_test

    rng = np.random.default_rng(seed)
    tss_to_patients: Dict[str, List[str]] = {}
    for tss, grp in dedup.groupby("tss_code", sort=True):
        pids = grp["patient_barcode"].astype(str).tolist()
        perm = rng.permutation(len(pids))
        tss_to_patients[str(tss)] = [pids[i] for i in perm]

    tss_sizes = {t: len(pids) for t, pids in tss_to_patients.items()}
    holdout_alloc = _hamilton_apportion(tss_sizes, n_holdout, rng)
    val_alloc = _hamilton_apportion(holdout_alloc, n_val, rng)

    splits: Dict[str, List[str]] = {"train": [], "val": [], "test": []}
    for tss in sorted(tss_to_patients.keys()):
        pids = tss_to_patients[tss]
        h_cnt = holdout_alloc[tss]
        v_cnt = val_alloc[tss]
        t_cnt = h_cnt - v_cnt
        tr_cnt = len(pids) - h_cnt
        splits["train"].extend(pids[:tr_cnt])
        splits["val"].extend(pids[tr_cnt:tr_cnt + v_cnt])
        splits["test"].extend(pids[tr_cnt + v_cnt:tr_cnt + v_cnt + t_cnt])

    return {k: sorted(v) for k, v in splits.items()}


def _ensure_symlink(src: Path, dst: Path) -> None:
    """Create or verify an idempotent symlink pointing to resolved `src`."""
    resolved_src = src.resolve()
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_symlink():
        if dst.resolve() == resolved_src:
            return
        dst.unlink()
    elif dst.exists():
        raise FileExistsError(f"Refusing to overwrite non-symlink file: {dst}")
    dst.symlink_to(resolved_src)


def prepare_multitissue_workspace(
    manifests_dir: Path,
    raw_root: Path,
    workspace_root: Path,
    results_splits_dir: Path,
    seed: int = 42,
    cohorts: Sequence[str] = ("luad", "brca"),
) -> Dict[str, Any]:
    """Verify raw downloads, build idempotent workspace symlinks, and write TSS-stratified splits."""
    logger = setup_logging()
    summary: Dict[str, Any] = {}

    for cohort in cohorts:
        key = cohort.lower()
        if key not in COHORT_RAW_DIRS:
            raise ValueError(f"Unsupported cohort '{cohort}'; expected one of {sorted(COHORT_RAW_DIRS)}")
        spec = COHORT_RAW_DIRS[key]
        paired_csv = Path(manifests_dir) / spec["paired_csv"]
        if not paired_csv.is_file():
            raise FileNotFoundError(f"Paired metadata CSV missing: {paired_csv}")

        paired_df = pd.read_csv(paired_csv, dtype={"tss_code": str})
        frozen_raw = Path(raw_root) / spec["frozen_raw"]
        ffpe_raw = Path(raw_root) / spec["ffpe_raw"]
        cohort_ws = Path(workspace_root) / key

        for _, row in paired_df.iterrows():
            rna_src = frozen_raw / str(row["rna_uuid"]) / str(row["rna_filename"])
            frozen_src = frozen_raw / str(row["frozen_wsi_uuid"]) / str(row["frozen_wsi_filename"])
            ffpe_src = ffpe_raw / str(row["ffpe_wsi_uuid"]) / str(row["ffpe_wsi_filename"])
            for src in (rna_src, frozen_src, ffpe_src):
                if not src.is_file():
                    raise FileNotFoundError(f"Missing verified raw file for {cohort}: {src}")

            _ensure_symlink(rna_src, cohort_ws / "expression" / str(row["rna_filename"]))
            _ensure_symlink(frozen_src, cohort_ws / "wsi_frozen" / str(row["frozen_wsi_filename"]))
            _ensure_symlink(ffpe_src, cohort_ws / "wsi_ffpe" / str(row["ffpe_wsi_filename"]))

        splits = create_tss_stratified_splits(paired_df, seed=seed)
        split_meta = {
            "cohort": key,
            "seed": int(seed),
            "counts": {k: len(v) for k, v in splits.items()},
            "n_unique_tss": int(paired_df["tss_code"].nunique()),
        }
        for split_root in (Path(workspace_root) / "splits" / key, Path(results_splits_dir) / key):
            split_root.mkdir(parents=True, exist_ok=True)
            for s_name, pids in splits.items():
                (split_root / f"{s_name}_patients.json").write_text(
                    json.dumps(pids, indent=2) + "\n", encoding="utf-8"
                )
            (split_root / "split_summary.json").write_text(
                json.dumps(split_meta, indent=2) + "\n", encoding="utf-8"
            )

        logger.info(
            "Prepared %s: %d patients linked (train=%d, val=%d, test=%d, TSS=%d)",
            key.upper(),
            len(paired_df),
            split_meta["counts"]["train"],
            split_meta["counts"]["val"],
            split_meta["counts"]["test"],
            split_meta["n_unique_tss"],
        )
        summary[key] = split_meta

    return summary


def _h5_is_valid(h5_path: Path, expected_dim: int) -> Optional[int]:
    """Return patch count if an existing H5 file is complete, finite, and matches expected_dim."""
    if not h5_path.is_file():
        return None
    try:
        with h5py.File(h5_path, "r") as hf:
            feats = hf["features"][:]
            coords = hf["coordinates"][:] if "coordinates" in hf else hf["coords"][:]
            if (
                feats.ndim == 2
                and feats.shape[0] > 0
                and feats.shape[1] == expected_dim
                and len(coords) == len(feats)
                and np.isfinite(feats).all()
            ):
                return int(len(feats))
    except Exception:
        return None
    return None


def _write_slide_h5_atomic(
    h5_out_path: Path,
    feats_np: np.ndarray,
    coords_np: np.ndarray,
    slide_name: str,
    model_id: str,
    mpp_x: Optional[float],
    objective_power: Optional[float],
    target_mpp: Optional[float],
    tile_size: int,
    read_size: int,
) -> None:
    """Atomically write gzip-compressed per-slide HDF5 feature + coordinate bag."""
    h5_out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = h5_out_path.with_suffix(".h5.tmp")
    with h5py.File(tmp_path, "w") as hf:
        hf.create_dataset("features", data=feats_np.astype(np.float32, copy=False), compression="gzip", compression_opts=4)
        hf.create_dataset("coordinates", data=coords_np.astype(np.int32, copy=False), compression="gzip", compression_opts=4)
        hf.attrs["slide_id"] = slide_name
        hf.attrs["n_patches"] = int(len(feats_np))
        hf.attrs["feature_dim"] = int(feats_np.shape[1])
        hf.attrs["backbone"] = str(model_id)
        hf.attrs["mpp_x"] = float(mpp_x) if mpp_x is not None else float("nan")
        hf.attrs["objective_power"] = float(objective_power) if objective_power is not None else float("nan")
        hf.attrs["target_mpp"] = float(target_mpp) if target_mpp is not None else float("nan")
        hf.attrs["tile_size"] = int(tile_size)
        hf.attrs["read_size"] = int(read_size)
    os.replace(tmp_path, h5_out_path)


def extract_dual_backbone_features(
    wsi_dir: Path,
    out_root: Path,
    backbones: Sequence[str] = ("resnet50", "phikon"),
    tile_size: int = 512,
    step: int = 512,
    max_patches_per_slide: int = 1024,
    batch_size: int = 128,
    target_mpp: Optional[float] = 0.5,
    num_workers: int = 8,
    device_str: str = "cuda",
    use_amp: bool = True,
    max_slides: Optional[int] = None,
    extractor_loader: Callable[..., Any] = load_foundation_extractor,
    slide_opener: Optional[Callable[[str], Any]] = None,
    patch_reader: Callable[..., Tuple[List[Any], List[List[int]]]] = read_patches_parallel,
) -> Dict[str, Any]:
    """
    Extract multi-backbone patch features in a single OpenSlide read pass per slide
    so all backbones share exact Level-0 coordinates and physical MPP scaling.
    """
    opener = slide_opener
    if opener is None:
        if not OPENSLIDE_AVAILABLE:
            raise RuntimeError("openslide-python is required to read .svs WSIs.")
        opener = openslide.OpenSlide

    logger = setup_logging()
    device = torch.device(device_str if (device_str == "cuda" and torch.cuda.is_available()) else "cpu")
    backbone_list = list(backbones)
    extractors = {b: extractor_loader(b, device=device) for b in backbone_list}

    out_path = Path(out_root)
    out_path.mkdir(parents=True, exist_ok=True)
    for b in backbone_list:
        (out_path / b / "slide_features").mkdir(parents=True, exist_ok=True)

    wsi_files = sorted(Path(wsi_dir).glob("*.svs"))
    if max_slides is not None:
        wsi_files = wsi_files[:max_slides]

    processed = 0
    cached = 0
    failed: List[str] = []
    patch_counts: List[int] = []
    t_start = time.time()

    for idx, wsi_file in enumerate(wsi_files, 1):
        slide_name = wsi_file.stem
        cached_counts = [
            _h5_is_valid(out_path / b / "slide_features" / f"{slide_name}.h5", extractors[b].feature_dim)
            for b in backbone_list
        ]
        if all(c is not None and c > 0 for c in cached_counts) and len(set(cached_counts)) == 1:
            cached += 1
            patch_counts.append(int(cached_counts[0]))
            if idx == 1 or idx % 20 == 0:
                logger.info("[%d/%d] Cached dual-backbone bags: %s (%d patches)", idx, len(wsi_files), slide_name, cached_counts[0])
            continue

        t0 = time.time()
        try:
            slide = opener(str(wsi_file))
            try:
                mpp_x, objective_power = get_slide_mpp_metadata(slide)
                if target_mpp is not None and mpp_x is not None and mpp_x > 0:
                    read_size = max(1, int(round(tile_size * float(target_mpp) / mpp_x)))
                else:
                    if target_mpp is not None and mpp_x is None:
                        logger.warning(
                            "[%d/%d] %s: target_mpp=%s set but openslide.mpp-x missing; using read_size=%d",
                            idx,
                            len(wsi_files),
                            slide_name,
                            target_mpp,
                            tile_size,
                        )
                    read_size = tile_size
                effective_step = (
                    max(1, int(round(step * read_size / float(tile_size))))
                    if read_size != tile_size
                    else step
                )
                coords_list = extract_valid_tile_coords(slide, tile_size=read_size, step=effective_step)
            finally:
                slide.close()

            if not coords_list:
                logger.warning("[%d/%d] No valid tissue patches in %s; skipping.", idx, len(wsi_files), slide_name)
                failed.append(slide_name)
                continue

            coords_arr = np.asarray(coords_list, dtype=np.int32)
            if len(coords_arr) > max_patches_per_slide:
                indices = np.linspace(0, len(coords_arr) - 1, max_patches_per_slide, dtype=int)
                coords_arr = coords_arr[indices]

            coords_tuples = [(int(x), int(y)) for x, y in coords_arr]
            chunk_size = max(batch_size * 4, 256)
            feats_by_backbone: Dict[str, List[np.ndarray]] = {b: [] for b in backbone_list}
            final_coords: List[List[int]] = []

            for c_start in range(0, len(coords_tuples), chunk_size):
                chunk_coords = coords_tuples[c_start:c_start + chunk_size]
                imgs, valid_xy = patch_reader(
                    wsi_path=wsi_file,
                    coords=chunk_coords,
                    tile_size=tile_size,
                    num_workers=num_workers,
                    filter_blur=True,
                    read_size=read_size,
                )
                if not imgs:
                    continue
                for b in backbone_list:
                    chunk_feats = run_batched_inference(
                        extractor=extractors[b],
                        images=imgs,
                        batch_size=batch_size,
                        device=device,
                        use_amp=use_amp,
                    )
                    feats_by_backbone[b].append(chunk_feats)
                final_coords.extend(valid_xy)

            if not final_coords:
                logger.warning("[%d/%d] Zero patches passed blur filter in %s; skipping.", idx, len(wsi_files), slide_name)
                failed.append(slide_name)
                continue

            coords_np = np.asarray(final_coords, dtype=np.int32)
            for b in backbone_list:
                feats_np = np.vstack(feats_by_backbone[b]).astype(np.float32, copy=False)
                _write_slide_h5_atomic(
                    out_path / b / "slide_features" / f"{slide_name}.h5",
                    feats_np=feats_np,
                    coords_np=coords_np,
                    slide_name=slide_name,
                    model_id=extractors[b].model_id,
                    mpp_x=mpp_x,
                    objective_power=objective_power,
                    target_mpp=target_mpp,
                    tile_size=tile_size,
                    read_size=read_size,
                )

            processed += 1
            patch_counts.append(int(len(coords_np)))
            elapsed = time.time() - t0
            if idx == 1 or idx % 10 == 0 or idx == len(wsi_files):
                logger.info(
                    "[%d/%d] %s: %d patches across %s in %.2fs (%.1f patches/s)",
                    idx,
                    len(wsi_files),
                    slide_name,
                    len(coords_np),
                    "+".join(backbone_list),
                    elapsed,
                    len(coords_np) / max(0.05, elapsed),
                )
        except Exception as exc:
            logger.error("[%d/%d] Failed %s: %s", idx, len(wsi_files), slide_name, exc)
            failed.append(slide_name)

    total_sec = time.time() - t_start
    summary = {
        "wsi_dir": str(wsi_dir),
        "out_root": str(out_path),
        "backbones": backbone_list,
        "target_mpp": target_mpp,
        "tile_size": int(tile_size),
        "step": int(step),
        "max_patches_per_slide": int(max_patches_per_slide),
        "total_slides": int(len(wsi_files)),
        "newly_extracted": int(processed),
        "cached": int(cached),
        "failed_count": int(len(failed)),
        "failed_slides": failed,
        "median_patches": float(np.median(patch_counts)) if patch_counts else 0.0,
        "elapsed_seconds": round(total_sec, 2),
        "seconds_per_new_slide": round(total_sec / max(1, processed), 2) if processed > 0 else 0.0,
    }
    (out_path / "extraction_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def train_deep_model_early_stopping(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    epochs: int = 60,
    cosine_t_max: int = 100,
    patience: int = 15,
    lr: float = 3e-4,
    weight_decay: float = 1e-3,
    model_name: str = "Model",
) -> Tuple[nn.Module, Dict[str, Any]]:
    """
    Train a deep MIL/Graph/Transformer model with HybridMSEPearsonLoss,
    gentle CosineAnnealingLR(T_max=max(epochs, cosine_t_max)), and validation early stopping.
    """
    model = model.to(device)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = HybridMSEPearsonLoss(lambda_mse=0.25, lambda_corr=0.75)
    t_max = max(1, int(epochs), int(cosine_t_max))
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=t_max, eta_min=1e-6)
    use_ckpt = isinstance(model, (EdgeAwareSpatialTransformer, PatchGCNRegressor))

    best_val_median_r = -float("inf")
    best_val_loss_at_best_r = float("inf")
    best_epoch = 0
    min_val_loss = float("inf")
    min_val_loss_epoch = 0
    best_state: Dict[str, torch.Tensor] = {
        k: v.detach().cpu().clone() for k, v in model.state_dict().items()
    }
    epochs_no_improve = 0
    history: List[Dict[str, Any]] = []
    start_time = time.time()
    stopped_epoch = 0
    early_stopped = False

    for epoch in range(1, max(1, int(epochs)) + 1):
        stopped_epoch = epoch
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
        val_median_r = compute_fast_median_pearson(val_preds, val_targets)
        with torch.no_grad():
            val_loss = float(
                criterion(torch.from_numpy(val_preds), torch.from_numpy(val_targets)).item()
            )
        avg_train = float(np.mean(train_losses)) if train_losses else 0.0

        if val_loss < min_val_loss:
            min_val_loss = val_loss
            min_val_loss_epoch = epoch

        if val_median_r > best_val_median_r:
            best_val_median_r = val_median_r
            best_val_loss_at_best_r = val_loss
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        history.append(
            {
                "epoch": epoch,
                "lr": current_lr,
                "train_loss": round(avg_train, 5),
                "val_loss": round(val_loss, 5),
                "val_median_r": round(val_median_r, 5),
            }
        )

        if patience > 0 and epochs_no_improve >= patience:
            early_stopped = True
            logging.getLogger("PathoTx-Multitissue").info(
                "[%s] Early stopping at epoch %d (best val_r=%.4f @ ep%d)",
                model_name,
                epoch,
                best_val_median_r,
                best_epoch,
            )
            break

    model.load_state_dict(best_state)
    return model, {
        "best_val_median_r": float(best_val_median_r),
        "best_val_loss_at_best_r": float(best_val_loss_at_best_r),
        "best_epoch": int(best_epoch),
        "min_val_loss": float(min_val_loss),
        "min_val_loss_epoch": int(min_val_loss_epoch),
        "stopped_epoch": int(stopped_epoch),
        "early_stopped": bool(early_stopped),
        "training_seconds": round(time.time() - start_time, 2),
        "history": history,
    }


def _safe_wilcoxon(r_a: np.ndarray, r_b: np.ndarray) -> Dict[str, Any]:
    """Run paired two-sided Wilcoxon signed-rank test over aligned gene correlations."""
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


def _build_aligned_cohort_records(
    paired_df: pd.DataFrame,
    workspace_cohort_dir: Path,
    modalities: Sequence[str],
    backbones: Sequence[str],
) -> Dict[str, Dict[str, Any]]:
    """
    Build patient records keeping ONLY patients present with valid expression TSVs
    and non-empty H5 feature bags across EVERY requested (modality, backbone).
    """
    expr_dir = workspace_cohort_dir / "expression"
    aligned: Dict[str, Dict[str, Any]] = {}

    for _, row in paired_df.sort_values("patient_barcode").iterrows():
        pid = str(row["patient_barcode"])
        rna_file = str(row["rna_filename"])
        if not (expr_dir / rna_file).is_file():
            continue

        stems_by_mod = {
            "frozen": Path(str(row["frozen_wsi_filename"])).stem,
            "ffpe": Path(str(row["ffpe_wsi_filename"])).stem,
        }
        all_ok = True
        for mod in modalities:
            stem = stems_by_mod[mod]
            for bb in backbones:
                h5p = workspace_cohort_dir / f"features_{mod}" / bb / "slide_features" / f"{stem}.h5"
                if not h5p.is_file():
                    all_ok = False
                    break
            if not all_ok:
                break
        if not all_ok:
            continue

        aligned[pid] = {
            "patient_barcode": pid,
            "tss_code": str(row["tss_code"]),
            "rna_filename": rna_file,
            "stems_by_mod": stems_by_mod,
        }
    return aligned


def _make_modality_records(
    aligned_patients: Dict[str, Dict[str, Any]],
    patient_ids: Sequence[str],
    workspace_cohort_dir: Path,
    modality: str,
    backbone: str,
) -> List[Dict[str, Any]]:
    """Construct SlideFeatureDataset-compatible records for one (modality, backbone)."""
    records = []
    for pid in patient_ids:
        info = aligned_patients[pid]
        stem = info["stems_by_mod"][modality]
        h5p = str(workspace_cohort_dir / f"features_{modality}" / backbone / "slide_features" / f"{stem}.h5")
        records.append(
            {
                "patient_barcode": pid,
                "tss_code": info["tss_code"],
                "rna_filename": info["rna_filename"],
                "slide_stems": [stem],
                "h5_paths": [h5p],
                "h5_path": h5p,
                "primary_slide_stem": stem,
            }
        )
    return records


def _predict_linear_cross_modality(
    source_model: Any,
    X_target_test: np.ndarray,
    target_train_scaler: StandardScaler,
    use_target_norm: bool,
) -> np.ndarray:
    """
    Evaluate a fitted LinearBaseline on cross-modality test features using either
    source training scaling (`use_target_norm=False`) or target training scaling
    (`use_target_norm=True`) without mutating `source_model` or touching test stats.
    """
    if isinstance(source_model, MeanPredictor) or not getattr(source_model, "normalize_features", True):
        return np.asarray(source_model.predict(X_target_test), dtype=np.float32)
    if not use_target_norm:
        return np.asarray(source_model.predict(X_target_test), dtype=np.float32)

    z_target = target_train_scaler.transform(X_target_test)
    x_equiv = z_target * source_model.scaler.scale_ + source_model.scaler.mean_
    return np.asarray(source_model.predict(x_equiv), dtype=np.float32)


def _train_and_eval_single_modality(
    cohort: str,
    modality: str,
    backbone: str,
    train_records: List[Dict[str, Any]],
    val_records: List[Dict[str, Any]],
    test_records: List[Dict[str, Any]],
    full_expr_df: pd.DataFrame,
    target_genes: List[str],
    target_gene_names: List[str],
    target_gene_types: List[str],
    deep_models: Sequence[str],
    max_patches: int,
    epochs: int,
    cosine_t_max: int,
    patience: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    seed: int,
    device: torch.device,
    run_dir: Path,
    wsi_dir: Path,
) -> Dict[str, Any]:
    """Train & evaluate linear baselines and deep models on one (cohort, modality, backbone)."""
    run_dir.mkdir(parents=True, exist_ok=True)
    X_train, Y_train = compute_weighted_mean_features_and_targets(train_records, full_expr_df)
    X_test, Y_test = compute_weighted_mean_features_and_targets(test_records, full_expr_df)
    feat_mean, feat_std = compute_patch_normalization_stats(train_records)
    y_train_mean = Y_train.mean(axis=0).astype(np.float32)
    feature_dim = int(X_train.shape[1])
    n_genes = int(Y_train.shape[1])

    linear_scaler = StandardScaler().fit(X_train)
    linear_models: Dict[str, Any] = {
        "ridge_cv_tuned": LinearBaseline(model_type="ridge_cv", alphas=np.logspace(-1, 5, 25), normalize_features=True),
        "elastic_net_regression": LinearBaseline(model_type="elastic_net", alpha=0.1, l1_ratio=0.5, normalize_features=True),
        "mean_predictor": MeanPredictor(),
    }

    linear_summaries: Dict[str, Any] = {}
    eval_dfs: Dict[str, pd.DataFrame] = {}
    test_preds: Dict[str, np.ndarray] = {}
    npz_payload: Dict[str, np.ndarray] = {
        "patients": np.array([r["patient_barcode"] for r in test_records]),
        "slide_stems": np.array([r["primary_slide_stem"] for r in test_records]),
        "genes": np.array(target_genes),
        "gene_names": np.array(target_gene_names),
        "gene_types": np.array(target_gene_types),
        "targets": Y_test.astype(np.float32),
    }

    for name, mdl in linear_models.items():
        mdl.fit(X_train, Y_train)
        preds = np.asarray(mdl.predict(X_test), dtype=np.float32)
        df_eval = evaluate_model_predictions(preds, Y_test, target_genes, target_gene_names, target_gene_types)
        df_eval.to_csv(run_dir / f"{name}_gene_evaluations.csv", index=False)
        linear_summaries[name] = summarize_eval_df(df_eval)
        eval_dfs[name] = df_eval
        test_preds[name] = preds
        npz_payload[f"{name}_preds"] = preds

    train_ds = SlideFeatureDataset(
        train_records, full_expr_df, max_patches=max_patches,
        feat_mean=feat_mean, feat_std=feat_std, cache_in_memory=True, is_train=True, seed=seed,
    )
    val_ds = SlideFeatureDataset(
        val_records, full_expr_df, max_patches=max_patches,
        feat_mean=feat_mean, feat_std=feat_std, cache_in_memory=True, is_train=False, seed=seed,
    )
    test_ds = SlideFeatureDataset(
        test_records, full_expr_df, max_patches=max_patches,
        feat_mean=feat_mean, feat_std=feat_std, cache_in_memory=True, is_train=False, seed=seed,
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        drop_last=(len(train_ds) > batch_size and len(train_ds) % batch_size == 1),
        collate_fn=collate_bag,
    )
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_bag)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_bag)

    deep_summaries: Dict[str, Any] = {}
    fitted_deep: Dict[str, nn.Module] = {}

    for m_name in deep_models:
        set_random_seeds(seed)
        train_ds.rng = np.random.default_rng(seed)
        model, _ = instantiate_deep_model(m_name, feature_dim=feature_dim, n_genes=n_genes)
        initialize_output_bias(model, y_train_mean)
        trained_model, train_info = train_deep_model_early_stopping(
            model, train_loader, val_loader, device,
            epochs=epochs, cosine_t_max=cosine_t_max, patience=patience,
            lr=lr, weight_decay=weight_decay, model_name=f"{cohort}_{modality}_{backbone}_{m_name}",
        )
        preds_test, targets_test = predict_loader(trained_model, test_loader, device)
        df_eval = evaluate_model_predictions(preds_test, targets_test, target_genes, target_gene_names, target_gene_types)
        df_eval.to_csv(run_dir / f"{m_name}_gene_evaluations.csv", index=False)

        train_info_summary = {k: v for k, v in train_info.items() if k != "history"}
        deep_summaries[m_name] = {**summarize_eval_df(df_eval), **train_info_summary}
        eval_dfs[m_name] = df_eval
        test_preds[m_name] = preds_test.astype(np.float32)
        npz_payload[f"{m_name}_preds"] = preds_test.astype(np.float32)
        fitted_deep[m_name] = trained_model.cpu()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    np.savez(run_dir / "test_predictions.npz", **npz_payload)

    all_records = train_records + val_records + test_records
    X_all, Y_all = compute_weighted_mean_features_and_targets(all_records, full_expr_df)
    tss_audit = compute_tss_hospital_audit(all_records, X_all, Y_all, test_records, test_preds)
    modality_audit = compute_slide_modality_audit(all_records, wsi_dir=wsi_dir)

    report = {
        "cohort": cohort,
        "modality": modality,
        "backbone": backbone,
        "feature_dim": feature_dim,
        "n_genes": n_genes,
        "split_counts": {"train": len(train_records), "val": len(val_records), "test": len(test_records)},
        "linear_baselines": linear_summaries,
        "deep_architectures": deep_summaries,
        "tss_hospital_audit": tss_audit,
        "slide_modality_audit": modality_audit,
    }
    (run_dir / "final_benchmark_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    # Canonical Hypothesis A-E + Hallmark validation
    tester = HypothesisTester(str(run_dir))
    best_model = max(
        [k for k in tester.available_models if k != "mean_predictor"],
        key=lambda m: float(tester.get_panel_evaluations(m)["pearson_r"].median()),
    )
    tester.select_model(best_model)
    hyp_summary = tester.test_all_hypotheses()
    report["hypothesis_best_model"] = best_model
    report["hypothesis_validation"] = hyp_summary
    (run_dir / "hypothesis_summary.json").write_text(json.dumps(hyp_summary, indent=2) + "\n", encoding="utf-8")

    return {
        "report": report,
        "eval_dfs": eval_dfs,
        "test_preds": test_preds,
        "linear_models": linear_models,
        "fitted_deep": fitted_deep,
        "linear_scaler": linear_scaler,
        "feat_mean": feat_mean,
        "feat_std": feat_std,
        "X_test": X_test,
        "Y_test": Y_test,
        "train_records": train_records,
        "test_records": test_records,
    }


def _evaluate_cross_modality_pair(
    source_bundle: Dict[str, Any],
    target_bundle: Dict[str, Any],
    full_expr_df: pd.DataFrame,
    target_genes: List[str],
    target_gene_names: List[str],
    target_gene_types: List[str],
    max_patches: int,
    batch_size: int,
    seed: int,
    device: torch.device,
) -> Dict[str, Any]:
    """Evaluate zero-shot and zero-leakage target-normalized cross-modality transfer."""
    X_tgt_test = target_bundle["X_test"]
    Y_tgt_test = target_bundle["Y_test"]
    tgt_test_records = target_bundle["test_records"]

    # Zero-leakage stats from target training split ONLY
    tgt_linear_scaler = target_bundle["linear_scaler"]
    tgt_feat_mean = target_bundle["feat_mean"]
    tgt_feat_std = target_bundle["feat_std"]

    # Source stats from source training split
    src_feat_mean = source_bundle["feat_mean"]
    src_feat_std = source_bundle["feat_std"]

    ds_zeroshot = SlideFeatureDataset(
        tgt_test_records, full_expr_df, max_patches=max_patches,
        feat_mean=src_feat_mean, feat_std=src_feat_std, cache_in_memory=True, is_train=False, seed=seed,
    )
    ds_target_norm = SlideFeatureDataset(
        tgt_test_records, full_expr_df, max_patches=max_patches,
        feat_mean=tgt_feat_mean, feat_std=tgt_feat_std, cache_in_memory=True, is_train=False, seed=seed,
    )
    loader_zero = DataLoader(ds_zeroshot, batch_size=batch_size, shuffle=False, collate_fn=collate_bag)
    loader_tnorm = DataLoader(ds_target_norm, batch_size=batch_size, shuffle=False, collate_fn=collate_bag)

    transfer_out: Dict[str, Any] = {"zeroshot": {}, "target_norm": {}}

    for regime_name, use_tnorm, loader in (
        ("zeroshot", False, loader_zero),
        ("target_norm", True, loader_tnorm),
    ):
        for name, mdl in source_bundle["linear_models"].items():
            if name == "mean_predictor":
                continue
            preds = _predict_linear_cross_modality(mdl, X_tgt_test, tgt_linear_scaler, use_target_norm=use_tnorm)
            df_e = evaluate_model_predictions(preds, Y_tgt_test, target_genes, target_gene_names, target_gene_types)
            summary = summarize_eval_df(df_e)
            summary["vs_target_in_domain_wilcoxon"] = _safe_wilcoxon(
                df_e["pearson_r"].values, target_bundle["eval_dfs"][name]["pearson_r"].values
            )
            transfer_out[regime_name][name] = summary

        for m_name, mdl in source_bundle["fitted_deep"].items():
            mdl_dev = mdl.to(device)
            preds, targets = predict_loader(mdl_dev, loader, device)
            mdl.cpu()
            df_e = evaluate_model_predictions(preds, targets, target_genes, target_gene_names, target_gene_types)
            summary = summarize_eval_df(df_e)
            summary["vs_target_in_domain_wilcoxon"] = _safe_wilcoxon(
                df_e["pearson_r"].values, target_bundle["eval_dfs"][m_name]["pearson_r"].values
            )
            transfer_out[regime_name][m_name] = summary

    return transfer_out


def run_paired_multitissue_benchmark(
    manifests_dir: Path,
    workspace_root: Path,
    out_dir: Path,
    cohorts: Sequence[str] = ("luad", "brca"),
    modalities: Sequence[str] = ("frozen", "ffpe"),
    backbones: Sequence[str] = ("resnet50", "phikon"),
    deep_models: Sequence[str] = DEFAULT_DEEP_MODELS,
    n_genes: int = 1000,
    max_patches: int = 512,
    epochs: int = 60,
    cosine_t_max: int = 100,
    patience: int = 15,
    batch_size: int = 32,
    lr: float = 3e-4,
    weight_decay: float = 1e-3,
    seed: int = 42,
    device_str: str = "cuda",
) -> Dict[str, Any]:
    """Run full multi-tissue, dual-backbone, paired Frozen-vs-FFPE benchmark suite."""
    logger = setup_logging()
    set_random_seeds(seed)
    device = torch.device(device_str if (device_str == "cuda" and torch.cuda.is_available()) else "cpu")
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    full_summary: Dict[str, Any] = {
        "config": {
            "cohorts": list(cohorts),
            "modalities": list(modalities),
            "backbones": list(backbones),
            "deep_models": list(deep_models),
            "n_genes": int(n_genes),
            "max_patches": int(max_patches),
            "epochs": int(epochs),
            "cosine_t_max": int(cosine_t_max),
            "patience": int(patience),
            "batch_size": int(batch_size),
            "lr": float(lr),
            "weight_decay": float(weight_decay),
            "seed": int(seed),
            "device": str(device),
        },
        "cohorts": {},
    }

    for cohort in cohorts:
        key = cohort.lower()
        paired_csv = Path(manifests_dir) / COHORT_RAW_DIRS[key]["paired_csv"]
        paired_df = pd.read_csv(paired_csv, dtype={"tss_code": str})
        cohort_ws = Path(workspace_root) / key
        split_dir = Path(workspace_root) / "splits" / key

        train_pids = set(json.loads((split_dir / "train_patients.json").read_text(encoding="utf-8")))
        val_pids = set(json.loads((split_dir / "val_patients.json").read_text(encoding="utf-8")))
        test_pids = set(json.loads((split_dir / "test_patients.json").read_text(encoding="utf-8")))

        aligned = _build_aligned_cohort_records(paired_df, cohort_ws, modalities=modalities, backbones=backbones)
        if not aligned:
            raise RuntimeError(f"Zero aligned patients found for {key} across {modalities} x {backbones}")

        train_ids = sorted(p for p in aligned if p in train_pids)
        val_ids = sorted(p for p in aligned if p in val_pids)
        test_ids = sorted(p for p in aligned if p in test_pids)
        if len(train_ids) < 2 or not val_ids or not test_ids:
            raise RuntimeError(
                f"Insufficient aligned splits for {key}: train={len(train_ids)}, val={len(val_ids)}, test={len(test_ids)}"
            )
        logger.info(
            "Cohort %s aligned patients: total=%d (train=%d, val=%d, test=%d)",
            key.upper(), len(aligned), len(train_ids), len(val_ids), len(test_ids),
        )

        # Shared zero-leakage gene panel selected strictly on training patients
        expr_input = {p: {"rna_filename": aligned[p]["rna_filename"]} for p in sorted(aligned)}
        candidate_expr_df, gene_meta = load_candidate_expression_matrix(
            expr_input, cohort_ws / "expression", logger
        )
        target_genes, target_gene_names, target_gene_types = select_target_genes_zero_leakage(
            candidate_expr_df, gene_meta, set(train_ids), n_genes, logger
        )
        full_expr_df = candidate_expr_df.loc[target_genes]

        cohort_entry: Dict[str, Any] = {
            "n_aligned_patients": len(aligned),
            "split_counts": {"train": len(train_ids), "val": len(val_ids), "test": len(test_ids)},
            "n_genes": len(target_genes),
            "by_backbone": {},
            "phikon_vs_resnet50": {},
        }

        bundles: Dict[Tuple[str, str], Dict[str, Any]] = {}
        for bb in backbones:
            bb_entry: Dict[str, Any] = {"by_modality": {}, "paired_comparisons": {}}
            for mod in modalities:
                tr_recs = _make_modality_records(aligned, train_ids, cohort_ws, mod, bb)
                va_recs = _make_modality_records(aligned, val_ids, cohort_ws, mod, bb)
                te_recs = _make_modality_records(aligned, test_ids, cohort_ws, mod, bb)
                run_dir = out_path / f"{key}_{mod}_{bb}"
                bundle = _train_and_eval_single_modality(
                    cohort=key,
                    modality=mod,
                    backbone=bb,
                    train_records=tr_recs,
                    val_records=va_recs,
                    test_records=te_recs,
                    full_expr_df=full_expr_df,
                    target_genes=target_genes,
                    target_gene_names=target_gene_names,
                    target_gene_types=target_gene_types,
                    deep_models=deep_models,
                    max_patches=max_patches,
                    epochs=epochs,
                    cosine_t_max=cosine_t_max,
                    patience=patience,
                    batch_size=batch_size,
                    lr=lr,
                    weight_decay=weight_decay,
                    seed=seed,
                    device=device,
                    run_dir=run_dir,
                    wsi_dir=cohort_ws / f"wsi_{mod}",
                )
                bundles[(mod, bb)] = bundle
                bb_entry["by_modality"][mod] = bundle["report"]

                # Paired Wilcoxon deep vs ridge_cv within modality
                ridge_r = bundle["eval_dfs"]["ridge_cv_tuned"]["pearson_r"].values
                bb_entry["paired_comparisons"][f"{mod}_deep_vs_ridge_cv"] = {
                    m: _safe_wilcoxon(bundle["eval_dfs"][m]["pearson_r"].values, ridge_r)
                    for m in deep_models
                }

            if "frozen" in modalities and "ffpe" in modalities:
                f_b = bundles[("frozen", bb)]
                x_b = bundles[("ffpe", bb)]
                eval_models = ["ridge_cv_tuned", "elastic_net_regression", *deep_models]

                bb_entry["paired_comparisons"]["frozen_vs_ffpe"] = {
                    m: _safe_wilcoxon(
                        f_b["eval_dfs"][m]["pearson_r"].values,
                        x_b["eval_dfs"][m]["pearson_r"].values,
                    )
                    for m in eval_models
                }

                # Cross-modality transfer
                bb_entry["cross_modality"] = {
                    "frozen_to_ffpe": _evaluate_cross_modality_pair(
                        f_b, x_b, full_expr_df, target_genes, target_gene_names, target_gene_types,
                        max_patches=max_patches, batch_size=batch_size, seed=seed, device=device,
                    ),
                    "ffpe_to_frozen": _evaluate_cross_modality_pair(
                        x_b, f_b, full_expr_df, target_genes, target_gene_names, target_gene_types,
                        max_patches=max_patches, batch_size=batch_size, seed=seed, device=device,
                    ),
                }

                # Paired Frozen + FFPE 50/50 ensemble
                assert [r["patient_barcode"] for r in f_b["test_records"]] == [
                    r["patient_barcode"] for r in x_b["test_records"]
                ], "Paired ensemble requires identical ordered test patients."
                ens_out: Dict[str, Any] = {}
                Y_test = f_b["Y_test"]
                for m in eval_models:
                    ens_preds = 0.5 * (f_b["test_preds"][m] + x_b["test_preds"][m])
                    df_ens = evaluate_model_predictions(
                        ens_preds, Y_test, target_genes, target_gene_names, target_gene_types
                    )
                    ens_sum = summarize_eval_df(df_ens)
                    ens_sum["vs_ffpe_wilcoxon"] = _safe_wilcoxon(
                        df_ens["pearson_r"].values, x_b["eval_dfs"][m]["pearson_r"].values
                    )
                    ens_sum["vs_frozen_wilcoxon"] = _safe_wilcoxon(
                        df_ens["pearson_r"].values, f_b["eval_dfs"][m]["pearson_r"].values
                    )
                    ens_out[m] = ens_sum
                bb_entry["paired_frozen_ffpe_ensemble"] = ens_out

            cohort_entry["by_backbone"][bb] = bb_entry

        if "resnet50" in backbones and "phikon" in backbones:
            eval_models = ["ridge_cv_tuned", "elastic_net_regression", *deep_models]
            for mod in modalities:
                ph_dfs = bundles[(mod, "phikon")]["eval_dfs"]
                rn_dfs = bundles[(mod, "resnet50")]["eval_dfs"]
                cohort_entry["phikon_vs_resnet50"][mod] = {
                    m: _safe_wilcoxon(ph_dfs[m]["pearson_r"].values, rn_dfs[m]["pearson_r"].values)
                    for m in eval_models
                }

        full_summary["cohorts"][key] = cohort_entry

    summary_path = out_path / "multitissue_benchmark_summary.json"
    summary_path.write_text(json.dumps(full_summary, indent=2) + "\n", encoding="utf-8")
    logger.info("Saved full multi-tissue benchmark summary to %s", summary_path)
    return full_summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="PathoTx-Bench Multi-Tissue LUAD/BRCA Pipeline")
    parser.add_argument("--mode", required=True, choices=["prepare", "extract", "benchmark"])
    parser.add_argument("--manifests-dir", type=Path, default=PROJECT_ROOT / "manifests")
    parser.add_argument("--raw-root", type=Path, default=DEFAULT_RAW_ROOT)
    parser.add_argument("--workspace-root", type=Path, default=DEFAULT_WORKSPACE_ROOT)
    parser.add_argument("--results-splits-dir", type=Path, default=PROJECT_ROOT / "splits/multitissue")
    parser.add_argument("--cohort", type=str, default="luad", help="Single cohort for --mode extract.")
    parser.add_argument("--cohorts", type=str, default="luad,brca", help="Comma-separated cohorts.")
    parser.add_argument("--modality", type=str, default="frozen", choices=["frozen", "ffpe"])
    parser.add_argument("--modalities", type=str, default="frozen,ffpe")
    parser.add_argument("--backbones", type=str, default="resnet50,phikon")
    parser.add_argument("--deep-models", type=str, default=",".join(DEFAULT_DEEP_MODELS))
    parser.add_argument("--tile-size", type=int, default=512)
    parser.add_argument("--step", type=int, default=512)
    parser.add_argument("--max-patches-per-slide", type=int, default=1024)
    parser.add_argument("--target-mpp", type=float, default=0.5)
    parser.add_argument("--extract-batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--max-slides", type=int, default=None)
    parser.add_argument("--n-genes", type=int, default=1000)
    parser.add_argument("--max-patches", type=int, default=512)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--cosine-t-max", type=int, default=100)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "results/multitissue_v1")
    args = parser.parse_args(argv)

    cohorts = [c.strip().lower() for c in args.cohorts.split(",") if c.strip()]
    modalities = [m.strip().lower() for m in args.modalities.split(",") if m.strip()]
    backbones = [b.strip() for b in args.backbones.split(",") if b.strip()]
    deep_models = [d.strip() for d in args.deep_models.split(",") if d.strip()]

    if args.mode == "prepare":
        prepare_multitissue_workspace(
            manifests_dir=args.manifests_dir,
            raw_root=args.raw_root,
            workspace_root=args.workspace_root,
            results_splits_dir=args.results_splits_dir,
            seed=args.seed,
            cohorts=cohorts,
        )
    elif args.mode == "extract":
        cohort_ws = args.workspace_root / args.cohort.lower()
        extract_dual_backbone_features(
            wsi_dir=cohort_ws / f"wsi_{args.modality}",
            out_root=cohort_ws / f"features_{args.modality}",
            backbones=backbones,
            tile_size=args.tile_size,
            step=args.step,
            max_patches_per_slide=args.max_patches_per_slide,
            batch_size=args.extract_batch_size,
            target_mpp=args.target_mpp,
            num_workers=args.num_workers,
            device_str=args.device,
            use_amp=not args.no_amp,
            max_slides=args.max_slides,
        )
    elif args.mode == "benchmark":
        run_paired_multitissue_benchmark(
            manifests_dir=args.manifests_dir,
            workspace_root=args.workspace_root,
            out_dir=args.out_dir,
            cohorts=cohorts,
            modalities=modalities,
            backbones=backbones,
            deep_models=deep_models,
            n_genes=args.n_genes,
            max_patches=args.max_patches,
            epochs=args.epochs,
            cosine_t_max=args.cosine_t_max,
            patience=args.patience,
            batch_size=args.batch_size,
            lr=args.lr,
            weight_decay=args.weight_decay,
            seed=args.seed,
            device_str=args.device,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
