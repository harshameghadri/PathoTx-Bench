#!/usr/bin/env python3
"""
Sprint 3 COAD-120 3-Backbone Exact-Coordinate Parity & 5-Fold TSS GroupKFold Pipeline.

Implements three resumable, strictly zero-leakage stages on the deterministic
120-patient TCGA-COAD Primary Tumor cohort (84 train / 18 val / 18 test):
  1. extract:     Extract 768D non-pathology SSL control embeddings (facebook/dinov2-base)
                  over the exact saved 192 coordinates and read_size per slide from phikon H5s.
  2. parity:      Align exact coordinates across resnet50 (filtered strictly to phikon coords),
                  dinov2, and phikon; evaluate all 7 canonical models per backbone with
                  train-only float64 patch scaling, train-only top-1000 protein-coding (+IGKC
                  +curated panel) gene selection, full calibration, patient bootstrap 95% CIs,
                  and paired patient-swap tests.
  3. group_kfold: Run 5-fold unseen-hospital TSS GroupKFold across all 3 backbones with
                  strictly disjoint inner_train_tss / inner_val_tss / held_out_tss for
                  ridge_cv_tuned, gated_attention_mil, and edge_aware_transformer.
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
from sklearn.model_selection import GroupKFold
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset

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


_configure_cache_env()

from scripts.extract_wsi_features_direct import (  # noqa: E402
    read_patches_parallel,
    run_batched_inference,
)
from scripts.run_full_cohort_training import (  # noqa: E402
    CURATED_BIOLOGICAL_PANEL,
    _unpack_bag_batch,
    collate_bag,
    compute_fast_median_pearson,
    evaluate_model_predictions,
    extract_tss_code,
    forward_deep_batch,
    initialize_output_bias,
    instantiate_deep_model,
    load_candidate_expression_matrix,
    select_target_genes_zero_leakage,
    summarize_eval_df,
)
from scripts.run_phikon_benchmark import HYPOTHESIS_DOMAINS  # noqa: E402
from scripts.run_sprint2_controls import _split_outer_train_by_hospital  # noqa: E402
from src.models.foundation_models import load_foundation_extractor  # noqa: E402
from src.models.linear_baselines import LinearBaseline  # noqa: E402
from src.models.loss_functions import HybridMSEPearsonLoss  # noqa: E402
from src.models.spatial_graph_models import (  # noqa: E402
    EdgeAwareSpatialTransformer,
    PatchGCNRegressor,
)
from src.stats_eval import (  # noqa: E402
    compute_calibration_metrics,
    paired_patient_bootstrap_and_swap,
    patient_bootstrap_ci,
)
from src.utils import set_random_seeds  # noqa: E402

DINOV2_HF_ID = "facebook/dinov2-base"
BACKBONE_ORDER: Tuple[str, ...] = ("resnet50", "dinov2", "phikon")
BACKBONE_DIMS: Dict[str, int] = {"resnet50": 2048, "dinov2": 768, "phikon": 768}
BACKBONE_LABELS: Dict[str, str] = {
    "resnet50": "ImageNet ResNet-50 (2048D)",
    "dinov2": "Meta DINOv2-Base (ViT-B/14, 768D)",
    "phikon": "Owkin Phikon (ViT-B/16, 768D)",
}

PARITY_MODELS: Tuple[str, ...] = (
    "ridge_alpha10",
    "ridge_cv_tuned",
    "elastic_net",
    "gated_attention_mil",
    "foundation_lora_adapter",
    "edge_aware_transformer",
    "patch_gcn_network",
)
LINEAR_MODELS: Tuple[str, ...] = ("ridge_alpha10", "ridge_cv_tuned", "elastic_net")
DEEP_MODELS: Tuple[str, ...] = (
    "gated_attention_mil",
    "foundation_lora_adapter",
    "edge_aware_transformer",
    "patch_gcn_network",
)
GROUP_KFOLD_MODELS: Tuple[str, ...] = (
    "ridge_cv_tuned",
    "gated_attention_mil",
    "edge_aware_transformer",
)


def setup_logging() -> logging.Logger:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - [%(levelname)s] - %(message)s",
    )
    return logging.getLogger("PathoTx-Sprint3-COADParity")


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


def _atomic_write_slide_h5(
    h5_out_path: Path,
    feats_np: np.ndarray,
    coords_np: np.ndarray,
    attrs: Dict[str, Any],
) -> None:
    h5_out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = h5_out_path.with_suffix(".h5.tmp")
    with h5py.File(tmp_path, "w") as hf:
        hf.create_dataset(
            "features",
            data=np.asarray(feats_np, dtype=np.float32),
            compression="gzip",
            compression_opts=4,
        )
        hf.create_dataset(
            "coordinates",
            data=np.asarray(coords_np, dtype=np.int32),
            compression="gzip",
            compression_opts=4,
        )
        for key, val in attrs.items():
            if val is not None:
                hf.attrs[key] = val
    os.replace(tmp_path, h5_out_path)


def _cleanup_gpu() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _drop_last_for_singleton(n_samples: int, batch_size: int) -> bool:
    return bool(n_samples > batch_size and (n_samples % batch_size == 1))


def _resolve_slide_h5_dir(path: Path) -> Path:
    """Support passing either `<dir>/slide_features` or `<dir>` containing `slide_features/`."""
    p = Path(path)
    sub = p / "slide_features"
    if sub.is_dir() and not any(p.glob("*.h5")):
        return sub
    return p


def load_cohort_manifest(manifest_csv: Path) -> pd.DataFrame:
    """Load and validate COAD-120 manifest with patient-disjoint train/val/test splits."""
    if not Path(manifest_csv).is_file():
        raise FileNotFoundError(f"Cohort manifest CSV not found: {manifest_csv}")
    df = pd.read_csv(manifest_csv)
    required_cols = {"patient_barcode", "rna_filename", "split"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Manifest {manifest_csv} missing required columns: {sorted(missing)}")

    df = df.copy()
    if "slide_stem" not in df.columns:
        if "wsi_filename" not in df.columns:
            raise ValueError(f"Manifest {manifest_csv} requires 'slide_stem' or 'wsi_filename'.")
        df["slide_stem"] = df["wsi_filename"].astype(str).apply(lambda s: Path(s).stem)
    else:
        df["slide_stem"] = df["slide_stem"].astype(str)

    if "wsi_filename" not in df.columns:
        df["wsi_filename"] = df["slide_stem"].apply(lambda s: f"{s}.svs")
    else:
        df["wsi_filename"] = df["wsi_filename"].astype(str)

    df["patient_barcode"] = df["patient_barcode"].astype(str)
    df["rna_filename"] = df["rna_filename"].astype(str)
    df["split"] = df["split"].astype(str).str.strip().str.lower()

    if df["patient_barcode"].nunique() != len(df):
        raise ValueError("Manifest contains duplicate patient_barcode rows.")
    if set(df["split"].unique()) != {"train", "val", "test"}:
        raise ValueError(f"Manifest splits must cover train/val/test; found {sorted(df['split'].unique())}")

    return df.reset_index(drop=True)


def _read_h5_bag_raw(h5_path: Path) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Read (features, coordinates, attrs) from an H5 slide bag with finite/shape guards."""
    if not Path(h5_path).is_file():
        raise FileNotFoundError(f"Missing H5 feature bag: {h5_path}")
    with h5py.File(h5_path, "r") as hf:
        if "features" not in hf:
            raise KeyError(f"{h5_path}: missing 'features' dataset")
        coord_key = "coordinates" if "coordinates" in hf else ("coords" if "coords" in hf else None)
        if coord_key is None:
            raise KeyError(f"{h5_path}: missing 'coordinates'/'coords' dataset")
        feats = np.asarray(hf["features"][:], dtype=np.float32)
        coords = np.asarray(hf[coord_key][:], dtype=np.int32)
        attrs = {k: hf.attrs[k] for k in hf.attrs.keys()}

    if feats.ndim != 2 or feats.shape[0] == 0:
        raise ValueError(f"{h5_path}: expected non-empty 2D features, got {feats.shape}")
    if coords.ndim != 2 or coords.shape != (feats.shape[0], 2):
        raise ValueError(f"{h5_path}: expected coords shape ({feats.shape[0]}, 2), got {coords.shape}")
    if not np.isfinite(feats).all():
        raise ValueError(f"{h5_path}: non-finite values detected in features")
    return feats, coords, attrs


def _read_h5_coords_and_attrs(h5_path: Path) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Read reference coordinates and attributes without loading full embedding matrix."""
    if not Path(h5_path).is_file():
        raise FileNotFoundError(f"Missing reference Phikon H5 bag: {h5_path}")
    with h5py.File(h5_path, "r") as hf:
        coord_key = "coordinates" if "coordinates" in hf else ("coords" if "coords" in hf else None)
        if coord_key is None:
            raise KeyError(f"{h5_path}: missing 'coordinates'/'coords' dataset")
        coords = np.asarray(hf[coord_key][:], dtype=np.int32)
        attrs = {k: hf.attrs[k] for k in hf.attrs.keys()}
    if coords.ndim != 2 or coords.shape[0] == 0 or coords.shape[1] != 2:
        raise ValueError(f"{h5_path}: expected non-empty (N, 2) coordinates, got {coords.shape}")
    return coords, attrs


def _resolve_read_size_from_attrs(attrs: Dict[str, Any], default_tile_size: int = 512) -> int:
    """Resolve Level-0 patch read size from H5 attrs, falling back to tile_size=512."""
    for key in ("read_size", "tile_size"):
        raw = attrs.get(key)
        if raw is None:
            continue
        try:
            val = float(raw)
            if np.isfinite(val) and val > 0:
                return max(1, int(round(val)))
        except (TypeError, ValueError):
            continue
    return int(default_tile_size)


def _dinov2_h5_matches_coords(
    h5_path: Path,
    expected_coords: np.ndarray,
    expected_dim: int = 768,
) -> bool:
    """Check whether an existing DINOv2 H5 file is valid, finite, and exact-coordinate aligned."""
    if not h5_path.is_file():
        return False
    try:
        feats, coords, _ = _read_h5_bag_raw(h5_path)
        return (
            feats.shape == (len(expected_coords), expected_dim)
            and np.array_equal(coords, expected_coords)
        )
    except Exception:
        return False


def extract_dinov2_for_manifest(
    manifest_df: pd.DataFrame,
    wsi_dir: Path,
    phikon_dir: Path,
    dinov2_dir: Path,
    out_dir: Path,
    device: torch.device,
    batch_size: int = 128,
    num_workers: int = 8,
    tile_size: int = 512,
    no_resume: bool = False,
    max_slides: Optional[int] = None,
    extractor_loader: Callable[..., Any] = load_foundation_extractor,
    patch_reader: Callable[..., Tuple[List[Any], List[List[int]]]] = read_patches_parallel,
    logger: Optional[logging.Logger] = None,
) -> Dict[str, Any]:
    """
    Extract 768D facebook/dinov2-base embeddings over the exact saved coordinates
    and read_size attr (fallback tile_size=512) from phikon-dir/<stem>.h5.
    """
    logger = logger or setup_logging()
    phikon_h5_dir = _resolve_slide_h5_dir(Path(phikon_dir))
    dinov2_h5_dir = Path(dinov2_dir)
    dinov2_h5_dir.mkdir(parents=True, exist_ok=True)
    wsi_root = Path(wsi_dir)

    work_df = manifest_df.head(max_slides) if max_slides is not None else manifest_df
    n_total = len(work_df)
    resumed_count = 0
    extracted_count = 0
    patch_counts: List[int] = []
    extractor = None
    t_start = time.time()

    try:
        for idx, (_, row) in enumerate(work_df.iterrows(), start=1):
            stem = str(row["slide_stem"])
            wsi_fn = str(row.get("wsi_filename", f"{stem}.svs"))
            ph_h5 = phikon_h5_dir / f"{stem}.h5"
            out_h5 = dinov2_h5_dir / f"{stem}.h5"

            ref_coords, ph_attrs = _read_h5_coords_and_attrs(ph_h5)
            read_size = _resolve_read_size_from_attrs(ph_attrs, default_tile_size=tile_size)

            if not no_resume and _dinov2_h5_matches_coords(out_h5, ref_coords, expected_dim=BACKBONE_DIMS["dinov2"]):
                resumed_count += 1
                patch_counts.append(int(len(ref_coords)))
                if idx == 1 or idx % 20 == 0 or idx == n_total:
                    logger.info("[extract %d/%d] Resumed cached DINOv2 H5: %s (%d patches)", idx, n_total, stem, len(ref_coords))
                continue

            if extractor is None:
                logger.info("Loading %s via load_foundation_extractor on %s...", DINOV2_HF_ID, device)
                extractor = extractor_loader(DINOV2_HF_ID, device=device)
                if int(extractor.feature_dim) != BACKBONE_DIMS["dinov2"]:
                    raise ValueError(
                        f"Expected {BACKBONE_DIMS['dinov2']}D embeddings from {DINOV2_HF_ID}, got {extractor.feature_dim}"
                    )

            wsi_path = wsi_root / f"{stem}.svs"
            if not wsi_path.is_file():
                wsi_path = wsi_root / wsi_fn
            if not wsi_path.is_file():
                raise FileNotFoundError(f"WSI file not found for slide {stem} in {wsi_root}")

            coords_tuples = [(int(x), int(y)) for x, y in ref_coords]
            imgs, valid_xy = patch_reader(
                wsi_path=wsi_path,
                coords=coords_tuples,
                tile_size=tile_size,
                num_workers=num_workers,
                filter_blur=False,
                read_size=read_size,
            )
            valid_coords_np = np.asarray(valid_xy, dtype=np.int32)
            if len(imgs) != len(ref_coords) or not np.array_equal(valid_coords_np, ref_coords):
                raise RuntimeError(
                    f"Exact coordinate read mismatch for {stem}: expected {len(ref_coords)} coords, got {len(valid_coords_np)}"
                )

            feats_np = run_batched_inference(
                extractor=extractor,
                images=imgs,
                batch_size=batch_size,
                device=device,
                use_amp=True,
            ).astype(np.float32, copy=False)

            if feats_np.shape != (len(ref_coords), extractor.feature_dim) or not np.isfinite(feats_np).all():
                raise RuntimeError(f"Invalid extracted DINOv2 features for {stem}: shape={feats_np.shape}")

            attrs_out: Dict[str, Any] = {
                "slide_id": stem,
                "n_patches": int(len(ref_coords)),
                "feature_dim": int(extractor.feature_dim),
                "backbone": str(getattr(extractor, "model_id", DINOV2_HF_ID)),
                "tile_size": int(tile_size),
                "read_size": int(read_size),
            }
            for opt_key in ("mpp_x", "objective_power", "target_mpp"):
                if opt_key in ph_attrs:
                    try:
                        val = float(ph_attrs[opt_key])
                        attrs_out[opt_key] = val
                    except (TypeError, ValueError):
                        pass

            _atomic_write_slide_h5(out_h5, feats_np, valid_coords_np, attrs_out)
            extracted_count += 1
            patch_counts.append(int(len(ref_coords)))
            if idx == 1 or idx % 10 == 0 or idx == n_total:
                logger.info(
                    "[extract %d/%d] Extracted %s: %d x %dD (read_size=%d -> %d)",
                    idx, n_total, stem, len(ref_coords), extractor.feature_dim, read_size, tile_size,
                )
    finally:
        if extractor is not None:
            del extractor
            _cleanup_gpu()

    summary = {
        "model_id": DINOV2_HF_ID,
        "n_slides": int(n_total),
        "extracted_count": int(extracted_count),
        "resumed_count": int(resumed_count),
        "total_patches": int(sum(patch_counts)),
        "batch_size": int(batch_size),
        "tile_size": int(tile_size),
        "elapsed_seconds": round(time.time() - t_start, 2),
        "dinov2_dir": str(dinov2_h5_dir),
    }
    _atomic_write_json(Path(out_dir) / "dinov2_extraction_summary.json", summary)
    return summary


def align_bag_to_reference_coords(
    feats: np.ndarray,
    coords: np.ndarray,
    ref_coords: np.ndarray,
    stem: str,
    backbone: str,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Strictly filter and reorder a slide bag `(feats, coords)` so its coordinates
    match `ref_coords` 1-to-1 in exact patch order.
    """
    if np.array_equal(coords, ref_coords):
        return feats, coords

    coord_to_idx: Dict[Tuple[int, int], int] = {}
    for row_idx, (x, y) in enumerate(coords):
        coord_to_idx.setdefault((int(x), int(y)), row_idx)

    selected_indices: List[int] = []
    missing_coords: List[Tuple[int, int]] = []
    for x_ref, y_ref in ref_coords:
        key = (int(x_ref), int(y_ref))
        if key not in coord_to_idx:
            missing_coords.append(key)
        else:
            selected_indices.append(coord_to_idx[key])

    if missing_coords:
        raise ValueError(
            f"Coordinate mismatch for {stem} ({backbone}): {len(missing_coords)}/{len(ref_coords)} "
            f"reference coordinates missing (sample={missing_coords[:3]})"
        )

    idx_arr = np.asarray(selected_indices, dtype=np.int64)
    aligned_feats = np.asarray(feats[idx_arr], dtype=np.float32)
    aligned_coords = np.asarray(coords[idx_arr], dtype=np.int32)
    if not np.array_equal(aligned_coords, ref_coords):
        raise AssertionError(f"Post-alignment coordinate mismatch for {stem} ({backbone})")
    return aligned_feats, aligned_coords


def load_aligned_3backbone_bags(
    manifest_df: pd.DataFrame,
    phikon_dir: Path,
    dinov2_dir: Path,
    resnet50_dir: Path,
    logger: Optional[logging.Logger] = None,
) -> Tuple[Dict[str, Dict[str, np.ndarray]], Dict[str, np.ndarray], Dict[str, Any]]:
    """
    Load Phikon (768D), DINOv2 (768D), and ResNet-50 (2048D) slide bags while strictly
    filtering/aligning all 3 bags per slide to the exact saved coordinates in Phikon H5.
    """
    ph_dir = _resolve_slide_h5_dir(Path(phikon_dir))
    dn_dir = _resolve_slide_h5_dir(Path(dinov2_dir))
    rn_dir = _resolve_slide_h5_dir(Path(resnet50_dir))

    bags_by_backbone: Dict[str, Dict[str, np.ndarray]] = {b: {} for b in BACKBONE_ORDER}
    coords_by_patient: Dict[str, np.ndarray] = {}
    patch_counts: List[int] = []

    for _, row in manifest_df.iterrows():
        pid = str(row["patient_barcode"])
        stem = str(row["slide_stem"])

        ph_feats, ph_coords, _ = _read_h5_bag_raw(ph_dir / f"{stem}.h5")
        if ph_feats.shape[1] != BACKBONE_DIMS["phikon"]:
            raise ValueError(f"{stem} (phikon): expected {BACKBONE_DIMS['phikon']}D, got {ph_feats.shape[1]}D")

        dn_feats_raw, dn_coords_raw, _ = _read_h5_bag_raw(dn_dir / f"{stem}.h5")
        if dn_feats_raw.shape[1] != BACKBONE_DIMS["dinov2"]:
            raise ValueError(f"{stem} (dinov2): expected {BACKBONE_DIMS['dinov2']}D, got {dn_feats_raw.shape[1]}D")
        if len(dn_coords_raw) != len(ph_coords):
            raise ValueError(
                f"{stem} (dinov2): expected exact {len(ph_coords)} patches matching Phikon, got {len(dn_coords_raw)}"
            )
        dn_feats, dn_coords = align_bag_to_reference_coords(
            dn_feats_raw, dn_coords_raw, ph_coords, stem=stem, backbone="dinov2"
        )

        rn_feats_raw, rn_coords_raw, _ = _read_h5_bag_raw(rn_dir / f"{stem}.h5")
        if rn_feats_raw.shape[1] != BACKBONE_DIMS["resnet50"]:
            raise ValueError(f"{stem} (resnet50): expected {BACKBONE_DIMS['resnet50']}D, got {rn_feats_raw.shape[1]}D")
        rn_feats, rn_coords = align_bag_to_reference_coords(
            rn_feats_raw, rn_coords_raw, ph_coords, stem=stem, backbone="resnet50"
        )

        assert np.array_equal(ph_coords, dn_coords) and np.array_equal(ph_coords, rn_coords)
        bags_by_backbone["phikon"][pid] = ph_feats
        bags_by_backbone["dinov2"][pid] = dn_feats
        bags_by_backbone["resnet50"][pid] = rn_feats
        coords_by_patient[pid] = ph_coords.astype(np.float32)
        patch_counts.append(int(len(ph_coords)))

    audit = {
        "n_patients": int(len(manifest_df)),
        "total_patches": int(sum(patch_counts)),
        "min_patches_per_slide": int(min(patch_counts)) if patch_counts else 0,
        "max_patches_per_slide": int(max(patch_counts)) if patch_counts else 0,
        "exact_3backbone_coordinate_parity": True,
        "dims_by_backbone": dict(BACKBONE_DIMS),
    }
    if logger:
        logger.info(
            "Verified 1-to-1 coordinate parity across 3 backbones for %d slides (%d total patches, min=%d, max=%d)",
            audit["n_patients"], audit["total_patches"], audit["min_patches_per_slide"], audit["max_patches_per_slide"],
        )
    return bags_by_backbone, coords_by_patient, audit


def compute_aligned_patch_normalization_stats(
    bags: Dict[str, np.ndarray],
    train_pids: Sequence[str],
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute exact patch-level feature mean and std in float64 strictly over train_pids."""
    if not train_pids:
        raise ValueError("Cannot compute patch normalization stats from empty train_pids.")

    sum_x: Optional[np.ndarray] = None
    sum_x2: Optional[np.ndarray] = None
    total_patches = 0

    for pid in train_pids:
        feats = np.asarray(bags[pid], dtype=np.float64)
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
        raise ValueError("No patches found across train_pids when computing normalization stats.")

    feat_mean_64 = sum_x / float(total_patches)
    feat_var_64 = np.maximum(sum_x2 / float(total_patches) - feat_mean_64 ** 2, 0.0)
    feat_mean = feat_mean_64.astype(np.float32)
    feat_std = np.clip(np.sqrt(feat_var_64), 1e-6, None).astype(np.float32)
    return feat_mean, feat_std


class AlignedBagDataset(Dataset):
    """
    In-memory Dataset yielding `(feats, expr, patient_id, coords, slide_ids)` 5-tuples
    compatible with `collate_bag` and `forward_deep_batch` using aligned bags and
    strictly train-only patch standardization.
    """

    def __init__(
        self,
        patient_ids: Sequence[str],
        bags: Dict[str, np.ndarray],
        coords_by_patient: Dict[str, np.ndarray],
        expression_df: pd.DataFrame,
        feat_mean: np.ndarray,
        feat_std: np.ndarray,
    ):
        self.patient_ids = [str(p) for p in patient_ids]
        self.bags = bags
        self.coords_by_patient = coords_by_patient
        self.expression_df = expression_df
        self.feat_mean = np.asarray(feat_mean, dtype=np.float32)
        self.feat_std = np.clip(np.asarray(feat_std, dtype=np.float32), 1e-6, None)

    def __len__(self) -> int:
        return len(self.patient_ids)

    def __getitem__(
        self, idx: int
    ) -> Tuple[torch.Tensor, torch.Tensor, str, torch.Tensor, torch.Tensor]:
        pid = self.patient_ids[idx]
        feats = (np.asarray(self.bags[pid], dtype=np.float32) - self.feat_mean) / self.feat_std
        coords = np.asarray(self.coords_by_patient[pid], dtype=np.float32)
        expr = np.asarray(self.expression_df[pid].values, dtype=np.float32)
        slide_ids = np.zeros(len(feats), dtype=np.int64)
        return (
            torch.from_numpy(np.array(feats, dtype=np.float32, copy=True)),
            torch.from_numpy(np.array(expr, dtype=np.float32, copy=True)),
            pid,
            torch.from_numpy(np.array(coords, dtype=np.float32, copy=True)),
            torch.from_numpy(np.array(slide_ids, dtype=np.int64, copy=True)),
        )


def _predict_deep_loader(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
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
            all_preds.append(preds.detach().cpu().numpy())
            all_targets.append(targets.numpy())
    return np.vstack(all_preds), np.vstack(all_targets)


def fit_and_predict_linear_model(
    model_name: str,
    X_train: np.ndarray,
    Y_train: np.ndarray,
    X_val: np.ndarray,
    Y_val: np.ndarray,
    X_test: np.ndarray,
    smoke_test: bool = False,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Fit a canonical linear baseline strictly without test leakage and predict on test."""
    t0 = time.time()
    meta: Dict[str, Any] = {}

    if model_name == "ridge_alpha10":
        model = LinearBaseline(model_type="ridge", alpha=10.0, normalize_features=True)
        model.fit(X_train, Y_train)
        meta["fit_split"] = "train"
        meta["best_params"] = {"alpha": 10.0}
    elif model_name == "ridge_cv_tuned":
        model = LinearBaseline(
            model_type="ridge_cv",
            alphas=np.logspace(-1, 5, 25),
            normalize_features=True,
        )
        model.fit(X_train, Y_train)
        meta["fit_split"] = "train_gcv"
        if getattr(model, "multi_model", None) is not None and hasattr(model.multi_model, "alpha_"):
            alpha_arr = np.asarray(model.multi_model.alpha_, dtype=np.float64)
            meta["best_params"] = {
                "alpha_median": float(np.median(alpha_arr)),
                "alpha_min": float(np.min(alpha_arr)),
                "alpha_max": float(np.max(alpha_arr)),
            }
    elif model_name == "elastic_net":
        grid = (
            [{"alpha": 0.1, "l1_ratio": 0.5}, {"alpha": 0.05, "l1_ratio": 0.2}]
            if smoke_test
            else [
                {"alpha": a, "l1_ratio": l1}
                for a in (0.01, 0.05, 0.1, 0.2, 0.5)
                for l1 in (0.2, 0.5)
            ]
        )
        model = LinearBaseline(model_type="elastic_net", max_iter=3000, normalize_features=True)
        model.fit_with_validation(X_train, Y_train, X_val, Y_val, param_grid=grid)
        meta["fit_split"] = "train_val_tuned"
        if getattr(model, "best_params_", None) is not None:
            meta["best_params"] = model.best_params_
        if getattr(model, "best_val_score_", None) is not None:
            meta["best_val_median_r"] = float(model.best_val_score_)
    else:
        raise ValueError(f"Unsupported linear model: {model_name}")

    preds = model.predict(X_test).astype(np.float32)
    meta["training_seconds"] = round(time.time() - t0, 2)
    return preds, meta


def train_and_eval_deep_parity_model(
    model_name: str,
    feature_dim: int,
    n_genes: int,
    train_ds: AlignedBagDataset,
    val_ds: AlignedBagDataset,
    test_ds: AlignedBagDataset,
    y_train_mean: np.ndarray,
    device: torch.device,
    epochs: int = 45,
    batch_size: int = 21,
    lr: float = 3e-4,
    weight_decay: float = 1e-3,
    seed: int = 42,
    label: str = "model",
    logger: Optional[logging.Logger] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Train one canonical deep architecture using HybridMSEPearsonLoss in FP32,
    CosineAnnealingLR(T_max=epochs), drop_last singleton guard, and CPU-cloned
    best-validation checkpoint selection.
    """
    set_random_seeds(seed)
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        drop_last=_drop_last_for_singleton(len(train_ds), batch_size),
        collate_fn=collate_bag,
        generator=generator,
    )
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_bag)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_bag)

    model, model_config = instantiate_deep_model(model_name, feature_dim, n_genes)
    initialize_output_bias(model, y_train_mean)
    model = model.to(device)

    criterion = HybridMSEPearsonLoss(lambda_mse=0.25, lambda_corr=0.75)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=1e-6)
    use_ckpt = isinstance(model, (EdgeAwareSpatialTransformer, PatchGCNRegressor))

    best_val_r = -float("inf")
    best_epoch = 0
    best_state: Optional[Dict[str, torch.Tensor]] = None
    t0 = time.time()

    try:
        for epoch in range(1, epochs + 1):
            model.train()
            train_losses: List[float] = []
            for batch in train_loader:
                feats_list, targets, _, coords_list, slide_ids_list = _unpack_bag_batch(batch)
                targets_dev = targets.to(device)
                optimizer.zero_grad()
                preds = forward_deep_batch(
                    model,
                    feats_list,
                    coords_list,
                    device,
                    use_checkpoint=use_ckpt,
                    slide_ids_list=slide_ids_list,
                )
                loss = criterion(preds.float(), targets_dev.float())
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                train_losses.append(float(loss.item()))

            scheduler.step()

            val_preds, val_targets = _predict_deep_loader(model, val_loader, device)
            val_r = compute_fast_median_pearson(val_preds, val_targets)
            if val_r > best_val_r or best_state is None:
                best_val_r = float(val_r)
                best_epoch = int(epoch)
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

            if logger and (epoch == 1 or epoch % 15 == 0 or epoch == epochs):
                avg_tr = float(np.mean(train_losses)) if train_losses else 0.0
                logger.info(
                    "   [%s] Ep %02d/%02d | TrLoss=%.4f | ValMedR=%.4f (Best=%.4f @ Ep%d)",
                    label, epoch, epochs, avg_tr, val_r, best_val_r, best_epoch,
                )

        if best_state is not None:
            model.load_state_dict(best_state)
        test_preds, _ = _predict_deep_loader(model, test_loader, device)
        elapsed = round(time.time() - t0, 2)
        meta = {
            "best_val_median_r": float(best_val_r),
            "best_epoch": int(best_epoch),
            "epochs": int(epochs),
            "cosine_t_max": int(max(1, epochs)),
            "training_seconds": elapsed,
            "model_config": model_config,
            "fit_split": "train_early_stop_val",
        }
        return test_preds.astype(np.float32), meta
    finally:
        del model, optimizer, scheduler, best_state
        _cleanup_gpu()


def _summarize_parity_metrics(
    preds: np.ndarray,
    targets: np.ndarray,
    gene_ids: List[str],
    gene_names: List[str],
    gene_types: List[str],
    n_boot: int,
    seed: int,
    include_domains_and_boot: bool = True,
) -> Tuple[Dict[str, Any], pd.DataFrame]:
    """Compute one-sided Pearson/Spearman, BH-FDR q<0.05, full calibration, and optional patient CIs."""
    df_eval = evaluate_model_predictions(preds, targets, gene_ids, gene_names, gene_types)
    summ = summarize_eval_df(df_eval)
    calib = compute_calibration_metrics(preds, targets)

    merged: Dict[str, Any] = {
        "mean_pearson_r": float(summ["mean_pearson_r"]),
        "median_pearson_r": float(summ["median_pearson_r"]),
        "mean_spearman_rho": float(summ["mean_spearman_rho"]),
        "median_spearman_rho": float(summ["median_spearman_rho"]),
        "significant_genes_fdr05": int(summ["significant_genes_fdr05"]),
        "significant_genes_pearson_fdr05": int(summ["significant_genes_pearson_fdr05"]),
        "genes_pearson_gt_025": int((df_eval["pearson_r"] > 0.25).sum()),
        "genes_pearson_gt_040": int((df_eval["pearson_r"] > 0.40).sum()),
        "mean_r2": float(calib["mean_r2"]),
        "median_r2": float(calib["median_r2"]),
        "pct_r2_gt_0": float(calib["pct_r2_gt_0"]),
        "mean_mse": float(calib["mean_mse"]),
        "median_mse": float(calib["median_mse"]),
        "mean_mae": float(summ["mean_mae"]),
        "median_ols_slope": float(calib["median_ols_slope"]),
        "mean_ols_slope": float(calib["mean_ols_slope"]),
    }

    if include_domains_and_boot:
        boot = patient_bootstrap_ci(preds, targets, n_boot=n_boot, seed=seed)
        merged.update({
            "boot_point_median_r": float(boot["point_median_r"]),
            "boot_ci95_low": float(boot["ci95_low"]),
            "boot_ci95_high": float(boot["ci95_high"]),
            "boot_se_median_r": float(boot["boot_se_median_r"]),
            "boot_mean_ci95_low": float(boot["mean_ci95_low"]),
            "boot_mean_ci95_high": float(boot["mean_ci95_high"]),
        })

        name_to_row = df_eval.set_index("gene_name")
        hyp_domains: Dict[str, Any] = {}
        for domain, genes in HYPOTHESIS_DOMAINS.items():
            domain_vals: Dict[str, Dict[str, float]] = {}
            for g in genes:
                if g in name_to_row.index:
                    row_g = name_to_row.loc[g]
                    if isinstance(row_g, pd.DataFrame):
                        row_g = row_g.iloc[0]
                    domain_vals[g] = {
                        "pearson_r": float(row_g["pearson_r"]),
                        "spearman_rho": float(row_g["spearman_rho"]),
                        "pearson_q": float(row_g["pearson_q"]),
                        "spearman_q": float(row_g["spearman_q"]),
                    }
            hyp_domains[domain] = {
                "median_pearson_r": float(np.median([v["pearson_r"] for v in domain_vals.values()])) if domain_vals else 0.0,
                "n_genes_present": int(len(domain_vals)),
                "genes": domain_vals,
            }
        merged["hypothesis_domains"] = hyp_domains
        merged["top_correlated_genes"] = summ["top_correlated_genes"]

    return merged, df_eval


def _build_patient_expr_records(manifest_df: pd.DataFrame) -> Dict[str, Dict[str, str]]:
    return {
        str(row["patient_barcode"]): {"rna_filename": str(row["rna_filename"])}
        for _, row in manifest_df.iterrows()
    }


def _compute_wilcoxon_r_p(df_a: pd.DataFrame, df_b: pd.DataFrame) -> float:
    ra = df_a["pearson_r"].to_numpy(dtype=np.float64)
    rb = df_b["pearson_r"].to_numpy(dtype=np.float64)
    if np.allclose(ra, rb):
        return 1.0
    try:
        _, p_val = stats.wilcoxon(ra, rb, alternative="two-sided")
        return float(p_val) if np.isfinite(p_val) else 1.0
    except Exception:
        return 1.0


def run_parity_stage(
    manifest_df: pd.DataFrame,
    bags_by_backbone: Dict[str, Dict[str, np.ndarray]],
    coords_by_patient: Dict[str, np.ndarray],
    alignment_audit: Dict[str, Any],
    candidate_expr_df: pd.DataFrame,
    gene_meta: Dict[str, Dict[str, str]],
    args: argparse.Namespace,
    out_dir: Path,
    device: torch.device,
    logger: logging.Logger,
) -> Dict[str, Any]:
    """Run 3-backbone x 7-model exact-coordinate parity benchmark with patient swap stats."""
    cache_dir = out_dir / "parity_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    train_pids = manifest_df[manifest_df["split"] == "train"]["patient_barcode"].tolist()
    val_pids = manifest_df[manifest_df["split"] == "val"]["patient_barcode"].tolist()
    test_pids = manifest_df[manifest_df["split"] == "test"]["patient_barcode"].tolist()

    if not set(train_pids).isdisjoint(val_pids) or not set(train_pids).isdisjoint(test_pids) or not set(val_pids).isdisjoint(test_pids):
        raise AssertionError("Patient overlap detected across train/val/test splits.")

    target_genes, target_gene_names, target_gene_types = select_target_genes_zero_leakage(
        candidate_expr_df, gene_meta, set(train_pids), args.n_genes, logger
    )
    expr_df = candidate_expr_df.loc[target_genes]
    Y_train = expr_df[train_pids].T.to_numpy(dtype=np.float32)
    Y_val = expr_df[val_pids].T.to_numpy(dtype=np.float32)
    Y_test = expr_df[test_pids].T.to_numpy(dtype=np.float32)
    y_train_mean = Y_train.mean(axis=0).astype(np.float32)

    results_by_backbone: Dict[str, Dict[str, Any]] = {b: {} for b in BACKBONE_ORDER}
    preds_store: Dict[str, Dict[str, np.ndarray]] = {b: {} for b in BACKBONE_ORDER}
    eval_dfs: Dict[str, Dict[str, pd.DataFrame]] = {b: {} for b in BACKBONE_ORDER}
    table_rows: List[Dict[str, Any]] = []

    test_npz: Dict[str, np.ndarray] = {
        "patients": np.array(test_pids),
        "genes": np.array(target_genes),
        "gene_names": np.array(target_gene_names),
        "gene_types": np.array(target_gene_types),
        "targets": Y_test.astype(np.float32),
    }

    for backbone in BACKBONE_ORDER:
        bags = bags_by_backbone[backbone]
        X_train_mean = np.vstack([bags[p].mean(axis=0) for p in train_pids]).astype(np.float32)
        X_val_mean = np.vstack([bags[p].mean(axis=0) for p in val_pids]).astype(np.float32)
        X_test_mean = np.vstack([bags[p].mean(axis=0) for p in test_pids]).astype(np.float32)
        feature_dim = int(X_train_mean.shape[1])

        feat_mean, feat_std = compute_aligned_patch_normalization_stats(bags, train_pids)
        train_ds = AlignedBagDataset(train_pids, bags, coords_by_patient, expr_df, feat_mean, feat_std)
        val_ds = AlignedBagDataset(val_pids, bags, coords_by_patient, expr_df, feat_mean, feat_std)
        test_ds = AlignedBagDataset(test_pids, bags, coords_by_patient, expr_df, feat_mean, feat_std)

        logger.info("\n--- [parity] Evaluating %s (%dD) ---", BACKBONE_LABELS[backbone], feature_dim)
        for model_name in PARITY_MODELS:
            cache_json = cache_dir / f"{backbone}__{model_name}.json"
            cache_npz = cache_dir / f"{backbone}__{model_name}.npz"
            gene_csv = out_dir / f"{backbone}_{model_name}_gene_evaluations.csv"

            resumed = False
            if not args.no_resume and cache_json.is_file() and cache_npz.is_file():
                try:
                    cached_meta = json.loads(cache_json.read_text(encoding="utf-8"))
                    with np.load(cache_npz, allow_pickle=False) as nf:
                        cached_preds = nf["preds"].astype(np.float32)
                        cached_patients = [str(x) for x in nf["patients"]]
                        cached_genes = [str(x) for x in nf["genes"]]
                    if (
                        cached_preds.shape == Y_test.shape
                        and cached_patients == test_pids
                        and cached_genes == target_genes
                        and np.isfinite(cached_preds).all()
                    ):
                        preds_test = cached_preds
                        model_extra = cached_meta.get("model_extra", {})
                        summary, df_eval = _summarize_parity_metrics(
                            preds_test, Y_test, target_genes, target_gene_names, target_gene_types,
                            n_boot=args.n_boot, seed=args.seed, include_domains_and_boot=True,
                        )
                        summary.update(model_extra)
                        summary["feature_dim"] = feature_dim
                        if not gene_csv.is_file():
                            _atomic_write_csv(gene_csv, df_eval)
                        resumed = True
                        logger.info("   [%s/%s] Resumed cached test predictions.", backbone, model_name)
                except Exception:
                    resumed = False

            if not resumed:
                if model_name in LINEAR_MODELS:
                    preds_test, model_extra = fit_and_predict_linear_model(
                        model_name, X_train_mean, Y_train, X_val_mean, Y_val, X_test_mean,
                        smoke_test=args.smoke_test,
                    )
                else:
                    preds_test, model_extra = train_and_eval_deep_parity_model(
                        model_name=model_name,
                        feature_dim=feature_dim,
                        n_genes=len(target_genes),
                        train_ds=train_ds,
                        val_ds=val_ds,
                        test_ds=test_ds,
                        y_train_mean=y_train_mean,
                        device=device,
                        epochs=args.epochs,
                        batch_size=args.batch_size,
                        lr=args.lr,
                        weight_decay=args.weight_decay,
                        seed=args.seed,
                        label=f"{backbone}/{model_name}",
                        logger=logger,
                    )

                summary, df_eval = _summarize_parity_metrics(
                    preds_test, Y_test, target_genes, target_gene_names, target_gene_types,
                    n_boot=args.n_boot, seed=args.seed, include_domains_and_boot=True,
                )
                summary.update(model_extra)
                summary["feature_dim"] = feature_dim

                _atomic_write_csv(gene_csv, df_eval)
                _atomic_write_npz(
                    cache_npz,
                    {
                        "preds": preds_test.astype(np.float32),
                        "patients": np.array(test_pids),
                        "genes": np.array(target_genes),
                    },
                )
                _atomic_write_json(cache_json, {"summary": summary, "model_extra": model_extra})

            results_by_backbone[backbone][model_name] = summary
            preds_store[backbone][model_name] = preds_test.astype(np.float64)
            eval_dfs[backbone][model_name] = df_eval
            test_npz[f"{backbone}__{model_name}_preds"] = preds_test.astype(np.float32)

            table_rows.append({
                "backbone": backbone,
                "feature_dim": feature_dim,
                "model": model_name,
                "mean_pearson_r": summary["mean_pearson_r"],
                "median_pearson_r": summary["median_pearson_r"],
                "boot_ci95_low": summary["boot_ci95_low"],
                "boot_ci95_high": summary["boot_ci95_high"],
                "mean_spearman_rho": summary["mean_spearman_rho"],
                "median_spearman_rho": summary["median_spearman_rho"],
                "significant_genes_fdr05": summary["significant_genes_fdr05"],
                "significant_genes_pearson_fdr05": summary["significant_genes_pearson_fdr05"],
                "genes_pearson_gt_025": summary["genes_pearson_gt_025"],
                "genes_pearson_gt_040": summary["genes_pearson_gt_040"],
                "mean_r2": summary["mean_r2"],
                "median_r2": summary["median_r2"],
                "pct_r2_gt_0": summary["pct_r2_gt_0"],
                "mean_mse": summary["mean_mse"],
                "median_mse": summary["median_mse"],
                "median_ols_slope": summary["median_ols_slope"],
                "mean_ols_slope": summary["mean_ols_slope"],
                "best_val_median_r": summary.get("best_val_median_r"),
                "best_epoch": summary.get("best_epoch"),
                "training_seconds": summary.get("training_seconds"),
            })
            logger.info(
                "   [%s/%s] Med r=%.4f [%.4f, %.4f] | Med rho=%.4f | FDR<0.05=%d | Mean R2=%.4f | Slope=%.3f",
                backbone, model_name, summary["median_pearson_r"], summary["boot_ci95_low"],
                summary["boot_ci95_high"], summary["median_spearman_rho"], summary["significant_genes_fdr05"],
                summary["mean_r2"], summary["median_ols_slope"],
            )

    # Paired patient-level bootstrap & patient-swap permutation tests
    Y_test_f64 = Y_test.astype(np.float64)
    pairwise_rows: List[Dict[str, Any]] = []

    backbone_pairs = (
        ("phikon", "dinov2", "phikon_vs_dinov2"),
        ("phikon", "resnet50", "phikon_vs_resnet50"),
        ("dinov2", "resnet50", "dinov2_vs_resnet50"),
    )
    for model_name in PARITY_MODELS:
        for bb_a, bb_b, pair_label in backbone_pairs:
            swap_res = paired_patient_bootstrap_and_swap(
                preds_store[bb_a][model_name],
                preds_store[bb_b][model_name],
                Y_test_f64,
                n_boot=args.n_boot,
                n_perm=args.n_perm,
                seed=args.seed,
            )
            wilcoxon_p = _compute_wilcoxon_r_p(eval_dfs[bb_a][model_name], eval_dfs[bb_b][model_name])
            pairwise_rows.append({
                "comparison_type": "backbone_pair",
                "comparison": pair_label,
                "model": model_name,
                "backbone": f"{bb_a}_vs_{bb_b}",
                "arm_a": bb_a,
                "arm_b": bb_b,
                **swap_res,
                "gene_wilcoxon_p_value": wilcoxon_p,
            })

    for backbone in BACKBONE_ORDER:
        swap_res = paired_patient_bootstrap_and_swap(
            preds_store[backbone]["edge_aware_transformer"],
            preds_store[backbone]["ridge_cv_tuned"],
            Y_test_f64,
            n_boot=args.n_boot,
            n_perm=args.n_perm,
            seed=args.seed,
        )
        wilcoxon_p = _compute_wilcoxon_r_p(
            eval_dfs[backbone]["edge_aware_transformer"],
            eval_dfs[backbone]["ridge_cv_tuned"],
        )
        pairwise_rows.append({
            "comparison_type": "arch_pair",
            "comparison": "edge_aware_vs_ridge_cv",
            "model": "edge_aware_vs_ridge_cv",
            "backbone": backbone,
            "arm_a": "edge_aware_transformer",
            "arm_b": "ridge_cv_tuned",
            **swap_res,
            "gene_wilcoxon_p_value": wilcoxon_p,
        })

    panel_present = [sym for sym in CURATED_BIOLOGICAL_PANEL if sym in set(target_gene_names)]
    parity_summary = {
        "benchmark": "Sprint 3 COAD-120 3-Backbone Exact-Coordinate Parity",
        "cohort": {
            "n_patients_total": int(len(manifest_df)),
            "split_counts": {
                "train": int(len(train_pids)),
                "val": int(len(val_pids)),
                "test": int(len(test_pids)),
            },
            "alignment_audit": alignment_audit,
        },
        "genes": {
            "n_genes": int(len(target_genes)),
            "selection_rule": "Top protein_coding (+ IGKC) by train variance + CURATED_BIOLOGICAL_PANEL (strictly train-only)",
            "curated_panel_present_count": int(len(panel_present)),
            "curated_panel_present": panel_present,
        },
        "training_protocol": {
            "epochs": int(args.epochs),
            "cosine_t_max": int(max(1, args.epochs)),
            "batch_size": int(args.batch_size),
            "lr": float(args.lr),
            "weight_decay": float(args.weight_decay),
            "loss_function": "HybridMSEPearsonLoss(lambda_mse=0.25, lambda_corr=0.75)",
            "feature_normalization": "train_only_float64_patch_zscore",
            "fdr_test_sidedness": "one_sided_greater_spearman_and_pearson",
            "n_boot": int(args.n_boot),
            "n_perm": int(args.n_perm),
        },
        "backbones": {
            bb: {
                "label": BACKBONE_LABELS[bb],
                "feature_dim": BACKBONE_DIMS[bb],
                "models": results_by_backbone[bb],
            }
            for bb in BACKBONE_ORDER
        },
        "pairwise_comparisons": pairwise_rows,
    }

    _atomic_write_json(out_dir / "coad120_parity_summary.json", parity_summary)
    _atomic_write_csv(out_dir / "coad120_parity_table.csv", pd.DataFrame(table_rows))
    _atomic_write_csv(out_dir / "coad120_pairwise_backbone_stats.csv", pd.DataFrame(pairwise_rows))
    _atomic_write_npz(out_dir / "coad120_test_predictions.npz", test_npz)
    return parity_summary


def run_group_kfold_stage(
    manifest_df: pd.DataFrame,
    bags_by_backbone: Dict[str, Dict[str, np.ndarray]],
    coords_by_patient: Dict[str, np.ndarray],
    candidate_expr_df: pd.DataFrame,
    gene_meta: Dict[str, Dict[str, str]],
    args: argparse.Namespace,
    out_dir: Path,
    device: torch.device,
    logger: logging.Logger,
) -> Dict[str, Any]:
    """
    Run 5-fold unseen-hospital TSS GroupKFold across resnet50, dinov2, and phikon
    with strictly disjoint inner_train_tss / inner_val_tss / held_out_tss.
    """
    cache_dir = out_dir / "group_kfold_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    aligned_patients = sorted(
        p for p in manifest_df["patient_barcode"].astype(str).tolist()
        if p in candidate_expr_df.columns
    )
    groups = np.array([extract_tss_code(p) for p in aligned_patients])
    n_unique_tss = len(set(groups.tolist()))
    if n_unique_tss < 3:
        raise ValueError(f"GroupKFold requires >= 3 unique TSS hospitals, found {n_unique_tss}")

    n_splits = min(5, n_unique_tss)
    gkf = GroupKFold(n_splits=n_splits)
    dummy_x = np.arange(len(aligned_patients))

    fold_summaries: List[Dict[str, Any]] = []
    all_rows: List[Dict[str, Any]] = []

    for fold_idx, (tr_idx, te_idx) in enumerate(gkf.split(dummy_x, groups=groups), start=1):
        outer_train_pids = [aligned_patients[int(i)] for i in tr_idx]
        outer_test_pids = [aligned_patients[int(i)] for i in te_idx]
        outer_train_recs = [{"patient_barcode": p} for p in outer_train_pids]

        inner_train_recs, inner_val_recs = _split_outer_train_by_hospital(outer_train_recs, val_fraction=0.15)
        inner_train_pids = [r["patient_barcode"] for r in inner_train_recs]
        inner_val_pids = [r["patient_barcode"] for r in inner_val_recs]

        inner_train_set = set(inner_train_pids)
        inner_val_set = set(inner_val_pids)
        outer_test_set = set(outer_test_pids)

        if not inner_train_set.isdisjoint(inner_val_set):
            raise AssertionError(f"Fold {fold_idx}: patient overlap between inner_train and inner_val")
        if not set(outer_train_pids).isdisjoint(outer_test_set):
            raise AssertionError(f"Fold {fold_idx}: patient overlap between outer_train and outer_test")
        if set(outer_train_pids) != (inner_train_set | inner_val_set):
            raise AssertionError(f"Fold {fold_idx}: inner split must partition outer_train")

        tr_tss = {extract_tss_code(p) for p in inner_train_pids}
        va_tss = {extract_tss_code(p) for p in inner_val_pids}
        te_tss = {extract_tss_code(p) for p in outer_test_pids}
        if not (tr_tss | va_tss).isdisjoint(te_tss):
            raise AssertionError(f"Fold {fold_idx}: hospital TSS leak into outer_test")
        if len(set(groups[tr_idx])) >= 2 and not tr_tss.isdisjoint(va_tss):
            raise AssertionError(f"Fold {fold_idx}: hospital TSS leak between inner_train and inner_val")

        # Strict inner_train-only gene selection shared across all 3 backbones in this fold
        target_genes, target_gene_names, target_gene_types = select_target_genes_zero_leakage(
            candidate_expr_df, gene_meta, inner_train_set, args.n_genes, logger
        )
        fold_expr_df = candidate_expr_df.loc[target_genes]
        Y_inner_tr = fold_expr_df[inner_train_pids].T.to_numpy(dtype=np.float32)
        Y_outer_tr = fold_expr_df[outer_train_pids].T.to_numpy(dtype=np.float32)
        Y_outer_te = fold_expr_df[outer_test_pids].T.to_numpy(dtype=np.float32)
        y_inner_mean = Y_inner_tr.mean(axis=0).astype(np.float32)

        fold_entry: Dict[str, Any] = {
            "fold": int(fold_idx),
            "n_inner_train": int(len(inner_train_pids)),
            "n_inner_val": int(len(inner_val_pids)),
            "n_outer_train": int(len(outer_train_pids)),
            "n_outer_test": int(len(outer_test_pids)),
            "n_genes": int(len(target_genes)),
            "inner_train_tss": sorted(tr_tss),
            "inner_val_tss": sorted(va_tss),
            "held_out_tss": sorted(te_tss),
            "results_by_backbone": {},
        }

        for backbone in BACKBONE_ORDER:
            bags = bags_by_backbone[backbone]
            feature_dim = BACKBONE_DIMS[backbone]
            feat_mean, feat_std = compute_aligned_patch_normalization_stats(bags, inner_train_pids)

            inner_tr_ds = AlignedBagDataset(inner_train_pids, bags, coords_by_patient, fold_expr_df, feat_mean, feat_std)
            inner_va_ds = AlignedBagDataset(inner_val_pids, bags, coords_by_patient, fold_expr_df, feat_mean, feat_std)
            outer_te_ds = AlignedBagDataset(outer_test_pids, bags, coords_by_patient, fold_expr_df, feat_mean, feat_std)

            fold_entry["results_by_backbone"][backbone] = {}

            for model_name in GROUP_KFOLD_MODELS:
                cache_file = cache_dir / f"fold{fold_idx}__{backbone}__{model_name}.json"
                if not args.no_resume and cache_file.is_file():
                    logger.info("[group_kfold] Resuming fold=%d backbone=%s model=%s", fold_idx, backbone, model_name)
                    row = json.loads(cache_file.read_text(encoding="utf-8"))
                    fold_entry["results_by_backbone"][backbone][model_name] = row
                    all_rows.append({
                        "fold": int(fold_idx),
                        "backbone": backbone,
                        "model": model_name,
                        "n_inner_train": int(len(inner_train_pids)),
                        "n_inner_val": int(len(inner_val_pids)),
                        "n_outer_train": int(len(outer_train_pids)),
                        "n_outer_test": int(len(outer_test_pids)),
                        "n_genes": int(len(target_genes)),
                        "n_held_out_tss": int(len(te_tss)),
                        "held_out_tss": ";".join(sorted(te_tss)),
                        "inner_train_tss": ";".join(sorted(tr_tss)),
                        "inner_val_tss": ";".join(sorted(va_tss)),
                        **row,
                    })
                    continue

                logger.info(
                    "[group_kfold] Fold %d/%d | %s | %s | Tr=%d (%d TSS), Val=%d (%d TSS), Te=%d (%d TSS)",
                    fold_idx, n_splits, backbone, model_name,
                    len(inner_train_pids), len(tr_tss), len(inner_val_pids), len(va_tss),
                    len(outer_test_pids), len(te_tss),
                )

                if model_name == "ridge_cv_tuned":
                    X_outer_tr = np.vstack([bags[p].mean(axis=0) for p in outer_train_pids]).astype(np.float32)
                    X_outer_te = np.vstack([bags[p].mean(axis=0) for p in outer_test_pids]).astype(np.float32)
                    preds_np, extra = fit_and_predict_linear_model(
                        "ridge_cv_tuned", X_outer_tr, Y_outer_tr, X_outer_tr[:0], Y_outer_tr[:0], X_outer_te,
                        smoke_test=args.smoke_test,
                    )
                    extra["fit_split"] = "outer_train_gcv"
                else:
                    preds_np, extra = train_and_eval_deep_parity_model(
                        model_name=model_name,
                        feature_dim=feature_dim,
                        n_genes=len(target_genes),
                        train_ds=inner_tr_ds,
                        val_ds=inner_va_ds,
                        test_ds=outer_te_ds,
                        y_train_mean=y_inner_mean,
                        device=device,
                        epochs=args.epochs,
                        batch_size=args.batch_size,
                        lr=args.lr,
                        weight_decay=args.weight_decay,
                        seed=args.seed + fold_idx,
                        label=f"gkf{fold_idx}/{backbone}/{model_name}",
                        logger=logger,
                    )
                    extra["fit_split"] = "inner_train_early_stop_inner_val"

                metrics_dict, _ = _summarize_parity_metrics(
                    preds_np, Y_outer_te, target_genes, target_gene_names, target_gene_types,
                    n_boot=args.n_boot, seed=args.seed + fold_idx, include_domains_and_boot=False,
                )
                row = {
                    **metrics_dict,
                    "best_val_median_r": extra.get("best_val_median_r"),
                    "best_epoch": extra.get("best_epoch"),
                    "training_seconds": extra.get("training_seconds"),
                    "fit_split": extra.get("fit_split"),
                }
                _atomic_write_json(cache_file, row)
                fold_entry["results_by_backbone"][backbone][model_name] = row
                all_rows.append({
                    "fold": int(fold_idx),
                    "backbone": backbone,
                    "model": model_name,
                    "n_inner_train": int(len(inner_train_pids)),
                    "n_inner_val": int(len(inner_val_pids)),
                    "n_outer_train": int(len(outer_train_pids)),
                    "n_outer_test": int(len(outer_test_pids)),
                    "n_genes": int(len(target_genes)),
                    "n_held_out_tss": int(len(te_tss)),
                    "held_out_tss": ";".join(sorted(te_tss)),
                    "inner_train_tss": ";".join(sorted(tr_tss)),
                    "inner_val_tss": ";".join(sorted(va_tss)),
                    **row,
                })

        fold_summaries.append(fold_entry)

    df_all = pd.DataFrame(all_rows)
    agg_summary: Dict[str, Dict[str, Any]] = {b: {} for b in BACKBONE_ORDER}
    for backbone in BACKBONE_ORDER:
        for model_name in GROUP_KFOLD_MODELS:
            sub = df_all[(df_all["backbone"] == backbone) & (df_all["model"] == model_name)].sort_values("fold")
            if sub.empty:
                continue
            med_rs = sub["median_pearson_r"].to_numpy(dtype=np.float64)
            mean_rs = sub["mean_pearson_r"].to_numpy(dtype=np.float64)
            med_rhos = sub["median_spearman_rho"].to_numpy(dtype=np.float64)
            fdrs = sub["significant_genes_fdr05"].to_numpy(dtype=np.float64)
            r2s = sub["mean_r2"].to_numpy(dtype=np.float64)
            agg_summary[backbone][model_name] = {
                "n_folds": int(len(sub)),
                "fold_median_r": [float(v) for v in med_rs],
                "mean_fold_median_r": float(np.mean(med_rs)),
                "std_fold_median_r": float(np.std(med_rs, ddof=1)) if len(med_rs) > 1 else 0.0,
                "mean_fold_mean_r": float(np.mean(mean_rs)),
                "mean_fold_median_rho": float(np.mean(med_rhos)),
                "mean_fold_fdr05": float(np.mean(fdrs)),
                "mean_fold_r2": float(np.mean(r2s)),
            }

    paired_fold_deltas: Dict[str, Any] = {"within_backbone_vs_ridge": {}, "cross_backbone": {}}
    for backbone in BACKBONE_ORDER:
        ridge_vals = np.asarray(agg_summary[backbone]["ridge_cv_tuned"]["fold_median_r"], dtype=np.float64)
        paired_fold_deltas["within_backbone_vs_ridge"][backbone] = {}
        for m_name in ("gated_attention_mil", "edge_aware_transformer"):
            m_vals = np.asarray(agg_summary[backbone][m_name]["fold_median_r"], dtype=np.float64)
            deltas = m_vals - ridge_vals
            paired_fold_deltas["within_backbone_vs_ridge"][backbone][f"{m_name}_minus_ridge_cv_tuned"] = {
                "fold_deltas": [float(x) for x in deltas],
                "mean_delta": float(np.mean(deltas)),
                "std_delta": float(np.std(deltas, ddof=1)) if len(deltas) > 1 else 0.0,
                "folds_beating_ridge": int(np.sum(deltas > 0)),
                "n_folds": int(len(deltas)),
            }

    for model_name in GROUP_KFOLD_MODELS:
        paired_fold_deltas["cross_backbone"][model_name] = {}
        for bb_a, bb_b in (("phikon", "dinov2"), ("phikon", "resnet50"), ("dinov2", "resnet50")):
            va = np.asarray(agg_summary[bb_a][model_name]["fold_median_r"], dtype=np.float64)
            vb = np.asarray(agg_summary[bb_b][model_name]["fold_median_r"], dtype=np.float64)
            deltas = va - vb
            paired_fold_deltas["cross_backbone"][model_name][f"{bb_a}_minus_{bb_b}"] = {
                "fold_deltas": [float(x) for x in deltas],
                "mean_delta": float(np.mean(deltas)),
                "std_delta": float(np.std(deltas, ddof=1)) if len(deltas) > 1 else 0.0,
                "folds_a_gt_b": int(np.sum(deltas > 0)),
                "n_folds": int(len(deltas)),
            }

    summary = {
        "n_patients": int(len(aligned_patients)),
        "n_unique_tss": int(n_unique_tss),
        "n_splits": int(n_splits),
        "backbones": list(BACKBONE_ORDER),
        "models": list(GROUP_KFOLD_MODELS),
        "summary_by_backbone_model": agg_summary,
        "paired_fold_comparisons": paired_fold_deltas,
        "folds": fold_summaries,
    }
    _atomic_write_json(out_dir / "coad120_group_kfold.json", summary)
    _atomic_write_csv(out_dir / "coad120_group_kfold.csv", df_all)
    return summary


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Sprint 3 COAD-120 3-Backbone Exact-Coordinate Parity & 5-Fold TSS GroupKFold"
    )
    parser.add_argument("--stage", default="all", choices=["all", "extract", "parity", "group_kfold"])
    parser.add_argument(
        "--manifest-csv",
        default="results/phikon_vs_resnet50_benchmark_v2/cohort_120_manifest.csv",
    )
    parser.add_argument("--wsi-dir", default="data/wsi")
    parser.add_argument("--expression-dir", default="data/expression")
    parser.add_argument("--phikon-dir", default="data/features_phikon/slide_features")
    parser.add_argument("--resnet50-dir", default="data/features/slide_features")
    parser.add_argument("--dinov2-dir", default="data/features_dinov2_coad120/slide_features")
    parser.add_argument("--out-dir", default="results/sprint3_coad_parity")
    parser.add_argument("--n-genes", type=int, default=1000)
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--batch-size", type=int, default=21)
    parser.add_argument("--batch-size-extract", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--n-perm", type=int, default=2000)
    parser.add_argument("--max-slides", type=int, default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args(argv)
    if args.smoke_test:
        args.epochs = min(args.epochs, 2)
        args.n_genes = min(args.n_genes, 24)
        args.batch_size = min(args.batch_size, 8)
        args.n_boot = min(args.n_boot, 50)
        args.n_perm = min(args.n_perm, 50)
    return args


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    args = parse_args(argv)
    logger = setup_logging()
    set_random_seeds(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() and args.device == "cuda" else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Sprint 3 COAD Parity | Stage=%s | Device=%s | Out=%s", args.stage, device, out_dir)

    manifest_df = load_cohort_manifest(Path(args.manifest_csv))
    master_report: Dict[str, Any] = {"config": vars(args), "device": str(device)}

    if args.stage in ("all", "extract"):
        master_report["extract"] = extract_dinov2_for_manifest(
            manifest_df=manifest_df,
            wsi_dir=Path(args.wsi_dir),
            phikon_dir=Path(args.phikon_dir),
            dinov2_dir=Path(args.dinov2_dir),
            out_dir=out_dir,
            device=device,
            batch_size=args.batch_size_extract,
            num_workers=args.num_workers,
            tile_size=512,
            no_resume=args.no_resume,
            max_slides=args.max_slides,
            logger=logger,
        )

    if args.stage in ("all", "parity", "group_kfold"):
        bags_by_backbone, coords_by_patient, alignment_audit = load_aligned_3backbone_bags(
            manifest_df=manifest_df,
            phikon_dir=Path(args.phikon_dir),
            dinov2_dir=Path(args.dinov2_dir),
            resnet50_dir=Path(args.resnet50_dir),
            logger=logger,
        )
        patient_records = _build_patient_expr_records(manifest_df)
        candidate_expr_df, gene_meta = load_candidate_expression_matrix(
            patient_records, Path(args.expression_dir), logger
        )

        if args.stage in ("all", "parity"):
            master_report["parity"] = run_parity_stage(
                manifest_df=manifest_df,
                bags_by_backbone=bags_by_backbone,
                coords_by_patient=coords_by_patient,
                alignment_audit=alignment_audit,
                candidate_expr_df=candidate_expr_df,
                gene_meta=gene_meta,
                args=args,
                out_dir=out_dir,
                device=device,
                logger=logger,
            )

        if args.stage in ("all", "group_kfold"):
            master_report["group_kfold"] = run_group_kfold_stage(
                manifest_df=manifest_df,
                bags_by_backbone=bags_by_backbone,
                coords_by_patient=coords_by_patient,
                candidate_expr_df=candidate_expr_df,
                gene_meta=gene_meta,
                args=args,
                out_dir=out_dir,
                device=device,
                logger=logger,
            )

    _atomic_write_json(out_dir / "sprint3_coad_parity_master.json", master_report)
    logger.info("Sprint 3 COAD Parity complete: %s", out_dir / "sprint3_coad_parity_master.json")
    return master_report


if __name__ == "__main__":
    main()
