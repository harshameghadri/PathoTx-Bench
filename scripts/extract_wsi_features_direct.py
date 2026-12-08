#!/usr/bin/env python3
"""
Direct High-Throughput WSI Feature Extraction Pipeline on GPU.
Extracts deep features (Phikon ViT-B/16, ResNet-50, ResNet-18, etc.) directly from
WSI pyramidal files (OpenSlide) using multi-threaded patch reads, optional cached QC
coordinates, and CUDA FP16 autocast inference.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import gc
import json
import logging
import os
from pathlib import Path
import sys
import threading
import time
from typing import List, Optional, Sequence, Tuple

import cv2
import h5py
import numpy as np
import pandas as pd
from PIL import Image
import torch

Image.MAX_IMAGE_PIXELS = None

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.models.foundation_models import load_foundation_extractor

try:
    import openslide
    OPENSLIDE_AVAILABLE = True
except ImportError:
    OPENSLIDE_AVAILABLE = False


def setup_logging() -> logging.Logger:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - [%(levelname)s] - %(message)s",
    )
    return logging.getLogger("WSI-FeatureExtractor")


def get_slide_mpp_metadata(slide) -> Tuple[Optional[float], Optional[float]]:
    """Read OpenSlide `openslide.mpp-x` and `openslide.objective-power` metadata safely."""
    props = getattr(slide, "properties", {}) or {}
    mpp_x: Optional[float] = None
    objective_power: Optional[float] = None

    raw_mpp = props.get("openslide.mpp-x")
    if raw_mpp is not None:
        try:
            val = float(raw_mpp)
            if np.isfinite(val) and val > 0:
                mpp_x = val
        except (TypeError, ValueError):
            pass

    raw_obj = props.get("openslide.objective-power")
    if raw_obj is not None:
        try:
            val = float(raw_obj)
            if np.isfinite(val) and val > 0:
                objective_power = val
        except (TypeError, ValueError):
            pass

    return mpp_x, objective_power


def get_tissue_mask(slide, level: int = -1, threshold: float = 0.15):
    """Generate binary tissue mask from low-res thumbnail."""
    if level == -1 or level >= slide.level_count:
        level = slide.level_count - 1

    dim = slide.level_dimensions[level]
    downsample = slide.level_downsamples[level]

    thumb = slide.read_region((0, 0), level, dim).convert("RGB")
    thumb_np = np.array(thumb)

    hsv = cv2.cvtColor(thumb_np, cv2.COLOR_RGB2HSV)
    gray = cv2.cvtColor(thumb_np, cv2.COLOR_RGB2GRAY)

    sat = hsv[:, :, 1]
    _, mask_sat = cv2.threshold(sat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    _, mask_gray = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    mask = cv2.bitwise_or(mask_sat, mask_gray)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    return mask, downsample


def extract_valid_tile_coords(
    slide,
    tile_size: int = 512,
    step: int = 256,
    tissue_threshold: float = 0.15,
) -> List[Tuple[int, int]]:
    """Identify coordinates of valid tissue patches from WSI."""
    w, h = slide.dimensions
    mask, downsample = get_tissue_mask(slide, threshold=tissue_threshold)
    mask_h, mask_w = mask.shape

    valid_coords = []
    for y in range(0, h - tile_size + 1, step):
        for x in range(0, w - tile_size + 1, step):
            mx1 = int(x / downsample)
            my1 = int(y / downsample)
            mx2 = min(int((x + tile_size) / downsample), mask_w)
            my2 = min(int((y + tile_size) / downsample), mask_h)

            if mx2 <= mx1 or my2 <= my1:
                continue

            mask_patch = mask[my1:my2, mx1:mx2]
            tissue_ratio = np.count_nonzero(mask_patch) / mask_patch.size

            if tissue_ratio >= tissue_threshold:
                valid_coords.append((x, y))

    return valid_coords


def is_patch_valid(patch_np: np.ndarray, min_var_laplacian: float = 60.0) -> bool:
    """Quality control: check blur and content."""
    gray = cv2.cvtColor(patch_np, cv2.COLOR_RGB2GRAY)
    var_lap = cv2.Laplacian(gray, cv2.CV_64F).var()
    return var_lap >= min_var_laplacian


def parse_slide_list(slide_list_arg: Optional[str]) -> Optional[List[str]]:
    """Parse `--slide-list` from a .txt/.json/.csv file or comma-separated stems."""
    if not slide_list_arg:
        return None

    path = Path(slide_list_arg)
    raw_items: List[str] = []
    if path.exists() and path.is_file():
        suffix = path.suffix.lower()
        if suffix == ".json":
            data = json.loads(path.read_text())
            raw_items = [str(item) for item in data]
        elif suffix == ".csv":
            df = pd.read_csv(path)
            col = "slide_id" if "slide_id" in df.columns else (
                "wsi_filename" if "wsi_filename" in df.columns else df.columns[0]
            )
            raw_items = [str(item) for item in df[col].dropna().tolist()]
        else:
            for line in path.read_text().splitlines():
                line = line.strip()
                if line and not line.startswith("#"):
                    raw_items.append(line)
    else:
        raw_items = [item.strip() for item in slide_list_arg.split(",") if item.strip()]

    stems = []
    for item in raw_items:
        p = Path(item)
        stems.append(p.stem if p.suffix.lower() in {".svs", ".h5"} else item)
    return stems


def load_cached_coords(coords_cache_dir: Optional[Path], slide_name: str) -> Optional[np.ndarray]:
    """Load pre-QC'd Level-0 `(N, 2)` coordinates from an existing HDF5 feature bag."""
    if coords_cache_dir is None:
        return None
    candidates = [
        coords_cache_dir / f"{slide_name}.h5",
        coords_cache_dir / "slide_features" / f"{slide_name}.h5",
    ]
    for h5_path in candidates:
        if h5_path.exists():
            with h5py.File(h5_path, "r") as hf:
                key = "coordinates" if "coordinates" in hf else ("coords" if "coords" in hf else None)
                if key is not None:
                    return np.asarray(hf[key][:], dtype=np.int32)
    return None


def read_patches_parallel(
    wsi_path: Path,
    coords: Sequence[Tuple[int, int]],
    tile_size: int = 512,
    num_workers: int = 8,
    filter_blur: bool = False,
    read_size: Optional[int] = None,
) -> Tuple[List[Image.Image], List[List[int]]]:
    """
    Read WSI patches in parallel using thread-local OpenSlide handles for thread safety.
    """
    local_state = threading.local()
    opened_handles = []
    handles_lock = threading.Lock()
    region_size = int(read_size) if read_size is not None else int(tile_size)

    def _read_one(xy: Tuple[int, int]):
        x, y = int(xy[0]), int(xy[1])
        try:
            if getattr(local_state, "wsi_path", None) != str(wsi_path):
                slide_handle = openslide.OpenSlide(str(wsi_path))
                local_state.slide = slide_handle
                local_state.wsi_path = str(wsi_path)
                with handles_lock:
                    opened_handles.append(slide_handle)
            patch = local_state.slide.read_region((x, y), 0, (region_size, region_size)).convert("RGB")
            if region_size != tile_size:
                patch = patch.resize((tile_size, tile_size), Image.Resampling.BICUBIC)
            if filter_blur and not is_patch_valid(np.array(patch)):
                return None
            return patch, [x, y]
        except Exception:
            return None

    images: List[Image.Image] = []
    valid_coords: List[List[int]] = []
    try:
        with ThreadPoolExecutor(max_workers=max(1, num_workers)) as executor:
            for item in executor.map(_read_one, coords):
                if item is not None:
                    patch, xy_coord = item
                    images.append(patch)
                    valid_coords.append(xy_coord)
    finally:
        for handle in opened_handles:
            try:
                handle.close()
            except Exception:
                pass

    return images, valid_coords


def run_batched_inference(
    extractor,
    images: Sequence[Image.Image],
    batch_size: int,
    device: torch.device,
    use_amp: bool = True,
) -> np.ndarray:
    """Run batched GPU/CPU feature extraction with optional CUDA FP16 autocast."""
    all_batches = []
    amp_enabled = use_amp and device.type == "cuda"

    for start in range(0, len(images), batch_size):
        batch_imgs = images[start:start + batch_size]
        pixel_values = extractor.preprocess_pil(list(batch_imgs)).to(device, non_blocking=True)
        with torch.no_grad():
            if amp_enabled:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    feats = extractor(pixel_values)
            else:
                feats = extractor(pixel_values)
        feats_np = feats.float().cpu().numpy()

        if not np.isfinite(feats_np).all():
            with torch.no_grad():
                feats_fp32 = extractor(pixel_values)
            feats_np = feats_fp32.float().cpu().numpy()

        all_batches.append(feats_np.astype(np.float32, copy=False))

    return np.vstack(all_batches) if all_batches else np.empty((0, extractor.feature_dim), dtype=np.float32)


def _save_cohort_artifacts_atomic(
    out_path: Path,
    mean_slide_features: List[np.ndarray],
    slide_metadata_list: List[dict],
) -> None:
    tmp_npy = out_path / "cohort_mean_features.tmp.npy"
    np.save(tmp_npy, np.array(mean_slide_features, dtype=np.float32))
    os.replace(tmp_npy, out_path / "cohort_mean_features.npy")

    tmp_csv = out_path / "cohort_features_metadata.tmp.csv"
    pd.DataFrame(slide_metadata_list).to_csv(tmp_csv, index=False)
    os.replace(tmp_csv, out_path / "cohort_features_metadata.csv")


def extract_features_for_slides(
    wsi_dir: Path,
    out_dir: Path,
    backbone: str = "resnet50",
    tile_size: int = 512,
    step: int = 256,
    batch_size: int = 64,
    max_patches_per_slide: int = 2000,
    device_str: str = "cuda",
    max_slides: Optional[int] = None,
    coords_cache_dir: Optional[Path] = None,
    slide_stems: Optional[Sequence[str]] = None,
    num_workers: int = 8,
    use_amp: bool = True,
    target_mpp: Optional[float] = None,
    logger: Optional[logging.Logger] = None,
):
    """Extract patch-level embeddings for a directory or targeted subset of WSIs."""
    if not OPENSLIDE_AVAILABLE:
        raise RuntimeError("openslide-python is required to read .svs files.")

    logger = logger or setup_logging()
    device = torch.device(device_str if torch.cuda.is_available() and device_str == "cuda" else "cpu")
    logger.info(f"Target device: {device} | Backbone: {backbone} | AMP fp16: {use_amp and device.type == 'cuda'}")

    out_path = Path(out_dir)
    slide_feat_dir = out_path / "slide_features"
    slide_feat_dir.mkdir(parents=True, exist_ok=True)

    extractor = load_foundation_extractor(backbone, device=device)
    feat_dim = extractor.feature_dim
    logger.info(f"Loaded {extractor.model_id} ({extractor.backend}). Feature dimension: {feat_dim}")

    if slide_stems is not None:
        wsi_by_stem = {p.stem: p for p in sorted(Path(wsi_dir).glob("*.svs"))}
        wsi_files = [wsi_by_stem[s] for s in slide_stems if s in wsi_by_stem]
        missing = [s for s in slide_stems if s not in wsi_by_stem]
        if missing:
            logger.warning(f"{len(missing)} requested slides were not found in {wsi_dir}: {missing[:5]}")
    else:
        wsi_files = sorted(Path(wsi_dir).glob("*.svs"))

    if max_slides:
        wsi_files = wsi_files[:max_slides]

    logger.info(f"Found {len(wsi_files)} slides to process in {wsi_dir}")

    mean_slide_features = []
    slide_metadata_list = []
    processed_count = 0
    start_total_time = time.time()

    for idx, wsi_file in enumerate(wsi_files, 1):
        slide_name = wsi_file.stem
        h5_out_path = slide_feat_dir / f"{slide_name}.h5"

        if h5_out_path.exists():
            try:
                with h5py.File(h5_out_path, "r") as hf:
                    feats = hf["features"][:]
                    if feats.ndim == 2 and feats.shape[1] == feat_dim and np.isfinite(feats).all():
                        mean_slide_features.append(feats.mean(axis=0))
                        slide_metadata_list.append({
                            "slide_id": slide_name,
                            "n_patches": int(len(feats)),
                            "feature_dim": int(feat_dim),
                            "backbone": str(hf.attrs.get("backbone", extractor.model_id)),
                            "h5_path": str(h5_out_path),
                        })
                        processed_count += 1
                        if idx % 20 == 0 or idx == 1:
                            logger.info(f"[{idx}/{len(wsi_files)}] Using cached output: {slide_name} ({len(feats)} patches)")
                        continue
            except Exception as e:
                logger.warning(f"Error reading existing H5 {h5_out_path}, recomputing: {e}")

        t0 = time.time()
        try:
            cached_coords = load_cached_coords(Path(coords_cache_dir) if coords_cache_dir else None, slide_name)
            using_cached = cached_coords is not None and len(cached_coords) > 0

            slide = openslide.OpenSlide(str(wsi_file))
            try:
                mpp_x, objective_power = get_slide_mpp_metadata(slide)
                if target_mpp is not None and mpp_x is not None and mpp_x > 0:
                    read_size = max(1, int(round(tile_size * float(target_mpp) / mpp_x)))
                else:
                    if target_mpp is not None and mpp_x is None:
                        logger.warning(
                            f"[{idx}/{len(wsi_files)}] {slide_name}: target_mpp={target_mpp} set but openslide.mpp-x missing; using tile_size={tile_size}"
                        )
                    read_size = tile_size

                if using_cached:
                    coords_arr = cached_coords
                else:
                    effective_step = (
                        max(1, int(round(step * read_size / float(tile_size))))
                        if read_size != tile_size
                        else step
                    )
                    coords_list = extract_valid_tile_coords(slide, tile_size=read_size, step=effective_step)
                    coords_arr = np.asarray(coords_list, dtype=np.int32)
            finally:
                slide.close()

            if len(coords_arr) == 0:
                logger.warning(f"[{idx}/{len(wsi_files)}] No valid tissue patches in {slide_name}, skipping.")
                continue

            if len(coords_arr) > max_patches_per_slide:
                indices = np.linspace(0, len(coords_arr) - 1, max_patches_per_slide, dtype=int)
                coords_arr = coords_arr[indices]

            coords_tuples = [(int(x), int(y)) for x, y in coords_arr]
            chunk_size = max(batch_size * 4, 256)
            slide_features = []
            final_coords = []

            for c_start in range(0, len(coords_tuples), chunk_size):
                chunk_coords = coords_tuples[c_start:c_start + chunk_size]
                imgs, valid_xy = read_patches_parallel(
                    wsi_path=wsi_file,
                    coords=chunk_coords,
                    tile_size=tile_size,
                    num_workers=num_workers,
                    filter_blur=not using_cached,
                    read_size=read_size,
                )
                if not imgs:
                    continue
                chunk_feats = run_batched_inference(
                    extractor=extractor,
                    images=imgs,
                    batch_size=batch_size,
                    device=device,
                    use_amp=use_amp,
                )
                slide_features.append(chunk_feats)
                final_coords.extend(valid_xy)

            if not slide_features:
                logger.warning(f"[{idx}/{len(wsi_files)}] Zero valid patches extracted for {slide_name}")
                continue

            slide_feats_np = np.vstack(slide_features).astype(np.float32, copy=False)
            final_coords_np = np.asarray(final_coords, dtype=np.int32)

            tmp_path = h5_out_path.with_suffix(".h5.tmp")
            with h5py.File(tmp_path, "w") as hf:
                hf.create_dataset("features", data=slide_feats_np, compression="gzip", compression_opts=4)
                hf.create_dataset("coordinates", data=final_coords_np, compression="gzip", compression_opts=4)
                hf.attrs["slide_id"] = slide_name
                hf.attrs["n_patches"] = int(len(slide_feats_np))
                hf.attrs["feature_dim"] = int(feat_dim)
                hf.attrs["backbone"] = str(extractor.model_id)
                hf.attrs["mpp_x"] = float(mpp_x) if mpp_x is not None else float("nan")
                hf.attrs["objective_power"] = float(objective_power) if objective_power is not None else float("nan")
                hf.attrs["target_mpp"] = float(target_mpp) if target_mpp is not None else float("nan")
            os.replace(tmp_path, h5_out_path)

            mean_slide_features.append(slide_feats_np.mean(axis=0))
            slide_metadata_list.append({
                "slide_id": slide_name,
                "n_patches": int(len(slide_feats_np)),
                "feature_dim": int(feat_dim),
                "backbone": str(extractor.model_id),
                "h5_path": str(h5_out_path),
            })
            processed_count += 1

            elapsed = time.time() - t0
            if idx % 10 == 0 or idx == 1 or idx == len(wsi_files):
                logger.info(
                    f"[{idx}/{len(wsi_files)}] {slide_name}: {len(slide_feats_np)} patches "
                    f"({feat_dim}D, cached_coords={using_cached}) in {elapsed:.1f}s "
                    f"({len(slide_feats_np) / max(0.1, elapsed):.1f} patches/s)"
                )

            if processed_count % 20 == 0:
                _save_cohort_artifacts_atomic(out_path, mean_slide_features, slide_metadata_list)

        except Exception as e:
            logger.error(f"[{idx}/{len(wsi_files)}] Error processing slide {slide_name}: {e}")
            continue

    if mean_slide_features:
        _save_cohort_artifacts_atomic(out_path, mean_slide_features, slide_metadata_list)
        logger.info("=" * 55)
        logger.info(f"Feature extraction complete ({extractor.model_id})!")
        logger.info(f"   Successfully extracted: {processed_count}/{len(wsi_files)} slides")
        logger.info(f"   Total elapsed time: {(time.time() - start_total_time) / 60:.2f} minutes")
        logger.info(f"   Saved feature bags to: {slide_feat_dir}")
        logger.info("=" * 55)

    del extractor
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return slide_metadata_list


def main():
    parser = argparse.ArgumentParser(description="Direct GPU WSI Feature Extractor")
    parser.add_argument("--wsi-dir", default="data/wsi", help="Directory containing .svs WSIs")
    parser.add_argument("--out-dir", default="data/features", help="Output directory for features")
    parser.add_argument("--backbone", default="resnet50", help="Backbone (phikon, owkin/phikon, resnet50, resnet18, etc.)")
    parser.add_argument("--tile-size", type=int, default=512, help="Patch size at Level 0")
    parser.add_argument("--step", type=int, default=256, help="Step size between patches (50% overlap)")
    parser.add_argument("--batch-size", type=int, default=64, help="GPU batch size")
    parser.add_argument("--max-patches-per-slide", type=int, default=2000, help="Max patches per slide")
    parser.add_argument("--device", default="cuda", help="Target computation device (cuda, cpu)")
    parser.add_argument("--max-slides", type=int, default=None, help="Optional limit on number of slides")
    parser.add_argument(
        "--coords-cache-dir",
        default=None,
        help="Optional directory with existing <slide>.h5 files containing QC-validated coordinates",
    )
    parser.add_argument(
        "--slide-list",
        default=None,
        help="Optional .txt/.json/.csv file or comma-separated slide stems to process",
    )
    parser.add_argument("--num-workers", type=int, default=8, help="ThreadPoolExecutor workers for OpenSlide")
    parser.add_argument("--no-amp", action="store_true", help="Disable CUDA FP16 autocast")
    parser.add_argument(
        "--target-mpp",
        type=float,
        default=None,
        help="Optional target microns-per-pixel (e.g., 0.5 for 20x) to rescale Level-0 patch reads",
    )
    args = parser.parse_args()

    logger = setup_logging()
    slide_stems = parse_slide_list(args.slide_list)
    extract_features_for_slides(
        wsi_dir=Path(args.wsi_dir),
        out_dir=Path(args.out_dir),
        backbone=args.backbone,
        tile_size=args.tile_size,
        step=args.step,
        batch_size=args.batch_size,
        max_patches_per_slide=args.max_patches_per_slide,
        device_str=args.device,
        max_slides=args.max_slides,
        coords_cache_dir=Path(args.coords_cache_dir) if args.coords_cache_dir else None,
        slide_stems=slide_stems,
        num_workers=args.num_workers,
        use_amp=not args.no_amp,
        target_mpp=args.target_mpp,
        logger=logger,
    )


if __name__ == "__main__":
    main()
