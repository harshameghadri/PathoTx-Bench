"""
Canonical HDF5 feature bag reader/writer with backward-compatible coordinate fallbacks.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Union

import h5py
import numpy as np


@dataclass
class BagData:
    """In-memory representation of a slide's patch embedding bag."""

    features: np.ndarray
    coords_px: np.ndarray
    coords_um: np.ndarray
    slide_id: str
    backbone: str
    feature_dim: int
    n_patches: int
    mpp: float
    tile_um: float
    qc_preset: str


def resolve_bag_path(bags_dir: Union[str, Path], slide_id: str) -> Path:
    """Resolve ``<slide_id>.h5`` across direct and legacy ``slide_features/`` layouts."""
    root = Path(bags_dir)
    candidates = [
        root / f"{slide_id}.h5",
        root / "slide_features" / f"{slide_id}.h5",
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    raise FileNotFoundError(
        f"Feature bag not found for slide '{slide_id}' in {root} (checked {candidates})"
    )


def write_bag(
    h5_path: Union[str, Path],
    features: np.ndarray,
    coords_px: np.ndarray,
    coords_um: Optional[np.ndarray] = None,
    *,
    slide_id: str,
    backbone: str,
    mpp: float,
    tile_um: float,
    qc_preset: str = "standard_he",
    extra_attrs: Optional[Dict[str, Any]] = None,
) -> Path:
    """Atomically write a canonical compressed HDF5 bag with physical micron coordinates."""
    out_path = Path(h5_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    feats_f32 = np.asarray(features, dtype=np.float32)
    if feats_f32.ndim != 2 or feats_f32.shape[0] == 0:
        raise ValueError(f"Bag '{slide_id}' features must be non-empty 2D, got {feats_f32.shape}")
    if not np.isfinite(feats_f32).all():
        raise ValueError(f"Bag '{slide_id}' features contain NaN/Inf values")

    px_i32 = np.asarray(coords_px, dtype=np.int32)
    if px_i32.shape != (feats_f32.shape[0], 2):
        raise ValueError(
            f"Bag '{slide_id}' coords_px shape {px_i32.shape} does not match features {feats_f32.shape}"
        )

    if coords_um is None:
        um_f32 = (px_i32.astype(np.float32) * float(mpp)).astype(np.float32)
    else:
        um_f32 = np.asarray(coords_um, dtype=np.float32)
        if um_f32.shape != (feats_f32.shape[0], 2):
            raise ValueError(
                f"Bag '{slide_id}' coords_um shape {um_f32.shape} does not match features {feats_f32.shape}"
            )

    tmp_path = out_path.with_name(f".{out_path.name}.tmp.{os.getpid()}")
    try:
        with h5py.File(tmp_path, "w") as hf:
            hf.create_dataset("features", data=feats_f32, compression="gzip", compression_opts=4)
            hf.create_dataset("coords_px", data=px_i32, compression="gzip", compression_opts=4)
            hf.create_dataset("coords_um", data=um_f32, compression="gzip", compression_opts=4)
            hf.attrs["slide_id"] = str(slide_id)
            hf.attrs["backbone"] = str(backbone)
            hf.attrs["feature_dim"] = int(feats_f32.shape[1])
            hf.attrs["n_patches"] = int(feats_f32.shape[0])
            hf.attrs["mpp"] = float(mpp)
            hf.attrs["tile_um"] = float(tile_um)
            hf.attrs["qc_preset"] = str(qc_preset)
            if extra_attrs:
                for k, v in extra_attrs.items():
                    if v is not None:
                        hf.attrs[str(k)] = v
        os.replace(tmp_path, out_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return out_path


def read_bag(h5_path: Union[str, Path], fallback_mpp: float = 0.5, fallback_tile_um: float = 256.0) -> BagData:
    """
    Read a canonical ``.h5`` feature bag, falling back cleanly to legacy ``coordinates`` / ``coords``
    and deriving ``coords_um`` when absent.
    """
    path = Path(h5_path)
    if not path.is_file():
        raise FileNotFoundError(f"Feature bag not found: {path}")

    with h5py.File(path, "r") as hf:
        if "features" not in hf:
            raise ValueError(f"Feature bag {path} missing required 'features' dataset")
        feats = np.asarray(hf["features"][:], dtype=np.float32)
        if feats.ndim == 1:
            feats = feats.reshape(1, -1)
        if feats.ndim != 2 or feats.shape[0] == 0:
            raise ValueError(f"Feature bag {path} has invalid empty/shape features: {feats.shape}")
        if not np.isfinite(feats).all():
            raise ValueError(f"Feature bag {path} contains NaN/Inf features")

        attrs = hf.attrs
        raw_mpp = attrs.get("mpp", attrs.get("mpp_x", attrs.get("target_mpp", fallback_mpp)))
        try:
            mpp = float(raw_mpp)
            if not np.isfinite(mpp) or mpp <= 0.0:
                mpp = float(fallback_mpp)
        except (TypeError, ValueError):
            mpp = float(fallback_mpp)

        raw_tile_um = attrs.get("tile_um", None)
        if raw_tile_um is not None:
            try:
                tile_um = float(raw_tile_um)
                if not np.isfinite(tile_um) or tile_um <= 0.0:
                    tile_um = float(fallback_tile_um)
            except (TypeError, ValueError):
                tile_um = float(fallback_tile_um)
        elif "tile_size" in attrs:
            try:
                tile_um = float(attrs["tile_size"]) * mpp
            except (TypeError, ValueError):
                tile_um = float(fallback_tile_um)
        else:
            tile_um = float(fallback_tile_um)

        if "coords_px" in hf:
            coords_px = np.asarray(hf["coords_px"][:], dtype=np.int32)
        elif "coordinates" in hf:
            coords_px = np.asarray(hf["coordinates"][:], dtype=np.int32)
        elif "coords" in hf:
            coords_px = np.asarray(hf["coords"][:], dtype=np.int32)
        else:
            raise ValueError(f"Feature bag {path} missing coordinates ('coords_px', 'coordinates', or 'coords')")

        if coords_px.shape != (feats.shape[0], 2):
            raise ValueError(f"Feature bag {path} coordinate shape {coords_px.shape} != ({feats.shape[0]}, 2)")

        if "coords_um" in hf:
            coords_um = np.asarray(hf["coords_um"][:], dtype=np.float32)
            if coords_um.shape != (feats.shape[0], 2):
                raise ValueError(f"Feature bag {path} coords_um shape {coords_um.shape} != ({feats.shape[0]}, 2)")
        else:
            coords_um = (coords_px.astype(np.float32) * mpp).astype(np.float32)

        slide_id = str(attrs.get("slide_id", path.stem))
        backbone = str(attrs.get("backbone", "unknown"))
        qc_preset = str(attrs.get("qc_preset", "standard_he"))

    return BagData(
        features=feats,
        coords_px=coords_px,
        coords_um=coords_um,
        slide_id=slide_id,
        backbone=backbone,
        feature_dim=int(feats.shape[1]),
        n_patches=int(feats.shape[0]),
        mpp=mpp,
        tile_um=tile_um,
        qc_preset=qc_preset,
    )
