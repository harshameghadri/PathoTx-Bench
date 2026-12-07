#!/usr/bin/env python3
"""
Data Integrity Verification
Verify that all components of the PathoTx-Bench cohort are properly paired, formatted, and config-compatible.
"""

import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import h5py
import numpy as np
import pandas as pd
import yaml

PAIRING_CSV = "data/mappings/paired_samples_full_cohort.csv"
EXPR_DIR = "data/expression"
FEATURES_DIR = "data/features"
CONFIG_PATH = "config.yaml"
SUMMARY_PATH = "manifests/data_verification_summary.json"


def _find_feature_files(features_dir: str = FEATURES_DIR) -> List[Path]:
    """Locate per-slide HDF5 feature bags in slide_features/ with fallback to root features dir."""
    base = Path(features_dir)
    slide_features_dir = base / "slide_features"
    if slide_features_dir.is_dir():
        slide_h5s = sorted(slide_features_dir.glob("*.h5"))
        if slide_h5s:
            return slide_h5s
    if base.is_dir():
        return sorted(base.glob("*.h5"))
    return []


def _read_h5_bag(h5_path: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Read feature matrix and coordinates ('coordinates' or 'coords') from an HDF5 bag."""
    with h5py.File(h5_path, "r") as f:
        features = f["features"][:]
        if "coordinates" in f:
            coords = f["coordinates"][:]
        elif "coords" in f:
            coords = f["coords"][:]
        else:
            raise KeyError(f"Neither 'coordinates' nor 'coords' found in {h5_path}")
    return features, coords


def _find_expression_files(expr_dir: str = EXPR_DIR) -> List[Path]:
    """Locate STAR RNA-seq .tsv files (falling back to .tsv.gz if present)."""
    base = Path(expr_dir)
    if not base.is_dir():
        return []
    tsvs = sorted(base.glob("*.tsv"))
    if tsvs:
        return tsvs
    return sorted(base.glob("*.tsv.gz"))


def _load_star_tsv(tsv_path: Path) -> pd.DataFrame:
    """Load a GDC STAR gene counts TSV and strip non-gene N_* summary rows."""
    compression = "gzip" if str(tsv_path).endswith(".gz") else None
    df = pd.read_csv(tsv_path, sep="\t", comment="#", compression=compression)
    if "gene_id" in df.columns:
        df = df[~df["gene_id"].astype(str).str.startswith("N_")].copy()
        df = df.set_index("gene_id")
    else:
        df = df[~df.index.astype(str).str.startswith("N_")].copy()
    return df


def _load_paired_cohort(mapping_path: str = PAIRING_CSV) -> pd.DataFrame:
    """Load paired cohort table and filter to tissue-matched WSI/RNA pairs."""
    df = pd.read_csv(mapping_path)
    if "sample_type_wsi" in df.columns and "sample_type_rna" in df.columns:
        df = df[df["sample_type_wsi"] == df["sample_type_rna"]].copy()
    if "standard_barcode" not in df.columns and "patient_barcode" in df.columns:
        df["standard_barcode"] = df["patient_barcode"]
    if "slide_id" not in df.columns and "wsi_filename" in df.columns:
        df["slide_id"] = df["wsi_filename"].map(lambda x: Path(str(x)).stem)
    return df


def verify_expression_data(expr_dir: str = EXPR_DIR) -> bool:
    """Verify STAR RNA-seq expression files are present and valid."""
    print("📊 Verifying Expression Data...")

    expr_files = _find_expression_files(expr_dir)
    if not expr_files:
        print(f"   ❌ No expression files found in {expr_dir}")
        return False

    try:
        sample_files = expr_files[:5]
        gene_counts = []
        values_list = []
        missing_count = 0
        total_count = 0

        for tsv_path in sample_files:
            df = _load_star_tsv(tsv_path)
            if df.empty:
                raise ValueError(f"Empty expression table in {tsv_path}")
            if "tpm_unstranded" in df.columns:
                series = pd.to_numeric(df["tpm_unstranded"], errors="coerce")
            else:
                num_cols = df.select_dtypes(include=[np.number]).columns
                if len(num_cols) == 0:
                    raise ValueError(f"No numeric expression columns in {tsv_path}")
                series = df[num_cols[0]]

            gene_counts.append(len(series))
            missing_count += int(series.isna().sum())
            total_count += int(len(series))
            values_list.append(series.dropna().to_numpy())

        all_vals = np.concatenate(values_list)
        missing_pct = (missing_count / max(total_count, 1)) * 100.0
        print(f"   ✅ Expression TSV files: {len(expr_files)}")
        print(f"   ✅ Genes per file (sampled {len(sample_files)}): {gene_counts[0]}")
        print(f"   ✅ Missing values: {missing_pct:.2f}%")
        print(f"   ✅ Expression range: {float(all_vals.min()):.2f} to {float(all_vals.max()):.2f}")
        return True

    except Exception as e:
        print(f"   ❌ Error loading expression data: {e}")
        return False


def verify_feature_files(features_dir: str = FEATURES_DIR) -> bool:
    """Verify per-slide HDF5 feature bags are readable and properly formatted."""
    print("\n🔬 Verifying Feature Files...")

    feature_files = _find_feature_files(features_dir)
    if not feature_files:
        print(f"   ❌ No feature .h5 files found under {features_dir}")
        return False

    print(f"   ✅ Found {len(feature_files)} feature files")

    for ffile in feature_files[:3]:
        try:
            features, coords = _read_h5_bag(ffile)
            if features.ndim != 2 or coords.ndim != 2 or features.shape[0] != coords.shape[0]:
                raise ValueError(f"Shape mismatch: features={features.shape}, coords={coords.shape}")
            if features.shape[0] == 0:
                raise ValueError("Zero patches in feature bag")
            print(f"   ✅ {ffile.name}: {features.shape[0]} patches, {features.shape[1]}D features")
        except Exception as e:
            print(f"   ❌ Error reading {ffile.name}: {e}")
            return False

    return True


def verify_sample_pairing(
    mapping_path: str = PAIRING_CSV,
    expr_dir: str = EXPR_DIR,
    features_dir: str = FEATURES_DIR,
) -> bool:
    """Verify that samples are properly paired across RNA-seq and feature HDF5 bags."""
    print("\n🔗 Verifying Sample Pairing...")

    if not os.path.exists(mapping_path):
        print(f"   ❌ Paired samples file not found: {mapping_path}")
        return False

    paired_df = _load_paired_cohort(mapping_path)
    if paired_df.empty:
        print("   ❌ Paired cohort table is empty")
        return False
    print(f"   ✅ Paired tissue-matched entries: {len(paired_df)}")

    expr_files = _find_expression_files(expr_dir)
    if not expr_files:
        print("   ❌ No expression files available for pairing check")
        return False

    expr_names = {p.name for p in expr_files}
    if "rna_filename" in paired_df.columns:
        expr_matched = int(paired_df["rna_filename"].isin(expr_names).sum())
    else:
        expr_barcodes = {p.stem[:12] for p in expr_files}
        expr_matched = int(paired_df["standard_barcode"].astype(str).str[:12].isin(expr_barcodes).sum())
    expr_rate = expr_matched / len(paired_df)
    print(f"   ✅ Expression matches: {expr_matched}/{len(paired_df)} ({expr_rate * 100:.1f}%)")

    feature_files = _find_feature_files(features_dir)
    if not feature_files:
        print("   ❌ No feature files available for pairing check")
        return False

    feature_slide_ids = {f.stem for f in feature_files}
    feat_matched = int(paired_df["slide_id"].isin(feature_slide_ids).sum())
    feat_rate = feat_matched / len(paired_df)
    print(f"   ✅ Feature matches: {feat_matched}/{len(paired_df)} ({feat_rate * 100:.1f}%)")

    return bool(expr_rate > 0.95 and feat_rate > 0.95)


def verify_config_compatibility(config_path: str = CONFIG_PATH) -> bool:
    """Verify configuration paths, feature dimensions, and gene counts match cohort data."""
    print("\n⚙️  Verifying Configuration Compatibility...")

    if not os.path.exists(config_path):
        print(f"   ❌ Config file not found: {config_path}")
        return False

    try:
        with open(config_path, "r") as f:
            config = yaml.safe_load(f) or {}

        expected_paths = [PAIRING_CSV, EXPR_DIR, FEATURES_DIR]
        all_paths_exist = True
        for path in expected_paths:
            if os.path.exists(path):
                print(f"   ✅ Path exists: {path}")
            else:
                print(f"   ❌ Path missing: {path}")
                all_paths_exist = False

        if not all_paths_exist:
            return False

        model_cfg = config.get("training", {}).get("model", {})
        config_dim = model_cfg.get("fdim", 0)

        feature_files = _find_feature_files(FEATURES_DIR)
        feature_dim = 0
        if feature_files:
            features, _ = _read_h5_bag(feature_files[0])
            feature_dim = int(features.shape[1])
        elif os.path.exists("manifests/features_summary.json"):
            with open("manifests/features_summary.json", "r") as f:
                feature_dim = int(json.load(f).get("feature_dimension", 0))

        if feature_dim > 0 and feature_dim == config_dim:
            print(f"   ✅ Feature dimensions match: {feature_dim}")
        else:
            print(f"   ❌ Feature dimension mismatch: features={feature_dim}, config={config_dim}")
            return False

        top_genes = config.get("expression", {}).get("filter_top_genes")
        out_dim = model_cfg.get("out_dim")
        if top_genes is not None and out_dim is not None and top_genes != out_dim:
            print(f"   ❌ Gene count mismatch: filter_top_genes={top_genes}, out_dim={out_dim}")
            return False

        return True

    except Exception as e:
        print(f"   ❌ Error checking config: {e}")
        return False


def create_final_summary(
    results: Optional[List[bool]] = None,
    output_path: str = SUMMARY_PATH,
) -> Dict:
    """Create final data summary reflecting verified cohort status."""
    print("\n📋 Creating Final Data Summary...")

    readiness = bool(results) and all(bool(r) for r in results)
    summary = {
        "verification_timestamp": pd.Timestamp.now().isoformat(),
        "data_components": {},
        "pipeline_readiness": readiness,
    }

    expr_files = _find_expression_files(EXPR_DIR)
    if expr_files:
        sample_df = _load_star_tsv(expr_files[0])
        total_mb = sum(
            p.stat().st_size for p in expr_files if p.exists()
        ) / (1024 * 1024)
        summary["data_components"]["expression"] = {
            "genes": int(sample_df.shape[0]),
            "samples": len(expr_files),
            "total_size_mb": round(total_mb, 2),
        }

    feature_files = _find_feature_files(FEATURES_DIR)
    if feature_files:
        total_patches = 0
        sampled = 0
        feature_dim = 0
        for ffile in feature_files[:10]:
            try:
                feats, _ = _read_h5_bag(ffile)
                total_patches += int(feats.shape[0])
                feature_dim = int(feats.shape[1])
                sampled += 1
            except Exception:
                pass
        avg_patches = int(total_patches / max(sampled, 1))
        total_mb = sum(f.stat().st_size for f in feature_files) / (1024 * 1024)
        summary["data_components"]["features"] = {
            "slides": len(feature_files),
            "avg_patches_per_slide": avg_patches,
            "feature_dimension": feature_dim,
            "total_size_mb": round(total_mb, 2),
        }

    if os.path.exists(PAIRING_CSV):
        paired_df = _load_paired_cohort(PAIRING_CSV)
        summary["data_components"]["paired_samples"] = int(len(paired_df))
        summary["data_components"]["unique_patients"] = int(
            paired_df["standard_barcode"].astype(str).str[:12].nunique()
        )

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"   ✅ Summary saved: {output_path}")
    return summary


def main() -> int:
    print("🎯 TCGA Colorectal Data Verification")
    print("=" * 50)

    results = [
        verify_expression_data(),
        verify_feature_files(),
        verify_sample_pairing(),
        verify_config_compatibility(),
    ]

    create_final_summary(results=results)

    print("\n🎉 Verification Complete!")
    print("=" * 30)

    success_rate = sum(results) / len(results) * 100.0
    if all(results):
        print("✅ All verifications passed! Pipeline ready for training.")
        return 0

    print(f"⚠️  {success_rate:.0f}% verification success rate")
    print("   Some issues found. Check output above for details.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
