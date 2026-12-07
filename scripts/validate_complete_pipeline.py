#!/usr/bin/env python3
"""
Complete Pipeline Validation
Validate the PathoTx-Bench cohort data, splits, and feature/expression alignment end-to-end.
"""

import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import h5py
import numpy as np
import pandas as pd
from scipy.special import softmax

PAIRING_CSV = "data/mappings/paired_samples_full_cohort.csv"
EXPR_DIR = "data/expression"
FEATURES_DIR = "data/features"
SPLITS_DIR = "splits"
REPORT_PATH = "manifests/pipeline_validation_report.json"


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


def _resolve_feature_file(slide_id: str, features_dir: str = FEATURES_DIR) -> Optional[Path]:
    """Resolve a single slide's HDF5 path, checking slide_features/ before root features dir."""
    base = Path(features_dir)
    candidates = [
        base / "slide_features" / f"{slide_id}.h5",
        base / f"{slide_id}.h5",
    ]
    for cand in candidates:
        if cand.exists():
            return cand
    return None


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
    """Load the cohort pairing table, restricting to tissue-matched WSI/RNA pairs."""
    df = pd.read_csv(mapping_path)
    if "sample_type_wsi" in df.columns and "sample_type_rna" in df.columns:
        df = df[df["sample_type_wsi"] == df["sample_type_rna"]].copy()
    if "standard_barcode" not in df.columns and "patient_barcode" in df.columns:
        df["standard_barcode"] = df["patient_barcode"]
    if "slide_id" not in df.columns and "wsi_filename" in df.columns:
        df["slide_id"] = df["wsi_filename"].map(lambda x: Path(str(x)).stem)
    return df


def validate_data_availability() -> bool:
    """Validate all required data components are available."""
    print("📊 Validating Data Availability...")

    required_files = [
        PAIRING_CSV,
        f"{SPLITS_DIR}/train_samples.csv",
        f"{SPLITS_DIR}/val_samples.csv",
        f"{SPLITS_DIR}/test_samples.csv",
    ]
    required_dirs = [EXPR_DIR, FEATURES_DIR, SPLITS_DIR]

    all_present = True

    for file_path in required_files:
        if os.path.exists(file_path):
            print(f"   ✅ {file_path}")
        else:
            print(f"   ❌ {file_path}")
            all_present = False

    for dir_path in required_dirs:
        if os.path.exists(dir_path):
            n_files = len(list(Path(dir_path).glob("*")))
            print(f"   ✅ {dir_path}/ ({n_files} entries)")
        else:
            print(f"   ❌ {dir_path}/")
            all_present = False

    expr_files = _find_expression_files()
    if expr_files:
        print(f"   ✅ {EXPR_DIR}/*.tsv ({len(expr_files)} STAR RNA-seq files)")
    else:
        print(f"   ❌ No STAR expression files found in {EXPR_DIR}/")
        all_present = False

    feature_files = _find_feature_files()
    if feature_files:
        print(f"   ✅ Feature bags ({len(feature_files)} .h5 files)")
    else:
        print(f"   ❌ No feature .h5 files found in {FEATURES_DIR}/")
        all_present = False

    return all_present


def validate_data_loading() -> bool:
    """Test data loading functionality across RNA-seq, HDF5 features, and splits."""
    print("\n🔬 Validating Data Loading...")

    try:
        expr_files = _find_expression_files()
        if not expr_files:
            raise FileNotFoundError(f"No expression files found in {EXPR_DIR}")

        expr_df = _load_star_tsv(expr_files[0])
        if expr_df.empty:
            raise ValueError(f"Loaded empty expression table from {expr_files[0]}")
        print(f"   ✅ STAR expression sample: {expr_df.shape} ({len(expr_files)} total TSV files)")

        feature_files = _find_feature_files()
        if not feature_files:
            raise FileNotFoundError(f"No .h5 feature files found in {FEATURES_DIR}")

        features, coords = _read_h5_bag(feature_files[0])
        if features.ndim != 2 or coords.ndim != 2 or features.shape[0] != coords.shape[0]:
            raise ValueError(f"Invalid H5 shapes in {feature_files[0]}: {features.shape}, {coords.shape}")
        print(f"   ✅ Feature file ({feature_files[0].name}): {features.shape} features, {coords.shape} coordinates")

        train_df = pd.read_csv(f"{SPLITS_DIR}/train_samples.csv")
        val_df = pd.read_csv(f"{SPLITS_DIR}/val_samples.csv")
        test_df = pd.read_csv(f"{SPLITS_DIR}/test_samples.csv")
        print(f"   ✅ Splits: {len(train_df)} train, {len(val_df)} val, {len(test_df)} test")

        return True

    except Exception as e:
        print(f"   ❌ Data loading error: {e}")
        return False


def validate_data_compatibility() -> bool:
    """Validate data compatibility across modalities and patient-level splits."""
    print("\n🔗 Validating Data Compatibility...")

    try:
        paired_df = _load_paired_cohort()
        if paired_df.empty:
            raise ValueError("Paired cohort table is empty after tissue-type filtering")

        expr_files = _find_expression_files()
        expr_names = {p.name for p in expr_files}
        if "rna_filename" in paired_df.columns:
            expr_matches = int(paired_df["rna_filename"].isin(expr_names).sum())
        else:
            expr_stems = {p.stem[:12] for p in expr_files}
            expr_matches = int(paired_df["standard_barcode"].str[:12].isin(expr_stems).sum())
        match_rate = expr_matches / len(paired_df) * 100.0
        print(f"   ✅ Expression-sample match rate: {match_rate:.1f}% ({expr_matches}/{len(paired_df)})")

        feature_files = _find_feature_files()
        feature_slide_ids = {f.stem for f in feature_files}
        feature_matches = int(paired_df["slide_id"].isin(feature_slide_ids).sum())
        feature_match_rate = feature_matches / len(paired_df) * 100.0
        print(f"   ✅ Feature-sample match rate: {feature_match_rate:.1f}% ({feature_matches}/{len(paired_df)})")

        train_df = pd.read_csv(f"{SPLITS_DIR}/train_samples.csv")
        val_df = pd.read_csv(f"{SPLITS_DIR}/val_samples.csv")
        test_df = pd.read_csv(f"{SPLITS_DIR}/test_samples.csv")

        train_patients = set(train_df["standard_barcode"].astype(str).str[:12])
        val_patients = set(val_df["standard_barcode"].astype(str).str[:12])
        test_patients = set(test_df["standard_barcode"].astype(str).str[:12])

        all_split_patients = train_patients | val_patients | test_patients
        original_patients = set(paired_df["standard_barcode"].astype(str).str[:12])
        split_integrity = all_split_patients == original_patients
        print(f"   ✅ Split integrity: {'PASS' if split_integrity else 'FAIL'}")

        no_leakage = (
            len(train_patients & val_patients) == 0
            and len(train_patients & test_patients) == 0
            and len(val_patients & test_patients) == 0
        )
        print(f"   ✅ No patient leakage: {'PASS' if no_leakage else 'FAIL'}")

        return bool(match_rate > 95 and feature_match_rate > 95 and split_integrity and no_leakage)

    except Exception as e:
        print(f"   ❌ Compatibility check error: {e}")
        return False


def validate_mock_training() -> bool:
    """Test a lightweight attention aggregation step on real feature/RNA files."""
    print("\n🏋️ Validating Mock Training Step...")

    try:
        train_df = pd.read_csv(f"{SPLITS_DIR}/train_samples.csv")

        feature_file = None
        selected_row = None
        for _, row in train_df.iterrows():
            cand = _resolve_feature_file(str(row["slide_id"]))
            if cand is not None:
                feature_file = cand
                selected_row = row
                break

        if feature_file is None or selected_row is None:
            raise FileNotFoundError("No training slide HDF5 feature file found")

        features, _ = _read_h5_bag(feature_file)
        print(f"   ✅ Mock feature loading ({feature_file.name}): {features.shape}")

        expr_path = None
        if "rna_filename" in selected_row and pd.notna(selected_row["rna_filename"]):
            cand_expr = Path(EXPR_DIR) / str(selected_row["rna_filename"])
            if cand_expr.exists():
                expr_path = cand_expr
        if expr_path is None:
            expr_files = _find_expression_files()
            if not expr_files:
                raise FileNotFoundError(f"No expression TSV files found in {EXPR_DIR}")
            expr_path = expr_files[0]

        expr_df = _load_star_tsv(expr_path)
        if "tpm_unstranded" in expr_df.columns:
            sample_expr = expr_df["tpm_unstranded"].dropna()
        else:
            numeric_cols = expr_df.select_dtypes(include=[np.number]).columns
            sample_expr = expr_df[numeric_cols[0]].dropna()
        print(f"   ✅ Mock expression loading ({expr_path.name}): {len(sample_expr)} genes")

        n_patches = features.shape[0]
        mock_attention = softmax(np.random.randn(n_patches))
        mock_aggregated = np.average(features, axis=0, weights=mock_attention)
        print(f"   ✅ Mock attention aggregation: {mock_aggregated.shape}")

        mock_prediction = np.random.randn(len(sample_expr))
        print(f"   ✅ Mock prediction: {mock_prediction.shape}")

        return True

    except Exception as e:
        print(f"   ❌ Mock training error: {e}")
        return False


def create_validation_report(
    validation_results: Optional[Dict[str, bool]] = None,
    output_path: str = REPORT_PATH,
) -> Dict:
    """Create final validation report with honest READY/FAILED status."""
    print("\n📋 Creating Validation Report...")

    results_dict = {str(k): bool(v) for k, v in (validation_results or {}).items()}
    all_passed = bool(results_dict) and all(results_dict.values())

    report = {
        "validation_timestamp": pd.Timestamp.now().isoformat(),
        "pipeline_status": "READY" if all_passed else "FAILED",
        "data_summary": {},
        "validation_results": results_dict,
        "next_steps": [
            "1. Activate environment: source .venv/bin/activate",
            "2. Run tests: .venv/bin/pytest -v tests/",
            "3. Run full cohort training: .venv/bin/python scripts/run_full_cohort_training.py --out-dir results/full_cohort_v3 --device cuda",
            "4. Run biology & heatmap analysis: .venv/bin/python scripts/run_cohort_biology_and_heatmaps.py --results-dir results/full_cohort_v3 --device cuda",
        ],
    }

    if os.path.exists(PAIRING_CSV):
        paired_df = _load_paired_cohort()
        report["data_summary"]["total_samples"] = int(len(paired_df))
        report["data_summary"]["unique_patients"] = int(
            paired_df["standard_barcode"].astype(str).str[:12].nunique()
        )

    feature_files = _find_feature_files()
    if feature_files:
        report["data_summary"]["feature_files"] = len(feature_files)

    expr_files = _find_expression_files()
    if expr_files:
        report["data_summary"]["expression_files"] = len(expr_files)

    split_info_path = Path(SPLITS_DIR) / "split_info.json"
    if split_info_path.exists():
        with open(split_info_path, "r") as f:
            report["data_summary"]["splits"] = json.load(f)

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, "w") as f:
        json.dump(report, f, indent=2)

    print(f"   ✅ Report saved: {output_path} (status={report['pipeline_status']})")
    return report


def main() -> int:
    print("🎯 TCGA Colorectal Pipeline Validation")
    print("=" * 50)

    validation_steps = [
        ("Data Availability", validate_data_availability),
        ("Data Loading", validate_data_loading),
        ("Data Compatibility", validate_data_compatibility),
        ("Mock Training", validate_mock_training),
    ]

    validation_results: Dict[str, bool] = {}

    for step_name, step_func in validation_steps:
        try:
            validation_results[step_name] = bool(step_func())
        except Exception as e:
            print(f"   ❌ {step_name} failed: {e}")
            validation_results[step_name] = False

    report = create_validation_report(validation_results)

    n_passed = sum(validation_results.values())
    n_total = len(validation_results)
    success_rate = n_passed / n_total * 100.0

    print("\n🎉 Pipeline Validation Complete!")
    print("=" * 40)
    print(f"Success Rate: {success_rate:.0f}% ({n_passed}/{n_total} checks passed)")
    print(f"Pipeline Status: {report['pipeline_status']}")

    if report["pipeline_status"] == "READY":
        print("✅ Pipeline is ready for training!")
        print("\n📊 Dataset Summary:")
        for key, value in report.get("data_summary", {}).items():
            print(f"   • {key}: {value}")
        return 0

    print("⚠️  Some validation steps failed. Check output above.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
