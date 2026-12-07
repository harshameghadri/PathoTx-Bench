"""
Universal tissue-agnostic samplesheet validation and cohort topology inspection.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

REQUIRED_COLUMNS: Tuple[str, ...] = ("patient_id", "sample_id", "slide_id", "slide_path")
OPTIONAL_COLUMNS: Tuple[str, ...] = (
    "expr_path",
    "cohort_id",
    "tissue_type",
    "specimen_prep",
    "tissue_state",
    "site_id",
    "mpp",
    "split",
)
VALID_SPECIMEN_PREPS = frozenset({"ffpe", "frozen", "other"})
VALID_SPLITS = frozenset({"", "train", "val", "test"})


@dataclass
class SamplesheetReport:
    """Summary of a validated universal ``samplesheet.csv``."""

    samplesheet_path: str
    n_rows: int
    n_patients: int
    n_samples: int
    n_slides: int
    multi_slide_patients: List[str]
    paired_specimen_prep_patients: List[str]
    has_paired_specimen_prep: bool
    specimen_preps: Dict[str, int]
    tissue_types: Dict[str, int]
    site_ids: Dict[str, int]
    expr_mode: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "samplesheet_path": self.samplesheet_path,
            "n_rows": self.n_rows,
            "n_patients": self.n_patients,
            "n_samples": self.n_samples,
            "n_slides": self.n_slides,
            "n_multi_slide_patients": len(self.multi_slide_patients),
            "multi_slide_patients": self.multi_slide_patients,
            "n_paired_specimen_prep_patients": len(self.paired_specimen_prep_patients),
            "paired_specimen_prep_patients": self.paired_specimen_prep_patients,
            "has_paired_specimen_prep": self.has_paired_specimen_prep,
            "specimen_preps": self.specimen_preps,
            "tissue_types": self.tissue_types,
            "site_ids": self.site_ids,
            "expr_mode": self.expr_mode,
        }


def _resolve_input_path(raw_path: str, base_dir: Path) -> Path:
    """Resolve a path relative to samplesheet directory first, then CWD, without touching missing files."""
    p = Path(str(raw_path).strip())
    if p.is_absolute():
        return p
    rel_to_sheet = base_dir / p
    if rel_to_sheet.exists():
        return rel_to_sheet
    return p


def load_and_validate_samplesheet(
    samplesheet_path: Union[str, Path],
    expr_matrix_path: Optional[Union[str, Path]] = None,
    verify_files: bool = True,
    require_expr: bool = False,
) -> Tuple[pd.DataFrame, SamplesheetReport]:
    """
    Load and strictly validate a universal ``samplesheet.csv``.

    All IDs (``patient_id``, ``sample_id``, ``slide_id``, ``site_id``) are treated strictly
    as opaque strings so CPTAC, GTEx, hospital, synthetic, and TCGA cohorts work identically.
    Missing files or malformed entries fail fast instead of silently zero-filling.
    """
    sheet_path = Path(samplesheet_path)
    if not sheet_path.is_file():
        raise FileNotFoundError(f"Samplesheet not found: {sheet_path}")

    df = pd.read_csv(sheet_path, dtype=str, keep_default_na=False)
    if df.empty:
        raise ValueError(f"Samplesheet is empty: {sheet_path}")

    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Samplesheet missing required columns: {missing_cols}")

    df = df.copy()
    for col in REQUIRED_COLUMNS:
        df[col] = df[col].astype(str).str.strip()
        if (df[col] == "").any():
            bad_rows = df.index[df[col] == ""].tolist()[:5]
            raise ValueError(f"Samplesheet has empty '{col}' at row indices {bad_rows}")

    # Enforce unique slide_id (1 row = 1 WSI)
    dup_slides = df["slide_id"][df["slide_id"].duplicated()].unique().tolist()
    if dup_slides:
        raise ValueError(f"Duplicate slide_id entries in samplesheet (1 row = 1 WSI): {dup_slides[:5]}")

    # Normalize optional columns with safe opaque defaults
    defaults = {
        "expr_path": "",
        "cohort_id": "default",
        "tissue_type": "unknown",
        "specimen_prep": "other",
        "tissue_state": "unknown",
        "site_id": "unknown",
        "mpp": "",
        "split": "",
    }
    for col, default_val in defaults.items():
        if col not in df.columns:
            df[col] = default_val
        else:
            cleaned = df[col].astype(str).str.strip()
            df[col] = cleaned.where(cleaned != "", default_val)

    df["specimen_prep"] = df["specimen_prep"].str.lower()
    invalid_preps = sorted(set(df["specimen_prep"]) - VALID_SPECIMEN_PREPS)
    if invalid_preps:
        raise ValueError(
            f"Invalid specimen_prep values {invalid_preps}; expected one of {sorted(VALID_SPECIMEN_PREPS)}"
        )

    df["split"] = df["split"].str.lower()
    invalid_splits = sorted(set(df["split"]) - VALID_SPLITS)
    if invalid_splits:
        raise ValueError(f"Invalid split values {invalid_splits}; expected train/val/test or empty")

    # Enforce patient-disjointness if split column is populated
    populated_splits = df[df["split"] != ""]
    if not populated_splits.empty:
        multi_split = populated_splits.groupby("patient_id")["split"].nunique()
        conflicting = multi_split[multi_split > 1].index.tolist()
        if conflicting:
            raise ValueError(
                f"Patients assigned to multiple splits in samplesheet: {conflicting[:5]}"
            )

    # Validate optional MPP column
    parsed_mpp: List[float] = []
    for idx, raw_mpp in enumerate(df["mpp"].tolist()):
        if raw_mpp == "" or raw_mpp.lower() in {"na", "nan", "none"}:
            parsed_mpp.append(float("nan"))
            continue
        try:
            val = float(raw_mpp)
        except ValueError as exc:
            raise ValueError(f"Non-numeric mpp '{raw_mpp}' at row {idx}") from exc
        if not np.isfinite(val) or val <= 0.0:
            raise ValueError(f"Invalid non-positive mpp '{raw_mpp}' at row {idx}")
        parsed_mpp.append(val)
    df["mpp"] = parsed_mpp

    # Resolve paths and fail fast on missing files
    base_dir = sheet_path.parent
    resolved_slide_paths: List[str] = []
    for raw_slide in df["slide_path"].tolist():
        sp = _resolve_input_path(raw_slide, base_dir)
        if verify_files and not sp.is_file():
            raise FileNotFoundError(f"Missing WSI slide_path in samplesheet: {sp}")
        resolved_slide_paths.append(str(sp))
    df["slide_path"] = resolved_slide_paths

    has_expr_paths = bool((df["expr_path"] != "").all())
    any_expr_paths = bool((df["expr_path"] != "").any())
    if any_expr_paths and not has_expr_paths:
        raise ValueError("Samplesheet has mixed empty and non-empty 'expr_path' values.")

    if has_expr_paths:
        resolved_expr_paths: List[str] = []
        for raw_expr in df["expr_path"].tolist():
            ep = _resolve_input_path(raw_expr, base_dir)
            if verify_files and not ep.is_file():
                raise FileNotFoundError(f"Missing expr_path in samplesheet: {ep}")
            resolved_expr_paths.append(str(ep))
        df["expr_path"] = resolved_expr_paths
        expr_mode = "per_sample"
    elif expr_matrix_path is not None:
        em_path = _resolve_input_path(str(expr_matrix_path), base_dir)
        if verify_files and not em_path.is_file():
            raise FileNotFoundError(f"Missing cohort expression matrix: {em_path}")
        expr_mode = "combined_matrix"
    elif require_expr:
        raise ValueError(
            "No expression source provided: supply 'expr_path' column in samplesheet or 'expr_matrix' in config."
        )
    else:
        expr_mode = "none"

    # Auto-detect multi-slide bags and paired specimen_prep cohorts
    slides_per_patient = df.groupby("patient_id")["slide_id"].nunique()
    multi_slide_patients = sorted(slides_per_patient[slides_per_patient > 1].index.tolist())

    preps_per_patient = df.groupby("patient_id")["specimen_prep"].nunique()
    paired_prep_patients = sorted(preps_per_patient[preps_per_patient > 1].index.tolist())

    report = SamplesheetReport(
        samplesheet_path=str(sheet_path),
        n_rows=int(len(df)),
        n_patients=int(df["patient_id"].nunique()),
        n_samples=int(df["sample_id"].nunique()),
        n_slides=int(df["slide_id"].nunique()),
        multi_slide_patients=multi_slide_patients,
        paired_specimen_prep_patients=paired_prep_patients,
        has_paired_specimen_prep=bool(len(paired_prep_patients) > 0),
        specimen_preps={str(k): int(v) for k, v in df["specimen_prep"].value_counts().items()},
        tissue_types={str(k): int(v) for k, v in df["tissue_type"].value_counts().items()},
        site_ids={str(k): int(v) for k, v in df["site_id"].value_counts().items()},
        expr_mode=expr_mode,
    )
    return df, report
