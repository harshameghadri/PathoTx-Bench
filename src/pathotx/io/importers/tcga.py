"""
Isolated TCGA / GDC mapping importer translating TCGA barcodes, TSS hospital codes,
and ``-TS`` / ``-BS`` / ``-DX`` preparation suffixes into the universal ``samplesheet.csv``.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import pandas as pd

_TCGA_PATIENT_RE = re.compile(r"(TCGA-[A-Z0-9]{2}-[A-Z0-9]{4})", re.IGNORECASE)
_TCGA_SAMPLE_RE = re.compile(r"(TCGA-[A-Z0-9]{2}-[A-Z0-9]{4}-[0-9]{2}[A-Z]?)", re.IGNORECASE)
_TCGA_TSS_RE = re.compile(r"TCGA-([A-Z0-9]{2})-[A-Z0-9]{4}", re.IGNORECASE)

_SAMPLE_CODE_TO_STATE = {
    "01": "primary_tumor",
    "02": "recurrent_tumor",
    "06": "metastatic",
    "11": "solid_tissue_normal",
}

_TISSUE_STATE_PRIORITY = {
    "primary_tumor": 0,
    "recurrent_tumor": 1,
    "metastatic": 2,
    "solid_tissue_normal": 3,
}


def parse_tcga_patient_id(identifier: str) -> Optional[str]:
    """Extract canonical 12-character ``TCGA-XX-XXXX`` patient identifier."""
    if not identifier:
        return None
    m = _TCGA_PATIENT_RE.search(str(identifier).strip().upper())
    return m.group(1) if m else None


def parse_tcga_tss(identifier: str) -> str:
    """Extract 2-character TCGA Tissue Source Site (TSS) hospital code."""
    m = _TCGA_TSS_RE.search(str(identifier).strip().upper())
    return m.group(1) if m else "UNKNOWN"


def classify_tcga_specimen_prep(slide_identifier: str) -> str:
    """Classify TCGA slide preparation into ``ffpe``, ``frozen``, or ``other``."""
    stem = Path(str(slide_identifier)).stem.split(".")[0].upper()
    if "-DX" in stem:
        return "ffpe"
    if "-TS" in stem or "-BS" in stem or "-MS" in stem:
        return "frozen"
    return "other"


def normalize_tcga_tissue_state(raw_state: Optional[str], sample_barcode: Optional[str] = None) -> str:
    """Normalize TCGA sample type string or sample barcode suffix into ``tissue_state``."""
    if raw_state and str(raw_state).strip():
        return re.sub(r"[^a-z0-9]+", "_", str(raw_state).strip().lower()).strip("_")
    if sample_barcode:
        m = re.search(r"TCGA-[A-Z0-9]{2}-[A-Z0-9]{4}-([0-9]{2})", str(sample_barcode).upper())
        if m:
            return _SAMPLE_CODE_TO_STATE.get(m.group(1), "unknown")
    return "unknown"


def _resolve_gdc_file(base_dir: Path, filename: str, uuid: str = "") -> Optional[Path]:
    """Resolve a GDC file under ``base_dir`` checking flat and UUID-nested layouts."""
    fn = str(filename).strip()
    if not fn:
        return None
    candidates = [base_dir / fn]
    if uuid and str(uuid).strip():
        candidates.append(base_dir / str(uuid).strip() / fn)
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def import_tcga_to_samplesheet(
    mapping_csv: Union[str, Path],
    wsi_dir: Union[str, Path],
    expr_dir: Union[str, Path],
    out_csv: Union[str, Path],
    *,
    cohort_id: str = "tcga",
    tissue_type: str = "tcga",
    skip_missing: bool = False,
    allow_mismatched_tissue: bool = False,
    one_state_per_patient: bool = True,
) -> pd.DataFrame:
    """
    Convert a TCGA / GDC mapping CSV into a universal tissue-agnostic ``samplesheet.csv``.

    Supports both single-slide paired tables (e.g. ``paired_samples_full_cohort.csv``)
    and dual-modality wide tables (e.g. ``tcga_luad_paired_200pt.csv`` with frozen + ffpe WSIs).
    When ``one_state_per_patient`` is True (default), retains only slides belonging to each
    patient's highest-priority matched ``tissue_state`` (preferring ``primary_tumor``) so normal
    WSIs are never mixed into tumor patient bags.
    """
    map_path = Path(mapping_csv)
    if not map_path.is_file():
        raise FileNotFoundError(f"TCGA mapping CSV not found: {map_path}")

    df = pd.read_csv(map_path, dtype=str, keep_default_na=False)
    if df.empty:
        raise ValueError(f"TCGA mapping CSV is empty: {map_path}")

    wsi_root = Path(wsi_dir)
    expr_root = Path(expr_dir)
    is_wide_dual = "frozen_wsi_filename" in df.columns and "ffpe_wsi_filename" in df.columns

    records: List[Dict[str, str]] = []
    seen_slides: set[str] = set()

    if not is_wide_dual:
        if (
            not allow_mismatched_tissue
            and "sample_type_wsi" in df.columns
            and "sample_type_rna" in df.columns
        ):
            df = df[df["sample_type_wsi"].str.strip() == df["sample_type_rna"].str.strip()].copy()

        # Sort deterministically so exact sample-barcode pairs & primary_tumor rows win slide deduplication
        if not df.empty:
            sort_keys: List[Tuple[int, int, str, int]] = []
            for idx_pos, (_, r) in enumerate(df.iterrows()):
                w_sb = str(r.get("wsi_sample_barcode", "")).strip().upper()
                e_sb = str(r.get("rna_sample_barcode", "")).strip().upper()
                exact_rank = 0 if (w_sb and e_sb and w_sb == e_sb) else 1
                t_norm = normalize_tcga_tissue_state(
                    r.get("sample_type_wsi") or r.get("sample_type"),
                    w_sb or e_sb,
                )
                state_rank = _TISSUE_STATE_PRIORITY.get(t_norm, 99)
                w_fn = str(r.get("wsi_filename", r.get("slide_path", ""))).strip()
                s_id = str(r.get("slide_id", "")).strip() or (Path(w_fn).stem if w_fn else "")
                sort_keys.append((exact_rank, state_rank, s_id, idx_pos))
            order = [k[3] for k in sorted(sort_keys)]
            df = df.iloc[order].reset_index(drop=True)

        for _, row in df.iterrows():
            wsi_fn = str(row.get("wsi_filename", row.get("slide_path", ""))).strip()
            rna_fn = str(row.get("rna_filename", row.get("expr_path", ""))).strip()
            wsi_uuid = str(row.get("wsi_uuid", "")).strip()
            rna_uuid = str(row.get("rna_uuid", "")).strip()

            raw_pid = str(row.get("patient_barcode", row.get("patient_id", ""))).strip()
            pid = parse_tcga_patient_id(raw_pid) or parse_tcga_patient_id(wsi_fn) or raw_pid
            if not pid or not wsi_fn:
                continue

            slide_id = str(row.get("slide_id", "")).strip() or Path(wsi_fn).stem
            if slide_id in seen_slides:
                continue

            wsi_resolved = _resolve_gdc_file(wsi_root, wsi_fn, wsi_uuid)
            expr_resolved = _resolve_gdc_file(expr_root, rna_fn, rna_uuid) if rna_fn else None
            if wsi_resolved is None:
                if skip_missing:
                    continue
                raise FileNotFoundError(f"Missing TCGA WSI file '{wsi_fn}' under {wsi_root}")
            if rna_fn and expr_resolved is None:
                if skip_missing:
                    continue
                raise FileNotFoundError(f"Missing TCGA RNA file '{rna_fn}' under {expr_root}")

            sample_m = _TCGA_SAMPLE_RE.search(wsi_fn.upper())
            sample_id = (
                str(row.get("wsi_sample_barcode", "")).strip()
                or str(row.get("rna_sample_barcode", "")).strip()
                or (sample_m.group(1) if sample_m else pid)
            )
            tss = str(row.get("tss_code", "")).strip().upper() or parse_tcga_tss(pid)
            prep = classify_tcga_specimen_prep(wsi_fn)
            t_state = normalize_tcga_tissue_state(
                row.get("sample_type_wsi") or row.get("sample_type"), sample_id
            )
            row_cohort = str(row.get("cohort_id", "")).strip() or cohort_id
            row_tissue = str(row.get("tissue_type", "")).strip() or tissue_type

            records.append(
                {
                    "patient_id": pid,
                    "sample_id": sample_id,
                    "slide_id": slide_id,
                    "slide_path": str(wsi_resolved),
                    "expr_path": str(expr_resolved) if expr_resolved is not None else "",
                    "cohort_id": row_cohort,
                    "tissue_type": row_tissue,
                    "specimen_prep": prep,
                    "tissue_state": t_state,
                    "site_id": tss,
                    "mpp": str(row.get("mpp", "")).strip(),
                    "split": str(row.get("split", "")).strip(),
                }
            )
            seen_slides.add(slide_id)
    else:
        for _, row in df.iterrows():
            raw_pid = str(row.get("patient_barcode", row.get("patient_id", ""))).strip()
            pid = parse_tcga_patient_id(raw_pid) or raw_pid
            rna_fn = str(row.get("rna_filename", "")).strip()
            rna_uuid = str(row.get("rna_uuid", "")).strip()
            expr_resolved = _resolve_gdc_file(expr_root, rna_fn, rna_uuid) if rna_fn else None
            if rna_fn and expr_resolved is None:
                if skip_missing:
                    continue
                raise FileNotFoundError(f"Missing TCGA RNA file '{rna_fn}' under {expr_root}")

            tss = str(row.get("tss_code", "")).strip().upper() or parse_tcga_tss(pid)
            t_state = normalize_tcga_tissue_state(row.get("sample_type"), row.get("rna_sample_barcode"))
            row_cohort = str(row.get("cohort_id", "")).strip() or cohort_id
            row_tissue = str(row.get("tissue_type", "")).strip() or tissue_type

            for prep, fn_col, uuid_col, sb_col in (
                ("frozen", "frozen_wsi_filename", "frozen_wsi_uuid", "frozen_sample_barcode"),
                ("ffpe", "ffpe_wsi_filename", "ffpe_wsi_uuid", "ffpe_sample_barcode"),
            ):
                wsi_fn = str(row.get(fn_col, "")).strip()
                if not wsi_fn:
                    continue
                wsi_uuid = str(row.get(uuid_col, "")).strip()
                wsi_resolved = _resolve_gdc_file(wsi_root, wsi_fn, wsi_uuid)
                if wsi_resolved is None:
                    if skip_missing:
                        continue
                    raise FileNotFoundError(f"Missing TCGA {prep} WSI '{wsi_fn}' under {wsi_root}")

                slide_id = Path(wsi_fn).stem
                if slide_id in seen_slides:
                    continue
                sample_id = str(row.get(sb_col, "")).strip() or f"{pid}-{prep}"
                records.append(
                    {
                        "patient_id": pid,
                        "sample_id": sample_id,
                        "slide_id": slide_id,
                        "slide_path": str(wsi_resolved),
                        "expr_path": str(expr_resolved) if expr_resolved is not None else "",
                        "cohort_id": row_cohort,
                        "tissue_type": row_tissue,
                        "specimen_prep": prep,
                        "tissue_state": t_state,
                        "site_id": tss,
                        "mpp": str(row.get("mpp", "")).strip(),
                        "split": str(row.get("split", "")).strip(),
                    }
                )
                seen_slides.add(slide_id)

    if not records:
        raise ValueError(f"No valid TCGA slide-expression pairs resolved from {map_path}")

    out_df = pd.DataFrame(records)
    if one_state_per_patient and "tissue_state" in out_df.columns:
        keep_indices: List[int] = []
        for _, grp in out_df.groupby("patient_id", sort=False):
            if grp["tissue_state"].nunique() <= 1:
                keep_indices.extend(grp.index.tolist())
            else:
                best_state = min(
                    grp["tissue_state"].tolist(),
                    key=lambda st: (_TISSUE_STATE_PRIORITY.get(str(st).lower(), 99), str(st)),
                )
                keep_indices.extend(grp.index[grp["tissue_state"] == best_state].tolist())
        out_df = out_df.loc[sorted(keep_indices)].reset_index(drop=True)

    out_path = Path(out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False)
    return out_df
