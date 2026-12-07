"""
Tissue-agnostic gene expression ingestion, normalization transforms, biotype filtering,
and strictly train-only top-variance gene selection.
"""

from __future__ import annotations

import gzip
import io
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

VALID_TRANSFORMS = frozenset({"log2_p1", "cpm_log2_p1", "identity"})
STAR_META_PREFIX = "N_"
ANNOTATION_COL_ALIASES = {
    "gene_id": "gene_id",
    "ensembl_id": "gene_id",
    "name": "gene_id",
    "gene": "gene_id",
    "gene_name": "gene_name",
    "gene_symbol": "gene_name",
    "symbol": "gene_name",
    "description": "gene_name",
    "gene_type": "gene_type",
    "biotype": "gene_type",
    "gene_biotype": "gene_type",
}


def strip_ensembl_version(gene_id: str) -> str:
    """Strip Ensembl version suffix (e.g. ``ENSG00000153563.16`` -> ``ENSG00000153563``)."""
    text = str(gene_id).strip()
    if text.upper().startswith("ENSG") and "." in text:
        return text.split(".", 1)[0]
    return text


def apply_expression_transform(expr_df: pd.DataFrame, transform: str = "log2_p1") -> pd.DataFrame:
    """
    Apply explicit normalization transform (``log2_p1``, ``cpm_log2_p1``, or ``identity``).
    """
    tf = str(transform).strip()
    if tf not in VALID_TRANSFORMS:
        raise ValueError(f"Unsupported expression transform '{transform}'; expected {sorted(VALID_TRANSFORMS)}")

    vals = expr_df.to_numpy(dtype=np.float64, copy=True)
    if not np.isfinite(vals).all():
        vals = np.nan_to_num(vals, nan=0.0, posinf=0.0, neginf=0.0)

    if tf == "identity":
        out = vals.astype(np.float32)
    elif tf == "log2_p1":
        if np.any(vals < -1e-6):
            raise ValueError("Cannot apply 'log2_p1' transform to negative expression values.")
        out = np.log2(np.clip(vals, 0.0, None) + 1.0).astype(np.float32)
    else:  # cpm_log2_p1
        if np.any(vals < -1e-6):
            raise ValueError("Cannot apply 'cpm_log2_p1' transform to negative expression values.")
        clipped = np.clip(vals, 0.0, None)
        lib_sizes = np.sum(clipped, axis=0, keepdims=True)
        safe_lib = np.where(lib_sizes > 1e-12, lib_sizes, 1.0)
        cpm = (clipped / safe_lib) * 1_000_000.0
        out = np.log2(cpm + 1.0).astype(np.float32)

    return pd.DataFrame(out, index=expr_df.index, columns=expr_df.columns)


def _read_gct_matrix(gct_path: Path) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Read GTEx ``.gct`` or ``.gct.gz`` (v1.2 or v1.3) into ``(expr_df, gene_meta_df)``."""
    opener = gzip.open if gct_path.suffix.lower() == ".gz" or str(gct_path).lower().endswith(".gct.gz") else open
    with opener(gct_path, "rt", encoding="utf-8") as fh:
        version_line = fh.readline().strip()
        if not version_line.startswith("#1."):
            raise ValueError(f"Invalid GCT header '{version_line}' in {gct_path}")
        dims_line = fh.readline().strip().split("\t")
        if len(dims_line) < 2:
            raise ValueError(f"Malformed GCT dimension line '{dims_line}' in {gct_path}")
        n_row_meta = int(dims_line[2]) if len(dims_line) >= 4 else 1
        n_col_meta = int(dims_line[3]) if len(dims_line) >= 4 else 0

        header_line = fh.readline().rstrip("\r\n")
        columns = header_line.split("\t")
        for _ in range(n_col_meta):
            fh.readline()
        remaining = fh.read()

    df = pd.read_csv(io.StringIO(remaining), sep="\t", names=columns, dtype={columns[0]: str})
    id_col = columns[0]
    df[id_col] = df[id_col].astype(str).str.strip()
    df = df[~df[id_col].str.startswith(STAR_META_PREFIX)].copy()

    # In v1.2 columns[1] is Description; in v1.3 columns[1:1+n_row_meta] are row metadata
    meta_cols = columns[1 : 1 + max(1, n_row_meta)]
    desc_col = "Description" if "Description" in meta_cols else (meta_cols[0] if meta_cols else None)

    gene_ids = df[id_col].astype(str).tolist()
    gene_names = (
        df[desc_col].fillna("").astype(str).str.strip().tolist()
        if desc_col is not None and desc_col in df.columns
        else [""] * len(gene_ids)
    )
    gene_meta = pd.DataFrame(
        {
            "gene_id": gene_ids,
            "gene_name": [gn if gn else gid for gid, gn in zip(gene_ids, gene_names)],
            "gene_type": [""] * len(gene_ids),
        },
        index=gene_ids,
    )

    sample_cols = [c for c in columns if c not in {id_col, *meta_cols}]
    expr_mat = df[sample_cols].apply(pd.to_numeric, errors="coerce").astype(np.float32)
    expr_mat.index = gene_ids
    return expr_mat, gene_meta


def _read_single_sample_tsv(
    tsv_path: Path,
    count_col: str = "tpm_unstranded",
) -> Tuple[pd.Series, pd.DataFrame]:
    """Load one per-sample expression TSV (including GENCODE STAR counts), stripping ``N_*``."""
    if not tsv_path.is_file():
        raise FileNotFoundError(f"Expression file not found: {tsv_path}")

    sep = "," if tsv_path.name.lower().endswith((".csv", ".csv.gz")) else "\t"
    df = pd.read_csv(tsv_path, sep=sep, comment="#")
    if df.empty:
        raise ValueError(f"Expression file is empty: {tsv_path}")

    id_col = "gene_id" if "gene_id" in df.columns else df.columns[0]
    df[id_col] = df[id_col].fillna("").astype(str).str.strip()
    df = df[(df[id_col] != "") & (~df[id_col].str.startswith(STAR_META_PREFIX))].copy()

    val_col: Optional[str] = None
    for cand in (count_col, "tpm_unstranded", "tpm", "fpkm_uq_unstranded", "unstranded", "expression", "value"):
        if cand in df.columns and cand != id_col:
            val_col = cand
            break
    if val_col is None:
        numeric_cols = [
            c for c in df.columns
            if c != id_col and pd.api.types.is_numeric_dtype(df[c])
        ]
        if not numeric_cols:
            # Try coercing non-metadata columns
            for c in df.columns:
                if c in {id_col, "gene_name", "gene_symbol", "gene_type", "biotype"}:
                    continue
                coerced = pd.to_numeric(df[c], errors="coerce")
                if coerced.notna().sum() > 0:
                    df[c] = coerced
                    numeric_cols.append(c)
                    break
        if not numeric_cols:
            raise ValueError(f"No numeric expression column found in {tsv_path}")
        val_col = numeric_cols[0]

    vals = pd.to_numeric(df[val_col], errors="coerce").to_numpy(dtype=np.float32)
    gene_ids = df[id_col].tolist()
    gene_names = (
        df["gene_name"].fillna("").astype(str).str.strip().tolist()
        if "gene_name" in df.columns
        else (
            df["gene_symbol"].fillna("").astype(str).str.strip().tolist()
            if "gene_symbol" in df.columns
            else gene_ids
        )
    )
    gene_types = (
        df["gene_type"].fillna("").astype(str).str.strip().tolist()
        if "gene_type" in df.columns
        else [""] * len(gene_ids)
    )

    series = pd.Series(vals, index=gene_ids, dtype=np.float32)
    meta = pd.DataFrame(
        {"gene_id": gene_ids, "gene_name": gene_names, "gene_type": gene_types},
        index=gene_ids,
    )
    # Deduplicate if duplicate gene_id rows exist
    if series.index.duplicated().any():
        keep_mask = ~series.index.duplicated(keep="first")
        series = series[keep_mask]
        meta = meta[keep_mask]
    return series, meta


def load_combined_expression_matrix(
    matrix_path: Union[str, Path],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load a combined cohort expression matrix (``.csv``, ``.tsv``, ``.parquet``,
    ``.gct``/``.gct.gz``, or optional ``.h5ad``) into ``(expr_df[genes x samples], gene_meta_df)``.
    """
    path = Path(matrix_path)
    if not path.is_file():
        raise FileNotFoundError(f"Expression matrix not found: {path}")

    lower = path.name.lower()
    if lower.endswith((".gct", ".gct.gz")):
        return _read_gct_matrix(path)

    if lower.endswith(".h5ad"):
        try:
            import anndata  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "Reading .h5ad expression matrices requires optional package 'anndata'."
            ) from exc
        adata = anndata.read_h5ad(path)
        X = adata.X.toarray() if hasattr(adata.X, "toarray") else np.asarray(adata.X)
        # Standard AnnData is obs (samples) x var (genes) -> transpose to genes x samples
        gene_ids = [str(g) for g in adata.var_names]
        sample_ids = [str(s) for s in adata.obs_names]
        expr_df = pd.DataFrame(X.T.astype(np.float32), index=gene_ids, columns=sample_ids)
        gene_names = (
            adata.var["gene_name"].astype(str).tolist()
            if "gene_name" in adata.var.columns
            else gene_ids
        )
        gene_types = (
            adata.var["gene_type"].astype(str).tolist()
            if "gene_type" in adata.var.columns
            else [""] * len(gene_ids)
        )
        gene_meta = pd.DataFrame(
            {"gene_id": gene_ids, "gene_name": gene_names, "gene_type": gene_types},
            index=gene_ids,
        )
        return expr_df, gene_meta

    if lower.endswith(".parquet"):
        raw_df = pd.read_parquet(path)
    elif lower.endswith((".csv", ".csv.gz")):
        raw_df = pd.read_csv(path, comment="#")
    else:
        raw_df = pd.read_csv(path, sep="\t", comment="#")

    if raw_df.empty:
        raise ValueError(f"Combined expression matrix is empty: {path}")

    # Identify gene_id and metadata columns
    col_roles: Dict[str, str] = {}
    for col in raw_df.columns:
        role = ANNOTATION_COL_ALIASES.get(str(col).strip().lower())
        if role is not None:
            col_roles[col] = role

    id_col: Optional[str] = next((c for c, r in col_roles.items() if r == "gene_id"), None)
    if id_col is None:
        id_col = str(raw_df.columns[0])
        col_roles[id_col] = "gene_id"

    raw_df = raw_df.copy()
    raw_df[id_col] = raw_df[id_col].fillna("").astype(str).str.strip()
    raw_df = raw_df[(raw_df[id_col] != "") & (~raw_df[id_col].str.startswith(STAR_META_PREFIX))].copy()

    name_col = next((c for c, r in col_roles.items() if r == "gene_name" and c != id_col), None)
    type_col = next((c for c, r in col_roles.items() if r == "gene_type" and c != id_col), None)

    gene_ids = raw_df[id_col].tolist()
    gene_names = (
        raw_df[name_col].fillna("").astype(str).str.strip().tolist()
        if name_col is not None
        else gene_ids
    )
    gene_types = (
        raw_df[type_col].fillna("").astype(str).str.strip().tolist()
        if type_col is not None
        else [""] * len(gene_ids)
    )

    meta_cols = set(col_roles.keys())
    sample_cols = [c for c in raw_df.columns if c not in meta_cols]
    if not sample_cols:
        raise ValueError(f"Combined expression matrix has no sample columns: {path}")

    expr_df = raw_df[sample_cols].apply(pd.to_numeric, errors="coerce").astype(np.float32)
    expr_df.index = gene_ids
    gene_meta = pd.DataFrame(
        {"gene_id": gene_ids, "gene_name": gene_names, "gene_type": gene_types},
        index=gene_ids,
    )
    if expr_df.index.duplicated().any():
        keep_mask = ~expr_df.index.duplicated(keep="first")
        expr_df = expr_df[keep_mask]
        gene_meta = gene_meta[keep_mask]
    return expr_df, gene_meta


def load_expression_for_samplesheet(
    samplesheet_df: pd.DataFrame,
    expr_matrix_path: Optional[Union[str, Path]] = None,
    count_col: str = "tpm_unstranded",
    transform: str = "log2_p1",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load cohort expression aligned to ``patient_id`` columns from either per-sample
    ``expr_path`` files or a combined cohort expression matrix.
    """
    df = samplesheet_df.copy()
    has_per_sample = "expr_path" in df.columns and bool((df["expr_path"].astype(str).str.strip() != "").all())

    if has_per_sample:
        # Select deterministic primary RNA entry per patient (prefer primary_tumor if present)
        df["_state_prio"] = np.where(
            df["tissue_state"].astype(str).str.lower().str.contains("primary"), 0, 1
        )
        ordered = df.sort_values(by=["patient_id", "_state_prio", "sample_id", "slide_id"])
        patient_rows = ordered.drop_duplicates(subset=["patient_id"], keep="first")

        series_map: Dict[str, np.ndarray] = {}
        ref_genes: Optional[List[str]] = None
        ref_meta: Optional[pd.DataFrame] = None
        gid_to_pos: Dict[str, int] = {}

        for _, row in patient_rows.iterrows():
            pid = str(row["patient_id"])
            ep = Path(str(row["expr_path"]))
            s, meta = _read_single_sample_tsv(ep, count_col=count_col)
            if ref_genes is None:
                ref_genes = list(s.index)
                ref_meta = meta
                gid_to_pos = {g: i for i, g in enumerate(ref_genes)}
                series_map[pid] = s.to_numpy(dtype=np.float32)
            elif list(s.index) == ref_genes:
                series_map[pid] = s.to_numpy(dtype=np.float32)
            else:
                arr = np.zeros(len(ref_genes), dtype=np.float32)
                for g, v in zip(s.index, s.to_numpy(dtype=np.float32)):
                    pos = gid_to_pos.get(g)
                    if pos is not None:
                        arr[pos] = v
                series_map[pid] = arr

        if ref_genes is None or ref_meta is None:
            raise ValueError("No per-sample expression rows loaded from samplesheet.")
        expr_df = pd.DataFrame(series_map, index=ref_genes)
        gene_meta = ref_meta
    elif expr_matrix_path is not None:
        raw_mat, gene_meta = load_combined_expression_matrix(expr_matrix_path)
        col_set = set(str(c) for c in raw_mat.columns)
        raw_mat.columns = [str(c) for c in raw_mat.columns]

        df["_state_prio"] = np.where(
            df["tissue_state"].astype(str).str.lower().str.contains("primary"), 0, 1
        )
        ordered = df.sort_values(by=["patient_id", "_state_prio", "sample_id", "slide_id"])
        patient_cols: Dict[str, np.ndarray] = {}
        missing_patients: List[str] = []

        for pid, grp in ordered.groupby("patient_id", sort=True):
            pid_str = str(pid)
            if pid_str in col_set:
                patient_cols[pid_str] = raw_mat[pid_str].to_numpy(dtype=np.float32)
                continue
            matched_samples = [str(s) for s in grp["sample_id"].tolist() if str(s) in col_set]
            if matched_samples:
                # Average duplicate technical aliquots or take first primary matched sample
                patient_cols[pid_str] = raw_mat[matched_samples[0]].to_numpy(dtype=np.float32)
            else:
                missing_patients.append(pid_str)

        if missing_patients:
            raise KeyError(
                f"Patients in samplesheet missing from expression matrix {expr_matrix_path}: "
                f"{missing_patients[:5]} (total missing={len(missing_patients)})"
            )
        expr_df = pd.DataFrame(patient_cols, index=raw_mat.index)
    else:
        raise ValueError("Must supply either 'expr_path' in samplesheet or 'expr_matrix_path'.")

    expr_df = apply_expression_transform(expr_df, transform=transform)
    return expr_df, gene_meta


def filter_by_biotype(
    expr_df: pd.DataFrame,
    gene_meta: pd.DataFrame,
    allowed_biotypes: Optional[Sequence[str]] = None,
    force_include_genes: Optional[Sequence[str]] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Filter expression rows by GENCODE biotype (when biotype metadata is populated),
    always preserving explicitly requested ``force_include_genes`` (e.g. ``IGKC`` or panel symbols).
    """
    if not allowed_biotypes:
        return expr_df, gene_meta

    types_series = gene_meta.reindex(expr_df.index)["gene_type"].fillna("").astype(str).str.strip()
    if (types_series == "").all():
        # Matrix lacks biotype annotations (e.g. GTEx .gct or minimal TSV); retain all rows
        return expr_df, gene_meta

    allowed_set = {str(b).strip() for b in allowed_biotypes if str(b).strip()}
    force_upper = {str(g).strip().upper() for g in (force_include_genes or []) if str(g).strip()}

    names_series = gene_meta.reindex(expr_df.index)["gene_name"].fillna("").astype(str).str.strip().str.upper()
    ids_upper = pd.Series([strip_ensembl_version(g).upper() for g in expr_df.index], index=expr_df.index)
    raw_ids_upper = pd.Series([str(g).strip().upper() for g in expr_df.index], index=expr_df.index)

    keep_mask = (
        types_series.isin(allowed_set)
        | names_series.isin(force_upper)
        | ids_upper.isin(force_upper)
        | raw_ids_upper.isin(force_upper)
    )
    if not keep_mask.any():
        raise ValueError(f"Biotype filter {sorted(allowed_set)} eliminated all genes.")

    kept_idx = expr_df.index[keep_mask]
    return expr_df.loc[kept_idx].copy(), gene_meta.loc[kept_idx].copy()


def select_top_variable_genes(
    expr_df: pd.DataFrame,
    train_patient_ids: Iterable[str],
    n_genes: int = 1000,
    gene_meta: Optional[pd.DataFrame] = None,
    force_include_genes: Optional[Sequence[str]] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """
    Select top-N most variable genes STRICTLY using training-split patients.

    Never reads validation or test columns when ranking genes. Force-includes present
    ``force_include_genes`` (breaking multi-transcript ties by highest train variance),
    then fills remaining slots up to ``n_genes`` by descending train variance.
    """
    train_set = {str(p) for p in train_patient_ids}
    train_cols = [c for c in expr_df.columns if str(c) in train_set]
    if not train_cols:
        raise ValueError("Zero training patients found in expression matrix for gene variance selection.")

    ddof = 1 if len(train_cols) > 1 else 0
    train_var = expr_df[train_cols].var(axis=1, ddof=ddof).fillna(0.0)

    if gene_meta is None:
        meta_df = pd.DataFrame(
            {"gene_id": expr_df.index.astype(str), "gene_name": expr_df.index.astype(str), "gene_type": ""},
            index=expr_df.index,
        )
    else:
        meta_df = gene_meta.reindex(expr_df.index).copy()

    # Build lookup from HGNC symbol / Ensembl ID -> candidate gene_ids
    sym_to_gids: Dict[str, List[str]] = {}
    for gid in expr_df.index:
        gid_s = str(gid)
        gname = str(meta_df.loc[gid, "gene_name"]).strip().upper()
        if gname:
            sym_to_gids.setdefault(gname, []).append(gid_s)
        sym_to_gids.setdefault(strip_ensembl_version(gid_s).upper(), []).append(gid_s)
        sym_to_gids.setdefault(gid_s.upper(), []).append(gid_s)

    selected: List[str] = []
    seen: set[str] = set()
    for query in (force_include_genes or []):
        key = strip_ensembl_version(str(query).strip()).upper()
        cands = sym_to_gids.get(key) or sym_to_gids.get(str(query).strip().upper()) or []
        if not cands:
            continue
        best_gid = max(cands, key=lambda g: float(train_var.loc[g]))
        if best_gid not in seen:
            selected.append(best_gid)
            seen.add(best_gid)

    target_k = min(int(n_genes), len(expr_df))
    if len(selected) >= target_k:
        selected = selected[:target_k]
    else:
        ranked = train_var.sort_values(ascending=False, kind="mergesort").index.tolist()
        for gid in ranked:
            if gid not in seen:
                selected.append(gid)
                seen.add(gid)
                if len(selected) >= target_k:
                    break

    sel_expr = expr_df.loc[selected].copy()
    sel_meta = meta_df.loc[selected].copy()
    sel_meta["train_variance"] = train_var.loc[selected].to_numpy(dtype=np.float64)
    return sel_expr, sel_meta, train_var.loc[selected]
