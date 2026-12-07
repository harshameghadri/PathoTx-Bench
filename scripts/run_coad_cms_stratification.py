#!/usr/bin/env python3
"""
Exact Consensus Molecular Subtype (CMS1-CMS4) stratification and PanCanAtlas
molecular audit for the TCGA-COAD Cohort v3 benchmark (PathoTx-Bench).

Implements Nearest Template Prediction (NTP; Hoshida 2010 / CMScaller Eide et al. 2017)
against the official CMScaller templates (templates.CMS, n=529 genes), cross-references
cBioPortal PanCanAtlas 2018 COADREAD subtypes & MSI scores, and evaluates Cohort v3
held-out test predictions across CMS1-CMS4 groups.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from scripts.run_full_cohort_training import (  # noqa: E402
    build_patient_records,
    compute_bh_q_values,
    compute_fast_median_pearson,
    load_candidate_expression_matrix,
)
from src.hypothesis_test import _strip_ensembl_version as strip_ensembl_version  # noqa: E402

CMS_CLASSES = ("CMS1", "CMS2", "CMS3", "CMS4")
PANCAN_STUDY_URL = (
    "https://www.cbioportal.org/api/studies/"
    "coadread_tcga_pan_can_atlas_2018/clinical-data"
)
IMMUNE_COMPOSITE_GENES = ("CD8A", "CD3D", "CD3E", "CD274", "IFNG")
STROMA_COMPOSITE_GENES = ("COL1A1", "ACTA2", "FAP", "VIM")


def setup_logging() -> logging.Logger:
    """Configure logger for TCGA-COAD CMS stratification."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - [%(levelname)s] - %(message)s",
    )
    return logging.getLogger("PathoTx-CMS")


def load_cms_templates(template_tsv: Path) -> pd.DataFrame:
    """Load and validate exported CMScaller templates.CMS TSV."""
    path = Path(template_tsv)
    if not path.is_file():
        raise FileNotFoundError(f"CMS template TSV not found: {path}")

    df = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    required_cols = {"entrez_id", "gene_symbol", "ensembl_id", "cms_class"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"CMS template TSV missing required columns: {sorted(missing)}")

    df = df.copy()
    for col in required_cols:
        df[col] = df[col].astype(str).str.strip()

    present_classes = set(df["cms_class"])
    if present_classes != set(CMS_CLASSES):
        raise ValueError(
            f"CMS template classes must match {CMS_CLASSES}, got {sorted(present_classes)}"
        )
    return df


def _match_templates_to_expression(
    expr_df: pd.DataFrame,
    templates_df: pd.DataFrame,
    gene_symbols: Optional[Dict[str, str]] = None,
) -> List[Tuple[int, str]]:
    """
    Map template (gene, cms_class) rows to row indices in expr_df (preferring
    Ensembl ID, falling back to HGNC symbol), allowing multi-class template genes
    (e.g. CMS2 & CMS4) while deduplicating identical (row_idx, cms_class) pairs.
    """
    raw_vars = expr_df.var(axis=1, ddof=0).to_numpy(dtype=np.float64)
    row_vars = np.where(np.isfinite(raw_vars), raw_vars, -1.0)
    ensembl_to_idx: Dict[str, int] = {}
    symbol_to_idx: Dict[str, int] = {}

    for pos, raw_id in enumerate(expr_df.index):
        raw_str = str(raw_id).strip()
        stripped = strip_ensembl_version(raw_str)
        if stripped not in ensembl_to_idx or row_vars[pos] > row_vars[ensembl_to_idx[stripped]]:
            ensembl_to_idx[stripped] = pos

        sym = (gene_symbols.get(raw_str, "") if gene_symbols else "").strip().upper()
        if not sym and not raw_str.upper().startswith("ENSG"):
            sym = raw_str.upper()
        if sym and (sym not in symbol_to_idx or row_vars[pos] > row_vars[symbol_to_idx[sym]]):
            symbol_to_idx[sym] = pos

    ordered_tpl = templates_df.sort_values(by=["cms_class", "gene_symbol", "entrez_id"])
    matched: List[Tuple[int, str]] = []
    seen_pairs: set[Tuple[int, str]] = set()

    for _, row in ordered_tpl.iterrows():
        ensg = strip_ensembl_version(str(row["ensembl_id"]).strip())
        sym = str(row["gene_symbol"]).strip().upper()
        cms_cls = str(row["cms_class"])
        idx: Optional[int] = ensembl_to_idx.get(ensg)
        if idx is None and sym:
            idx = symbol_to_idx.get(sym)
        if idx is None or not np.isfinite(row_vars[idx]) or row_vars[idx] <= 1e-12:
            continue
        pair = (idx, cms_cls)
        if pair in seen_pairs:
            continue
        seen_pairs.add(pair)
        matched.append(pair)

    return matched


def run_nearest_template_prediction(
    expr_df: pd.DataFrame,
    templates_df: pd.DataFrame,
    n_perm: int = 1000,
    fdr_threshold: float = 0.05,
    seed: int = 42,
    gene_symbols: Optional[Dict[str, str]] = None,
) -> pd.DataFrame:
    """
    Classify samples into CMS1-CMS4 via Nearest Template Prediction (cos distance)
    with row-permutation empirical p-values and Benjamini-Hochberg FDR correction.
    """
    if expr_df.shape[1] < 2:
        raise ValueError(f"NTP requires at least 2 samples for gene-wise z-scoring, got {expr_df.shape[1]}.")
    if n_perm < 1:
        raise ValueError(f"n_perm must be >= 1, got {n_perm}")

    matched = _match_templates_to_expression(expr_df, templates_df, gene_symbols=gene_symbols)
    if len(matched) < len(CMS_CLASSES):
        raise ValueError(f"Too few matched template genes for NTP: {len(matched)}")

    # Unique matched gene rows preserve multi-class marker membership (e.g., 482 unique genes / 529 edges)
    unique_rows: List[int] = sorted({idx for idx, _ in matched})
    row_pos_map = {orig_idx: new_pos for new_pos, orig_idx in enumerate(unique_rows)}

    X = expr_df.iloc[unique_rows].to_numpy(dtype=np.float64)
    mean = X.mean(axis=1, keepdims=True)
    std = np.clip(X.std(axis=1, ddof=1, keepdims=True), 1e-8, None)
    Z = (X - mean) / std
    z_norms = np.clip(np.linalg.norm(Z, axis=0, keepdims=True), 1e-12, None)
    Z_norm = Z / z_norms  # (G_unique, N)

    class_to_col = {c: i for i, c in enumerate(CMS_CLASSES)}
    T = np.zeros((len(unique_rows), len(CMS_CLASSES)), dtype=np.float64)
    for orig_idx, cls_name in matched:
        T[row_pos_map[orig_idx], class_to_col[cls_name]] = 1.0
    t_norms = np.linalg.norm(T, axis=0, keepdims=True)
    if np.any(t_norms <= 0):
        missing_cls = [c for c, i in class_to_col.items() if t_norms[0, i] <= 0]
        raise ValueError(f"CMS classes with zero matched markers: {missing_cls}")
    T_norm = T / t_norms  # (G_unique, 4)

    sim_obs = Z_norm.T @ T_norm  # (N, 4)
    dist_obs = 1.0 - sim_obs
    best_idx = np.argmin(dist_obs, axis=1)
    min_dist_obs = dist_obs[np.arange(len(best_idx)), best_idx]
    nearest_cms = np.array([CMS_CLASSES[i] for i in best_idx], dtype=object)

    rng = np.random.default_rng(seed)
    n_genes_matched = len(unique_rows)
    exceed_counts = np.zeros(expr_df.shape[1], dtype=np.int64)
    for _ in range(n_perm):
        perm = rng.permutation(n_genes_matched)
        max_sim_perm = np.max(Z_norm.T @ T_norm[perm], axis=1)
        d_min_perm = 1.0 - max_sim_perm
        exceed_counts += d_min_perm <= (min_dist_obs + 1e-12)

    p_values = (exceed_counts.astype(np.float64) + 1.0) / float(n_perm + 1)
    fdr_values = compute_bh_q_values(p_values)
    predicted_cms = np.where(fdr_values < fdr_threshold, nearest_cms, "Unclassified")

    out = pd.DataFrame(
        {
            "patient_barcode": [str(c) for c in expr_df.columns],
            "predicted_cms": predicted_cms.astype(str),
            "nearest_cms": nearest_cms.astype(str),
            "d_CMS1": dist_obs[:, 0],
            "d_CMS2": dist_obs[:, 1],
            "d_CMS3": dist_obs[:, 2],
            "d_CMS4": dist_obs[:, 3],
            "min_distance": min_dist_obs,
            "p_value": p_values,
            "fdr": fdr_values,
            "n_matched_genes": int(n_genes_matched),
        }
    ).set_index("patient_barcode")
    return out


def fetch_pancanatlas_coad_clinical(
    patient_barcodes: Sequence[str],
    cache_json: Optional[Path] = None,
    timeout: int = 20,
) -> pd.DataFrame:
    """
    Fetch PanCanAtlas 2018 clinical & molecular subtype metadata for TCGA-COADREAD
    patients via cBioPortal REST API, with optional local JSON caching and safe offline fallback.
    """
    target_patients = sorted({str(p) for p in patient_barcodes})
    empty_df = pd.DataFrame(
        {
            "patient_barcode": target_patients,
            "pancan_subtype": "NA",
            "msi_sensor_score": np.nan,
            "msi_score_mantis": np.nan,
            "msi_status": "NA",
            "ajcc_stage": "NA",
            "icd_o_3_histology": "NA",
            "tumor_type": "NA",
        }
    ).set_index("patient_barcode")

    raw_payload: Optional[Dict[str, List[Dict[str, Any]]]] = None
    if cache_json is not None and Path(cache_json).is_file():
        raw_payload = json.loads(Path(cache_json).read_text(encoding="utf-8"))
    else:
        try:
            fetched: Dict[str, List[Dict[str, Any]]] = {}
            for dt in ("PATIENT", "SAMPLE"):
                url = f"{PANCAN_STUDY_URL}?clinicalDataType={dt}&projection=SUMMARY&pageSize=100000"
                req = urllib.request.Request(url, headers={"User-Agent": "PathoTx-Bench"})
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    fetched[dt] = json.loads(resp.read().decode("utf-8"))
            raw_payload = fetched
            if cache_json is not None:
                Path(cache_json).parent.mkdir(parents=True, exist_ok=True)
                Path(cache_json).write_text(json.dumps(fetched), encoding="utf-8")
        except Exception as exc:
            logging.getLogger("PathoTx-CMS").warning(
                "Could not fetch PanCanAtlas clinical data (%s); returning NA fallback.", exc
            )
            return empty_df

    wanted_patient_attrs = {
        "SUBTYPE": "pancan_subtype",
        "AJCC_PATHOLOGIC_TUMOR_STAGE": "ajcc_stage",
        "ICD_O_3_HISTOLOGY": "icd_o_3_histology",
    }
    wanted_sample_attrs = {
        "MSI_SENSOR_SCORE": "msi_sensor_score",
        "MSI_SCORE_MANTIS": "msi_score_mantis",
        "TUMOR_TYPE": "tumor_type",
    }
    target_set = set(target_patients)

    result = empty_df.copy()
    for item in raw_payload.get("PATIENT", []):
        pid = str(item.get("patientId", ""))
        attr = str(item.get("clinicalAttributeId", ""))
        if pid in target_set and attr in wanted_patient_attrs:
            raw_val = item.get("value")
            result.loc[pid, wanted_patient_attrs[attr]] = "NA" if raw_val is None else str(raw_val)

    # Prefer Primary Tumor '-01' samples when multiple samples exist for one patient
    sample_records: Dict[str, List[Dict[str, Any]]] = {}
    for item in raw_payload.get("SAMPLE", []):
        pid = str(item.get("patientId", ""))
        attr = str(item.get("clinicalAttributeId", ""))
        if pid in target_set and attr in wanted_sample_attrs:
            sample_records.setdefault(pid, []).append(item)

    for pid, items in sample_records.items():
        items_sorted = sorted(
            items,
            key=lambda x: (0 if str(x.get("sampleId", "")).endswith("-01") else 1, str(x.get("sampleId", ""))),
        )
        seen_cols: set[str] = set()
        for item in items_sorted:
            col = wanted_sample_attrs[str(item.get("clinicalAttributeId", ""))]
            if col in seen_cols:
                continue
            seen_cols.add(col)
            val = item.get("value")
            if col in {"msi_sensor_score", "msi_score_mantis"}:
                try:
                    result.loc[pid, col] = float(val)
                except (TypeError, ValueError):
                    pass
            else:
                result.loc[pid, col] = "NA" if val is None else str(val)

    scores = pd.to_numeric(result["msi_sensor_score"], errors="coerce")
    result["msi_status"] = np.where(
        scores.isna(),
        "NA",
        np.where(scores >= 3.5, "MSI-H", "MSS/MSI-L"),
    )
    return result


def _composite_signature_zscore(
    matrix: np.ndarray,
    gene_names: Sequence[str],
    panel: Sequence[str],
) -> Optional[np.ndarray]:
    """Compute per-sample mean z-score across genes present in panel."""
    name_to_idx: Dict[str, int] = {}
    for idx, gname in enumerate(gene_names):
        name_to_idx.setdefault(str(gname).upper(), idx)
    idxs = [name_to_idx[g.upper()] for g in panel if g.upper() in name_to_idx]
    if not idxs:
        return None
    sub = matrix[:, idxs].astype(np.float64)
    mean = sub.mean(axis=0, keepdims=True)
    std = np.clip(sub.std(axis=0, ddof=1, keepdims=True) if sub.shape[0] > 1 else np.ones((1, len(idxs))), 1e-8, None)
    z = (sub - mean) / std
    return z.mean(axis=1)


def _safe_mannwhitney_greater(a: np.ndarray, b: np.ndarray) -> Dict[str, Any]:
    """Run one-sided Mann-Whitney U test (a > b) safely on small or empty arrays."""
    if len(a) < 2 or len(b) < 2:
        return {
            "n_a": int(len(a)),
            "n_b": int(len(b)),
            "median_a": float(np.median(a)) if len(a) else None,
            "median_b": float(np.median(b)) if len(b) else None,
            "u_stat": None,
            "p_value_greater": None,
        }
    u_stat, p_val = stats.mannwhitneyu(a, b, alternative="greater")
    return {
        "n_a": int(len(a)),
        "n_b": int(len(b)),
        "median_a": float(np.median(a)),
        "median_b": float(np.median(b)),
        "u_stat": float(u_stat),
        "p_value_greater": float(p_val),
    }


def evaluate_test_predictions_by_cms(
    npz_path: Path,
    patient_calls_df: pd.DataFrame,
    model_names: Sequence[str] = ("edge_aware_transformer", "ridge_cv_tuned"),
) -> Dict[str, Any]:
    """
    Evaluate held-out Cohort v3 test predictions stratified by CMS1-CMS4 classes
    and verify biological concordance of CMS1 (immune) vs CMS4 (stromal) composites.
    """
    with np.load(Path(npz_path), allow_pickle=False) as data:
        test_patients = [str(p) for p in data["patients"].tolist()]
        gene_names = [str(g) for g in data["gene_names"].tolist()]
        targets = np.asarray(data["targets"], dtype=np.float64)
        preds_map: Dict[str, np.ndarray] = {}
        for m in model_names:
            key = f"{m}_preds"
            if key in data.files:
                preds_map[m] = np.asarray(data[key], dtype=np.float64)

    calls = patient_calls_df.copy()
    if "patient_barcode" in calls.columns:
        calls = calls.set_index("patient_barcode")

    test_cms = [
        str(calls.loc[p, "predicted_cms"]) if p in calls.index else "Unclassified"
        for p in test_patients
    ]
    test_cms_arr = np.array(test_cms, dtype=object)

    all_cms_counts = calls["predicted_cms"].value_counts().to_dict() if not calls.empty else {}
    split_cms_counts: Dict[str, Dict[str, int]] = {}
    if "split" in calls.columns:
        for split_name, grp in calls.groupby("split"):
            split_cms_counts[str(split_name)] = {
                str(k): int(v) for k, v in grp["predicted_cms"].value_counts().to_dict().items()
            }

    cms_vs_pancan: Dict[str, Dict[str, int]] = {}
    if "pancan_subtype" in calls.columns:
        ct = pd.crosstab(calls["predicted_cms"], calls["pancan_subtype"])
        cms_vs_pancan = {
            str(idx): {str(col): int(ct.loc[idx, col]) for col in ct.columns}
            for idx in ct.index
        }

    cms_vs_msi: Dict[str, Dict[str, int]] = {}
    if "msi_status" in calls.columns:
        ct_msi = pd.crosstab(calls["predicted_cms"], calls["msi_status"])
        cms_vs_msi = {
            str(idx): {str(col): int(ct_msi.loc[idx, col]) for col in ct_msi.columns}
            for idx in ct_msi.index
        }

    per_model_cms_metrics: Dict[str, Dict[str, Any]] = {}
    cms1_vs_cms4_signatures: Dict[str, Any] = {}

    obs_immune = _composite_signature_zscore(targets, gene_names, IMMUNE_COMPOSITE_GENES)
    obs_stroma = _composite_signature_zscore(targets, gene_names, STROMA_COMPOSITE_GENES)
    cms1_mask = test_cms_arr == "CMS1"
    cms4_mask = test_cms_arr == "CMS4"

    if obs_immune is not None and obs_stroma is not None:
        cms1_vs_cms4_signatures["observed_targets"] = {
            "immune_cms1_gt_cms4": _safe_mannwhitney_greater(obs_immune[cms1_mask], obs_immune[cms4_mask]),
            "stroma_cms4_gt_cms1": _safe_mannwhitney_greater(obs_stroma[cms4_mask], obs_stroma[cms1_mask]),
        }

    for model_name, preds in preds_map.items():
        group_stats: Dict[str, Dict[str, Any]] = {}
        for grp_name in [*CMS_CLASSES, "Unclassified"]:
            mask = test_cms_arr == grp_name
            n_grp = int(mask.sum())
            if n_grp == 0:
                continue
            mse_grp = float(np.mean((preds[mask] - targets[mask]) ** 2))
            mae_grp = float(np.mean(np.abs(preds[mask] - targets[mask])))
            med_r = compute_fast_median_pearson(preds[mask], targets[mask]) if n_grp >= 5 else None
            group_stats[grp_name] = {
                "n_test_patients": n_grp,
                "rmse": float(np.sqrt(mse_grp)),
                "mae": mae_grp,
                "median_gene_pearson_r": med_r,
            }
        per_model_cms_metrics[model_name] = group_stats

        pred_immune = _composite_signature_zscore(preds, gene_names, IMMUNE_COMPOSITE_GENES)
        pred_stroma = _composite_signature_zscore(preds, gene_names, STROMA_COMPOSITE_GENES)
        if pred_immune is not None and pred_stroma is not None:
            cms1_vs_cms4_signatures[model_name] = {
                "immune_cms1_gt_cms4": _safe_mannwhitney_greater(pred_immune[cms1_mask], pred_immune[cms4_mask]),
                "stroma_cms4_gt_cms1": _safe_mannwhitney_greater(pred_stroma[cms4_mask], pred_stroma[cms1_mask]),
            }

    return {
        "n_cohort_patients": int(len(calls)),
        "n_test_patients": int(len(test_patients)),
        "cohort_cms_counts": {str(k): int(v) for k, v in all_cms_counts.items()},
        "split_cms_counts": split_cms_counts,
        "cms_vs_pancan_subtype": cms_vs_pancan,
        "cms_vs_msi_status": cms_vs_msi,
        "per_model_test_metrics_by_cms": per_model_cms_metrics,
        "cms1_vs_cms4_signatures_test": cms1_vs_cms4_signatures,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run TCGA-COAD CMS1-CMS4 stratification & PanCanAtlas audit.")
    parser.add_argument("--mappings-dir", type=Path, default=PROJECT_ROOT / "data/mappings")
    parser.add_argument("--features-dir", type=Path, default=PROJECT_ROOT / "data/features")
    parser.add_argument("--expression-dir", type=Path, default=PROJECT_ROOT / "data/expression")
    parser.add_argument("--splits-dir", type=Path, default=PROJECT_ROOT / "splits")
    parser.add_argument(
        "--templates-tsv",
        type=Path,
        default=PROJECT_ROOT / "data/mappings/cmscaller_templates_cms.tsv",
    )
    parser.add_argument(
        "--npz-path",
        type=Path,
        default=PROJECT_ROOT / "results/full_cohort_v3/test_predictions.npz",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=PROJECT_ROOT / "results/full_cohort_v3/cms_stratification",
    )
    parser.add_argument("--n-perm", type=int, default=1000)
    parser.add_argument("--fdr-threshold", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    logger = setup_logging()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    patient_to_record = build_patient_records(
        args.mappings_dir, args.features_dir, args.expression_dir, logger
    )
    expr_df, gene_meta = load_candidate_expression_matrix(
        patient_to_record, args.expression_dir, logger
    )
    gene_symbols = {gid: meta.get("gene_name", "") for gid, meta in gene_meta.items()}

    templates_df = load_cms_templates(args.templates_tsv)
    ntp_df = run_nearest_template_prediction(
        expr_df,
        templates_df,
        n_perm=args.n_perm,
        fdr_threshold=args.fdr_threshold,
        seed=args.seed,
        gene_symbols=gene_symbols,
    )

    split_map: Dict[str, str] = {}
    for split_name in ("train", "val", "test"):
        split_file = args.splits_dir / f"{split_name}_patients.json"
        if split_file.is_file():
            for pid in json.loads(split_file.read_text(encoding="utf-8")):
                split_map[str(pid)] = split_name

    pancan_df = fetch_pancanatlas_coad_clinical(
        list(ntp_df.index),
        cache_json=args.out_dir / "pancanatlas_coadread_clinical_cache.json",
    )
    merged = ntp_df.join(pancan_df, how="left")
    merged["split"] = [split_map.get(pid, "unknown") for pid in merged.index]

    calls_csv = args.out_dir / "coad_patient_molecular_calls.csv"
    merged.to_csv(calls_csv, index=True)

    summary = evaluate_test_predictions_by_cms(args.npz_path, merged)
    summary["fdr_threshold"] = float(args.fdr_threshold)
    summary["n_perm"] = int(args.n_perm)
    summary["seed"] = int(args.seed)
    try:
        summary["calls_csv"] = calls_csv.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        summary["calls_csv"] = calls_csv.name

    summary_json = args.out_dir / "coad_cms_stratification_summary.json"
    summary_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    logger.info("Cohort CMS counts: %s", summary["cohort_cms_counts"])
    logger.info("CMS vs MSI status: %s", summary["cms_vs_msi_status"])
    logger.info("Saved CMS summary to %s", summary_json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
