#!/usr/bin/env python3
"""
Deterministic unit tests for scripts/run_coad_cms_stratification.py using the
official CMScaller templates TSV and Nearest Template Prediction (NTP).
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from scripts.run_coad_cms_stratification import (  # noqa: E402
    CMS_CLASSES,
    _match_templates_to_expression,
    evaluate_test_predictions_by_cms,
    load_cms_templates,
    run_nearest_template_prediction,
)


def test_load_cms_templates_real_and_invalid(tmp_path: Path) -> None:
    real_tsv = PROJECT_ROOT / "data/mappings/cmscaller_templates_cms.tsv"
    df = load_cms_templates(real_tsv)
    assert len(df) == 529
    assert set(df["cms_class"]) == set(CMS_CLASSES)
    assert (df["ensembl_id"].str.startswith("ENSG")).all()
    assert (df["gene_symbol"].str.len() > 0).all()

    bad_cols = tmp_path / "bad_cols.tsv"
    bad_cols.write_text("entrez_id\tgene_symbol\tcms_class\n1\tCD8A\tCMS1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing required columns"):
        load_cms_templates(bad_cols)

    bad_cls = tmp_path / "bad_cls.tsv"
    bad_cls.write_text(
        "entrez_id\tgene_symbol\tensembl_id\tcms_class\n1\tCD8A\tENSG1\tCMS1\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="CMS template classes"):
        load_cms_templates(bad_cls)


def test_run_nearest_template_prediction_recovery_and_unclassified() -> None:
    tpl = load_cms_templates(PROJECT_ROOT / "data/mappings/cmscaller_templates_cms.tsv")
    sub_tpl = (
        tpl.groupby("cms_class", sort=True)
        .head(15)
        .reset_index(drop=True)
    )
    # Collapse to unique genes as in real RNA-seq expression tables while keeping multi-class edges in sub_tpl
    unique_genes = sub_tpl.drop_duplicates(subset=["ensembl_id"]).reset_index(drop=True)
    # Use versioned Ensembl IDs except 2 rows tested via symbol fallback
    gene_ids = [
        f"{row['ensembl_id']}.5" if idx >= 2 else row["gene_symbol"]
        for idx, row in unique_genes.iterrows()
    ]
    gene_symbols = {
        gid: row["gene_symbol"]
        for gid, (_, row) in zip(gene_ids, unique_genes.iterrows())
    }
    ensg_to_classes = sub_tpl.groupby("ensembl_id")["cms_class"].apply(list).to_dict()

    samples = [
        "PT_CMS1_A", "PT_CMS1_B", "PT_CMS1_C",
        "PT_CMS2_A", "PT_CMS2_B", "PT_CMS2_C",
        "PT_CMS3_A", "PT_CMS3_B", "PT_CMS3_C",
        "PT_CMS4_A", "PT_CMS4_B", "PT_CMS4_C",
        "PT_NOISE_A",
    ]
    rng = np.random.default_rng(123)
    mat = rng.normal(0.0, 0.25, size=(len(unique_genes), len(samples)))

    class_to_cols = {
        "CMS1": [0, 1, 2],
        "CMS2": [3, 4, 5],
        "CMS3": [6, 7, 8],
        "CMS4": [9, 10, 11],
    }
    for r_idx, (_, row) in enumerate(unique_genes.iterrows()):
        for cms_cls in ensg_to_classes[row["ensembl_id"]]:
            for c_idx in class_to_cols[cms_cls]:
                mat[r_idx, c_idx] += 3.5

    # Construct ambiguous sample equally activating all genes -> FDR >= 0.05 -> Unclassified
    mat[:, 12] = 0.0
    expr_df = pd.DataFrame(mat, index=gene_ids, columns=samples)

    calls_1 = run_nearest_template_prediction(
        expr_df, sub_tpl, n_perm=300, fdr_threshold=0.05, seed=42, gene_symbols=gene_symbols
    )
    calls_2 = run_nearest_template_prediction(
        expr_df, sub_tpl, n_perm=300, fdr_threshold=0.05, seed=42, gene_symbols=gene_symbols
    )
    pd.testing.assert_frame_equal(calls_1, calls_2)
    assert calls_1["n_matched_genes"].iloc[0] == len(unique_genes)

    for cls_name, cols in class_to_cols.items():
        for col_i in cols:
            sid = samples[col_i]
            assert calls_1.loc[sid, "predicted_cms"] == cls_name
            assert calls_1.loc[sid, "fdr"] < 0.05

    assert calls_1.loc["PT_NOISE_A", "predicted_cms"] == "Unclassified"

    # Verify multi-class marker edges are both preserved and zero-variance / NaN genes are skipped
    ahnak2_rows = sub_tpl[sub_tpl["gene_symbol"] == "AHNAK2"]
    assert set(ahnak2_rows["cms_class"]) == {"CMS1", "CMS4"}
    edges = _match_templates_to_expression(expr_df, sub_tpl, gene_symbols=gene_symbols)
    ahnak2_idx = int(expr_df.index.get_loc(unique_genes.loc[unique_genes["gene_symbol"] == "AHNAK2", "ensembl_id"].iloc[0] + ".5"))
    assert set(cls for idx, cls in edges if idx == ahnak2_idx) == {"CMS1", "CMS4"}

    expr_with_flat = expr_df.copy()
    flat_gid = f"{unique_genes.iloc[3]['ensembl_id']}.5"
    expr_with_flat.loc[flat_gid] = 2.0  # zero variance
    edges_after_flat = _match_templates_to_expression(expr_with_flat, sub_tpl, gene_symbols=gene_symbols)
    flat_idx = int(expr_with_flat.index.get_loc(flat_gid))
    assert all(idx != flat_idx for idx, _ in edges_after_flat)

    with pytest.raises(ValueError, match="at least 2 samples"):
        run_nearest_template_prediction(expr_df.iloc[:, :1], sub_tpl, n_perm=10)


def test_evaluate_test_predictions_by_cms(tmp_path: Path) -> None:
    patients = np.array([f"TCGA-AA-{i:04d}" for i in range(16)])
    gene_names = np.array(["CD8A", "CD3D", "CD274", "COL1A1", "ACTA2", "FAP", "EPCAM"])
    genes = np.array([f"ENSG{i:011d}.1" for i in range(len(gene_names))])

    rng = np.random.default_rng(7)
    targets = rng.normal(0.0, 0.5, size=(16, len(gene_names)))
    # Patients 0..5 = CMS1 (high immune), 6..11 = CMS4 (high stroma), 12..14 = CMS2, 15 = Unclassified
    targets[:6, :3] += 3.0
    targets[6:12, 3:6] += 3.0
    preds_good = targets + rng.normal(0.0, 0.25, size=targets.shape)
    preds_lin = targets * 0.6 + rng.normal(0.0, 0.4, size=targets.shape)

    npz_path = tmp_path / "test_predictions.npz"
    np.savez(
        npz_path,
        patients=patients,
        genes=genes,
        gene_names=gene_names,
        targets=targets.astype(np.float32),
        edge_aware_transformer_preds=preds_good.astype(np.float32),
        ridge_cv_tuned_preds=preds_lin.astype(np.float32),
    )

    cms_labels = ["CMS1"] * 6 + ["CMS4"] * 6 + ["CMS2"] * 3 + ["Unclassified"]
    calls_df = pd.DataFrame(
        {
            "patient_barcode": patients,
            "predicted_cms": cms_labels,
            "pancan_subtype": ["COAD_MSI"] * 5 + ["COAD_CIN"] * 11,
            "msi_status": ["MSI-H"] * 5 + ["MSS/MSI-L"] * 11,
            "split": ["test"] * 16,
        }
    ).set_index("patient_barcode")

    summary = evaluate_test_predictions_by_cms(npz_path, calls_df)
    assert summary["n_cohort_patients"] == 16
    assert summary["n_test_patients"] == 16
    assert summary["cohort_cms_counts"]["CMS1"] == 6
    assert summary["cms_vs_pancan_subtype"]["CMS1"]["COAD_MSI"] == 5

    ea_stats = summary["per_model_test_metrics_by_cms"]["edge_aware_transformer"]
    assert ea_stats["CMS1"]["median_gene_pearson_r"] is not None
    # Group with n=3 (<5) keeps RMSE/MAE but leaves correlation None
    assert ea_stats["CMS2"]["median_gene_pearson_r"] is None

    sig = summary["cms1_vs_cms4_signatures_test"]["edge_aware_transformer"]
    assert sig["immune_cms1_gt_cms4"]["p_value_greater"] < 0.01
    assert sig["stroma_cms4_gt_cms1"]["p_value_greater"] < 0.01
