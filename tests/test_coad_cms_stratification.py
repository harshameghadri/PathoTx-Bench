#!/usr/bin/env python3
"""
Deterministic unit tests for scripts/run_coad_cms_stratification.py using the
official CMScaller templates TSV and Nearest Template Prediction (NTP).
"""

import json
import logging
import sys
import urllib.error
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

import scripts.run_cohort_biology_and_heatmaps as bio  # noqa: E402
from scripts.run_coad_cms_stratification import (  # noqa: E402
    CMS_CLASSES,
    _match_templates_to_expression,
    evaluate_predicted_cms_concordance,
    evaluate_test_predictions_by_cms,
    fetch_pancanatlas_coad_clinical,
    load_cms_templates,
    run_nearest_template_prediction,
)
from src.models.spatial_graph_models import EdgeAwareSpatialTransformer  # noqa: E402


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


def test_predicted_cms_ntp_concordance_accuracy_balanced_and_collapsed(tmp_path: Path) -> None:
    tpl = load_cms_templates(PROJECT_ROOT / "data/mappings/cmscaller_templates_cms.tsv")
    sub_tpl = tpl.groupby("cms_class", sort=True).head(15).reset_index(drop=True)
    unique_genes = sub_tpl.drop_duplicates(subset=["ensembl_id"]).reset_index(drop=True)

    # 16 observed CMS1-CMS4 patients (4 per subtype) + 2 observed Unclassified patients
    patients = [f"TCGA-AA-{i:04d}" for i in range(18)]
    obs_labels = ["CMS1"] * 4 + ["CMS2"] * 4 + ["CMS3"] * 4 + ["CMS4"] * 4 + ["Unclassified"] * 2

    ensg_to_classes = sub_tpl.groupby("ensembl_id")["cms_class"].apply(list).to_dict()
    rng = np.random.default_rng(101)
    G = len(unique_genes)

    def _build_profile_matrix(patient_labels: list[str], signal: float = 4.0, noise_sd: float = 0.2) -> np.ndarray:
        mat = rng.normal(0.0, noise_sd, size=(len(patient_labels), G))
        for p_idx, cls_label in enumerate(patient_labels):
            if cls_label not in CMS_CLASSES:
                continue
            for g_idx, (_, row) in enumerate(unique_genes.iterrows()):
                if cls_label in ensg_to_classes[row["ensembl_id"]]:
                    mat[p_idx, g_idx] += signal
        return mat.astype(np.float32)

    targets = _build_profile_matrix(obs_labels, signal=4.0, noise_sd=0.15)
    preds_exact = _build_profile_matrix(obs_labels, signal=4.0, noise_sd=0.2)
    # Deliberately misclassify all 4 CMS3 patients as CMS4; keep CMS1, CMS2, CMS4 exact
    shifted_labels = ["CMS1"] * 4 + ["CMS2"] * 4 + ["CMS4"] * 4 + ["CMS4"] * 4 + ["Unclassified"] * 2
    preds_shifted = _build_profile_matrix(shifted_labels, signal=4.0, noise_sd=0.2)
    # Collapsed constant predictions (e.g., mean_predictor)
    preds_const = np.full_like(targets, 2.5)

    gene_ids = np.array([f"{eid}.3" for eid in unique_genes["ensembl_id"].tolist()])
    gene_names = np.array(unique_genes["gene_symbol"].tolist())

    npz_path = tmp_path / "test_predictions.npz"
    np.savez(
        npz_path,
        patients=np.array(patients),
        genes=gene_ids,
        gene_names=gene_names,
        targets=targets,
        edge_aware_transformer_preds=preds_exact,
        ridge_cv_tuned_preds=preds_shifted,
        mean_predictor_preds=preds_const,
    )

    calls_df = pd.DataFrame(
        {
            "patient_barcode": patients,
            "predicted_cms": obs_labels,
            "pancan_subtype": ["COAD_MSI"] * 4 + ["COAD_CIN"] * 14,
            "msi_status": ["MSI-H"] * 4 + ["MSS/MSI-L"] * 14,
            "split": ["test"] * 18,
        }
    ).set_index("patient_barcode")

    concordance = evaluate_predicted_cms_concordance(
        npz_path=npz_path,
        patient_calls_df=calls_df,
        templates_df=sub_tpl,
        n_perm=200,
        fdr_threshold=0.05,
        seed=42,
    )

    assert set(concordance.keys()) == {"edge_aware_transformer", "ridge_cv_tuned", "mean_predictor"}

    exact = concordance["edge_aware_transformer"]
    assert exact["status"] == "ok"
    assert exact["n_test_patients"] == 18
    assert exact["n_observed_cms1_to_4"] == 16
    assert exact["n_observed_unclassified"] == 2
    assert exact["n_overlap_template_genes"] == G
    assert exact["n_varying_template_genes"] == G
    assert exact["overall_accuracy"] == pytest.approx(1.0)
    assert exact["balanced_accuracy"] == pytest.approx(1.0)
    assert exact["n_fdr_called"] == 16
    assert exact["fdr_called_accuracy"] == pytest.approx(1.0)
    for cls_name in CMS_CLASSES:
        assert exact["confusion_matrix"][cls_name][cls_name] == 4

    shifted = concordance["ridge_cv_tuned"]
    assert shifted["status"] == "ok"
    assert shifted["confusion_matrix"]["CMS3"]["CMS4"] == 4
    assert shifted["confusion_matrix"]["CMS3"]["CMS3"] == 0
    assert shifted["overall_accuracy"] == pytest.approx(0.75)
    # Recalls: CMS1=1.0, CMS2=1.0, CMS3=0.0, CMS4=1.0 -> balanced_accuracy = 0.75
    assert shifted["balanced_accuracy"] == pytest.approx(0.75)
    assert shifted["fdr_called_accuracy"] is not None
    assert shifted["fdr_called_accuracy"] == pytest.approx(0.75)

    collapsed = concordance["mean_predictor"]
    assert collapsed["status"] == "skipped_insufficient_variance"
    assert collapsed["n_overlap_template_genes"] == G
    assert collapsed["n_varying_template_genes"] == 0
    assert collapsed["overall_accuracy"] == 0.0
    assert collapsed["balanced_accuracy"] == 0.0
    assert collapsed["n_fdr_called"] == 0
    assert collapsed["fdr_called_accuracy"] is None

    # Verify evaluate_test_predictions_by_cms integrates predicted_cms_ntp_concordance cleanly
    summary = evaluate_test_predictions_by_cms(
        npz_path=npz_path,
        patient_calls_df=calls_df,
        templates_df=sub_tpl,
        n_perm=200,
        fdr_threshold=0.05,
        seed=42,
    )
    assert "predicted_cms_ntp_concordance" in summary
    assert summary["predicted_cms_ntp_concordance"]["edge_aware_transformer"]["overall_accuracy"] == pytest.approx(1.0)


def test_fetch_pancanatlas_coad_clinical_reuses_local_cache_without_http(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Authentic cBioPortal PATIENT + SAMPLE schema (including -01 primary vs -11 normal sample ordering)
    payload = {
        "PATIENT": [
            {"patientId": "TCGA-AA-0001", "clinicalAttributeId": "SUBTYPE", "value": "COAD_MSI"},
            {"patientId": "TCGA-AA-0001", "clinicalAttributeId": "AJCC_PATHOLOGIC_TUMOR_STAGE", "value": "STAGE II"},
            {"patientId": "TCGA-AA-0002", "clinicalAttributeId": "SUBTYPE", "value": "COAD_CIN"},
        ],
        "SAMPLE": [
            {"patientId": "TCGA-AA-0001", "sampleId": "TCGA-AA-0001-11", "clinicalAttributeId": "MSI_SENSOR_SCORE", "value": "0.2"},
            {"patientId": "TCGA-AA-0001", "sampleId": "TCGA-AA-0001-01", "clinicalAttributeId": "MSI_SENSOR_SCORE", "value": "24.5"},
            {"patientId": "TCGA-AA-0001", "sampleId": "TCGA-AA-0001-01", "clinicalAttributeId": "TUMOR_TYPE", "value": "Mucinous Adenocarcinoma"},
            {"patientId": "TCGA-AA-0002", "sampleId": "TCGA-AA-0002-01", "clinicalAttributeId": "MSI_SENSOR_SCORE", "value": "0.8"},
        ],
    }
    v3_cache = tmp_path / "v3_cms" / "pancanatlas_coadread_clinical_cache.json"
    v3_cache.parent.mkdir(parents=True, exist_ok=True)
    v3_cache.write_text(json.dumps(payload), encoding="utf-8")

    dst_cache = tmp_path / "v4_cms" / "pancanatlas_coadread_clinical_cache.json"
    assert not dst_cache.exists()

    def _forbid_http(*_args, **_kwargs):
        raise AssertionError("HTTP urlopen must not be called when fallback cache is available")

    monkeypatch.setattr("urllib.request.urlopen", _forbid_http)

    df = fetch_pancanatlas_coad_clinical(
        ["TCGA-AA-0001", "TCGA-AA-0002", "TCGA-AA-9999"],
        cache_json=dst_cache,
        fallback_caches=(v3_cache,),
    )
    assert dst_cache.is_file()
    assert json.loads(dst_cache.read_text(encoding="utf-8")) == payload
    assert df.loc["TCGA-AA-0001", "pancan_subtype"] == "COAD_MSI"
    assert df.loc["TCGA-AA-0001", "msi_sensor_score"] == pytest.approx(24.5)
    assert df.loc["TCGA-AA-0001", "msi_status"] == "MSI-H"
    assert df.loc["TCGA-AA-0002", "msi_status"] == "MSS/MSI-L"
    assert df.loc["TCGA-AA-9999", "pancan_subtype"] == "NA"
    assert df.loc["TCGA-AA-9999", "msi_status"] == "NA"

    # Without any local/fallback cache and HTTP failure, safe NA fallback is returned
    def _fail_http(*_args, **_kwargs):
        raise urllib.error.URLError("offline")

    monkeypatch.setattr("urllib.request.urlopen", _fail_http)
    df_offline = fetch_pancanatlas_coad_clinical(
        ["TCGA-AA-0001"],
        cache_json=tmp_path / "missing_cache.json",
        fallback_caches=(),
    )
    assert df_offline.loc["TCGA-AA-0001", "pancan_subtype"] == "NA"
    assert df_offline.loc["TCGA-AA-0001", "msi_status"] == "NA"


def test_level0_tile_geometry_and_dual_attribution_metadata_schema(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Per-slide Level-0 box resolution helper
    g_read = bio.resolve_slide_level0_tile_geometry(
        {"read_size": 1024, "target_mpp": 0.5, "mpp_x": 0.5},
        tile_size=512,
    )
    assert g_read == {"tile_size_level0": 1024, "target_mpp": 0.5, "mpp_x": 0.5}

    # Exact v4 20x 40x-scanned slide schema (no read_size attr; mpp_x=0.2525, target_mpp=0.5 -> 1014)
    g_40x = bio.resolve_slide_level0_tile_geometry(
        {"target_mpp": np.float64(0.5), "mpp_x": np.float64(0.2525)},
        tile_size=512,
    )
    assert g_40x["tile_size_level0"] == 1014
    assert g_40x["target_mpp"] == pytest.approx(0.5)
    assert g_40x["mpp_x"] == pytest.approx(0.2525)

    # 20x native slide schema (mpp_x=0.5015, target_mpp=0.5 -> 510)
    g_20x = bio.resolve_slide_level0_tile_geometry(
        {"target_mpp": 0.5, "mpp_x": 0.5015},
        tile_size=512,
    )
    assert g_20x["tile_size_level0"] == 510

    # NaN target_mpp falls back cleanly to base tile_size
    g_nan = bio.resolve_slide_level0_tile_geometry(
        {"target_mpp": np.nan, "mpp_x": 0.25},
        tile_size=512,
    )
    assert g_nan == {"tile_size_level0": 512, "target_mpp": None, "mpp_x": 0.25}
    assert bio.resolve_slide_level0_tile_geometry({}, tile_size=256) == {
        "tile_size_level0": 256,
        "target_mpp": None,
        "mpp_x": None,
    }

    # 2. End-to-end attention_metadata.json schema with dual slide/patient attribution + Level-0 boxes
    results_dir = tmp_path / "results_v4"
    ckpt_dir = results_dir / "checkpoints"
    wsi_dir = tmp_path / "wsi"
    feat_dir = tmp_path / "features_20x_mpp05" / "slide_features"
    map_dir = tmp_path / "mappings"
    for d in (ckpt_dir, wsi_dir, feat_dir, map_dir):
        d.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(7)
    model = EdgeAwareSpatialTransformer(
        input_dim=8, d_model=16, n_heads=4, n_layers=1, n_genes=4, dropout=0.0
    ).eval()
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "feat_mean": torch.zeros(8, dtype=torch.float32),
            "feat_std": torch.ones(8, dtype=torch.float32),
            "model_config": {
                "class": "EdgeAwareSpatialTransformer",
                "kwargs": {"input_dim": 8, "d_model": 16, "n_heads": 4, "n_layers": 1, "n_genes": 4, "dropout": 0.0},
            },
        },
        ckpt_dir / "edge_aware_transformer.pt",
    )

    slide_1 = "TCGA-AA-0001-01A-01-TS1"
    slide_2 = "TCGA-AA-0001-01A-01-BS1"
    rng = np.random.default_rng(13)
    feats = rng.normal(size=(60, 8)).astype(np.float32)
    xs = np.repeat(np.arange(10) * 1024, 6) + 2048
    ys = np.tile(np.arange(6) * 1024, 10) + 2048
    coords = np.column_stack([xs, ys]).astype(np.int32)
    with h5py.File(feat_dir / f"{slide_1}.h5", "w") as hf:
        hf.create_dataset("features", data=feats)
        hf.create_dataset("coordinates", data=coords)
        hf.attrs["mpp_x"] = 0.25
        hf.attrs["target_mpp"] = 0.5
        hf.attrs["objective_power"] = 40.0

    (wsi_dir / f"{slide_1}.svs").write_bytes(b"fake-svs")

    pd.DataFrame(
        [
            {
                "patient_barcode": "TCGA-AA-0001",
                "wsi_filename": f"{slide_1}.svs",
                "sample_type_wsi": "Primary Tumor",
                "sample_type_rna": "Primary Tumor",
            },
            {
                "patient_barcode": "TCGA-AA-0001",
                "wsi_filename": f"{slide_2}.svs",
                "sample_type_wsi": "Primary Tumor",
                "sample_type_rna": "Primary Tumor",
            },
        ]
    ).to_csv(map_dir / "paired_samples_full_cohort.csv", index=False)

    gene_names = np.array(["CD8A", "COL1A1", "MKI67", "IGKC"])
    targets = np.array([[5.40, 6.20, 4.10, 7.00]], dtype=np.float32)
    bag_preds = np.array([[9.25, 8.75, 2.50, 6.10]], dtype=np.float32)
    np.savez(
        results_dir / "test_predictions.npz",
        patients=np.array(["TCGA-AA-0001"]),
        slide_stems=np.array([slide_1]),
        patient_all_slides=np.array([f"{slide_1};{slide_2}"]),
        genes=np.array(["ENSG1", "ENSG2", "ENSG3", "ENSG4"]),
        gene_names=gene_names,
        targets=targets,
        edge_aware_transformer_preds=bag_preds,
    )
    (results_dir / "final_benchmark_report.json").write_text(
        json.dumps({"deep_architectures": {"edge_aware_transformer": {"median_pearson_r": 0.37}}}),
        encoding="utf-8",
    )

    class _FakeSlide:
        dimensions = (16000, 12000)

        def get_thumbnail(self, _size):
            arr = np.full((300, 400, 3), 245, dtype=np.uint8)
            arr[40:260, 40:360] = np.array([185, 115, 165], dtype=np.uint8)
            return Image.fromarray(arr, mode="RGB")

        def close(self):
            pass

    monkeypatch.setattr(bio.openslide, "OpenSlide", lambda _p: _FakeSlide())

    payload = bio.generate_wsi_attention_heatmaps(
        results_dir=results_dir,
        wsi_dir=wsi_dir,
        features_dir=feat_dir,
        mappings_dir=map_dir,
        n_slides=1,
        tile_size=512,
        device=torch.device("cpu"),
        logger=logging.getLogger("test_bio"),
    )

    assert len(payload["slides"]) == 1
    slide_rec = payload["slides"][0]
    assert slide_rec["tile_size_level0"] == 1024
    assert slide_rec["target_mpp"] == pytest.approx(0.5)
    assert slide_rec["mpp_x"] == pytest.approx(0.25)
    assert slide_rec["top_patches"][0]["tile_size"] == 1024
    assert slide_rec["top_patches"][0]["tile_size_level0"] == 1024

    assert len(payload["gene_specific_attributions"]) == 3
    gene_to_idx = {g: i for i, g in enumerate(gene_names)}
    for attr_rec in payload["gene_specific_attributions"]:
        tg = attr_rec["target_gene"]
        g_idx = gene_to_idx[tg]
        assert attr_rec["tile_size_level0"] == 1024
        assert attr_rec["target_mpp"] == pytest.approx(0.5)
        assert attr_rec["mpp_x"] == pytest.approx(0.25)
        assert attr_rec["true_expression"] == pytest.approx(float(targets[0, g_idx]))
        assert attr_rec["patient_bag_pred_expression"] == pytest.approx(float(bag_preds[0, g_idx]))
        assert np.isfinite(attr_rec["slide_pred_expression"])
        assert attr_rec["slide_pred_expression"] != pytest.approx(attr_rec["patient_bag_pred_expression"])
        kg = attr_rec["key_genes"][tg]
        assert kg["slide_pred_expression"] == pytest.approx(attr_rec["slide_pred_expression"])
        assert kg["patient_bag_pred_expression"] == pytest.approx(attr_rec["patient_bag_pred_expression"])
        assert kg["true_expression"] == pytest.approx(attr_rec["true_expression"])

    meta_disk = json.loads((results_dir / "attention_heatmaps" / "attention_metadata.json").read_text(encoding="utf-8"))
    assert meta_disk["gene_specific_attributions"][0]["patient_bag_pred_expression"] == pytest.approx(9.25)
