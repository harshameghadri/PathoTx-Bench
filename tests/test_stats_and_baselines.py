#!/usr/bin/env python3
"""
Unit tests for statistical validity, hypothesis testing, linear baselines,
benchmark suite target-leakage fixes, and evaluation metrics/visualizations.
"""

import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from hypothesis_test import HypothesisTester
from models.linear_baselines import LinearBaseline, create_baseline_suite
from benchmark_suite import BenchmarkSuite
from eval import ModelEvaluator, compute_zscored_overall_correlation, main as eval_main
from train_mil import MILRegressor


class TestHypothesisTesterStatisticalValidity(unittest.TestCase):
    """Tests for one-sided tests, standardized BH-FDR, composite signature test, and Hallmark source."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def _write_npz(self, targets, preds, genes, gene_names, model_name="test_model"):
        npz_path = os.path.join(self.temp_dir, "test_predictions.npz")
        patients = np.array([f"TCGA-AA-{i:04d}" for i in range(targets.shape[0])])
        np.savez(
            npz_path,
            targets=targets.astype(np.float32),
            patients=patients,
            slide_stems=patients,
            genes=np.array(genes),
            gene_names=np.array(gene_names),
            **{f"{model_name}_preds": preds.astype(np.float32)},
        )

    def test_one_sided_pvalues_reject_negative_correlations_and_standardize_fdr(self):
        rng = np.random.default_rng(123)
        n_patients = 40
        n_genes = 60

        genes = [f"ENSG{i:011d}.1" for i in range(n_genes)]
        gene_names = [f"GENE_{i}" for i in range(n_genes)]
        # Put hypothesis A genes in indices 0..6
        hyp_a = ["CD8A", "CD3D", "CD3E", "PTPRC", "CD68", "CD163", "IGKC"]
        for i, sym in enumerate(hyp_a):
            gene_names[i] = sym

        targets = rng.normal(size=(n_patients, n_genes))
        preds = rng.normal(size=(n_patients, n_genes))

        # Genes 0..4: strongly NEGATIVE correlation (must NEVER pass one-sided FDR)
        for g in range(5):
            preds[:, g] = -targets[:, g] + rng.normal(scale=0.1, size=n_patients)

        # Genes 5..9: strongly POSITIVE correlation
        for g in range(5, 10):
            preds[:, g] = targets[:, g] + rng.normal(scale=0.1, size=n_patients)

        # Genes 10..14: collapsed constant predictions
        for g in range(10, 15):
            preds[:, g] = 2.5

        # Gene 15: monotone rank-preserving (Spearman high) but Pearson distorted by outlier
        x_rank = np.linspace(-2.0, 2.0, n_patients)
        targets[:, 15] = x_rank
        preds[:, 15] = np.exp(x_rank * 2.5)
        targets[-1, 15] = 2.1
        preds[-1, 15] = 1e-6  # breaks linear Pearson while Spearman remains strongly positive

        self._write_npz(targets, preds, genes, gene_names)
        tester = HypothesisTester(self.temp_dir, model_name="test_model")
        panel_df = tester.get_panel_evaluations()

        # Required FDR columns
        self.assertIn("spearman_significant_fdr", panel_df.columns)
        self.assertIn("pearson_significant_fdr", panel_df.columns)
        self.assertIn("significant_fdr", panel_df.columns)
        pd.testing.assert_series_equal(
            panel_df["significant_fdr"],
            panel_df["spearman_significant_fdr"],
            check_names=False,
        )

        # Negative correlation genes must have p > 0.5 and NEVER be significant under FDR
        for g in range(5):
            row = panel_df.iloc[g]
            self.assertLess(row["pearson_r"], -0.8)
            self.assertGreater(row["pearson_p"], 0.5)
            self.assertGreater(row["spearman_p"], 0.5)
            self.assertFalse(bool(row["significant_fdr"]))
            self.assertFalse(bool(row["pearson_significant_fdr"]))
            self.assertFalse(bool(row["spearman_significant_fdr"]))

        # Positive correlation genes should have tiny p and pass FDR
        for g in range(5, 10):
            row = panel_df.iloc[g]
            self.assertGreater(row["pearson_r"], 0.8)
            self.assertLess(row["pearson_p"], 1e-4)
            self.assertLess(row["spearman_p"], 1e-4)
            self.assertTrue(bool(row["significant_fdr"]))

        # Constant predictions stay in panel with r=0, rho=0, p=1
        for g in range(10, 15):
            row = panel_df.iloc[g]
            self.assertEqual(row["pearson_r"], 0.0)
            self.assertEqual(row["spearman_rho"], 0.0)
            self.assertEqual(row["pearson_p"], 1.0)
            self.assertEqual(row["spearman_p"], 1.0)

        # Verify Hypothesis A n_significant_fdr matches spearman_q < 0.05 (genes 5..6 = 2 genes)
        res_a = tester.test_gene_set_hypothesis("A")
        self.assertEqual(res_a["n_significant_fdr"], 2)
        for g_res in res_a["gene_results"]:
            self.assertEqual(g_res["significant_fdr"], g_res["spearman_significant_fdr"])
            self.assertIn("pearson_significant_fdr", g_res)

    def test_composite_signature_test_positive_negative_and_collapsed(self):
        rng = np.random.default_rng(7)
        n_patients = 45
        n_genes = 50
        genes = [f"ENSG{i:011d}.1" for i in range(n_genes)]
        gene_names = [f"BG_{i}" for i in range(n_genes)]

        # Hypothesis B (3 genes: MKI67, PCNA, TOP2A), C (4 genes), A (7 genes)
        domain_b = ["MKI67", "PCNA", "TOP2A"]
        domain_c = ["COL1A1", "ACTA2", "FAP", "VIM"]
        domain_e = ["TP53", "BAX", "BCL2"]
        for idx, sym in enumerate(domain_b + domain_c + domain_e):
            gene_names[idx] = sym

        targets = rng.normal(size=(n_patients, n_genes))
        preds = rng.normal(scale=0.5, size=(n_patients, n_genes))

        # Domain B (3 genes): true patient-level latent signal + small noise -> strong composite
        latent_b = rng.normal(size=n_patients)
        for idx in range(3):
            targets[:, idx] = latent_b * (idx + 1.0) + rng.normal(scale=0.3, size=n_patients)
            preds[:, idx] = latent_b + rng.normal(scale=0.3, size=n_patients)
        # Collapse one gene in domain B to constant prediction -> treated as 0 z-score contribution
        preds[:, 2] = 1.23

        # Domain C (4 genes): anti-correlated predictions
        latent_c = rng.normal(size=n_patients)
        for idx in range(3, 7):
            targets[:, idx] = latent_c + rng.normal(scale=0.2, size=n_patients)
            preds[:, idx] = -latent_c + rng.normal(scale=0.2, size=n_patients)

        # Domain E (3 genes): ALL predictions collapsed to constants
        for idx in range(7, 10):
            preds[:, idx] = 0.75

        self._write_npz(targets, preds, genes, gene_names)
        tester = HypothesisTester(self.temp_dir, model_name="test_model")

        # Domain B: composite signature works cleanly for n=3 even with 1 collapsed gene
        res_b = tester.test_gene_set_hypothesis("B")
        self.assertEqual(res_b["overall_test_method"], "composite_signature_pearson_greater")
        self.assertEqual(res_b["overall_p_value"], res_b["composite_p_value"])
        self.assertGreater(res_b["composite_pearson_r"], 0.6)
        self.assertLess(res_b["composite_p_value"], 1e-4)
        self.assertGreater(res_b["composite_spearman_rho"], 0.5)
        self.assertLess(res_b["composite_spearman_p"], 1e-3)
        self.assertTrue(res_b["overall_significant"])
        self.assertIn("enrichment_p_value", res_b)
        self.assertLess(res_b["enrichment_p_value"], 0.05)

        # Domain C: negative correlations yield p > 0.5 and overall_significant=False
        res_c = tester.test_gene_set_hypothesis("C")
        self.assertEqual(res_c["overall_test_method"], "composite_signature_pearson_greater")
        self.assertLess(res_c["composite_pearson_r"], -0.5)
        self.assertGreater(res_c["composite_p_value"], 0.5)
        self.assertFalse(res_c["overall_significant"])

        # Domain E: all collapsed predictions -> composite r=0.0, p=1.0, overall_significant=False
        res_e = tester.test_gene_set_hypothesis("E")
        self.assertEqual(res_e["composite_pearson_r"], 0.0)
        self.assertEqual(res_e["composite_p_value"], 1.0)
        self.assertFalse(res_e["overall_significant"])

    def test_hallmark_enrichment_gene_set_source_column(self):
        rng = np.random.default_rng(99)
        genes = [f"ENSG{i:011d}.1" for i in range(30)]
        gene_names = ["COL1A1", "ACTA2", "VIM", "CD8A", "MKI67"] + [f"G_{i}" for i in range(25)]
        targets = rng.normal(size=(20, 30))
        preds = rng.normal(size=(20, 30))
        self._write_npz(targets, preds, genes, gene_names)

        tester = HypothesisTester(self.temp_dir, model_name="test_model")
        df_hallmark = tester.compute_hallmark_enrichment()
        self.assertIn("gene_set_source", df_hallmark.columns)
        self.assertTrue((df_hallmark["gene_set_source"] == "curated_hallmark_subset").all())

    def test_hypothesis_report_and_marimo_fdr_alignment(self):
        """Regression test: Spearman FDR q, Status/Significant flags, and Volcano match when Pearson vs Spearman disagree."""
        rng = np.random.default_rng(123)
        n_patients = 30
        n_genes = 20
        genes = [f"ENSG{i:011d}.1" for i in range(n_genes)]
        gene_names = ["CD3D", "CD8A", "CD3E", "PTPRC", "FOXP3", "CD68", "CD163"] + [f"BG_{i}" for i in range(7, n_genes)]
        targets = rng.normal(size=(n_patients, n_genes))
        preds = rng.normal(size=(n_patients, n_genes))

        # Gene 0 (CD3D): Pearson distorted HIGH by a single extreme outlier -> pearson_q < 0.05, spearman_q >= 0.05
        bg = np.linspace(0.0, 0.1, n_patients - 1)
        targets[:-1, 0] = bg
        preds[:-1, 0] = -bg  # monotone non-positive on first n-1 points -> weak Spearman rho
        targets[-1, 0] = 500.0
        preds[-1, 0] = 500.0

        # Gene 1 (CD8A): Spearman high monotone rank, Pearson ruined by opposite outlier -> spearman_q < 0.05, pearson_q >= 0.05
        rx = np.linspace(-2.0, 2.0, n_patients)
        targets[:, 1] = rx
        preds[:, 1] = np.exp(rx * 2.5)
        targets[-1, 1] = 500.0
        preds[-1, 1] = -500.0

        self._write_npz(targets, preds, genes, gene_names)
        tester = HypothesisTester(self.temp_dir, model_name="test_model")
        res_a = tester.test_gene_set_hypothesis("A")
        by_name = {r["gene_name"]: r for r in res_a["gene_results"]}
        self.assertLess(by_name["CD3D"]["pearson_q"], 0.05)
        self.assertGreaterEqual(by_name["CD3D"]["spearman_q"], 0.05)
        self.assertFalse(by_name["CD3D"]["significant_fdr"])
        self.assertGreaterEqual(by_name["CD8A"]["pearson_q"], 0.05)
        self.assertLess(by_name["CD8A"]["spearman_q"], 0.05)
        self.assertTrue(by_name["CD8A"]["significant_fdr"])

        report_dir = os.path.join(self.temp_dir, "reports")
        tester.generate_hypothesis_report(res_a, report_dir)
        md_text = open(os.path.join(report_dir, "hypothesis_A_report.md")).read()
        self.assertIn("Spearman q", md_text)
        self.assertIn("Significant (FDR<0.05)", md_text)
        cd3d_line = [ln for ln in md_text.splitlines() if "| CD3D |" in ln][0]
        self.assertIn(f"{by_name['CD3D']['spearman_q']:.2e}", cd3d_line)
        self.assertIn("| False |", cd3d_line)

        # Verify marimo_app Sections 4, 6, and 8 against synthetic results where pearson_q and spearman_q diverge
        marimo_root = os.path.join(self.temp_dir, "marimo_probe")
        res_v3 = os.path.join(marimo_root, "results", "full_cohort_v3")
        hyp_dir = os.path.join(res_v3, "hypothesis_validation")
        os.makedirs(hyp_dir, exist_ok=True)
        eval_rows = []
        for idx, gsym in enumerate(["CD3D", "CD8A", "COL1A1", "MKI67"]):
            if gsym == "CD3D":
                pq, pp, pr = 1e-4, 1e-5, 0.85
                sq, sp, sr = 0.40, 0.35, 0.05
                sig = False
            elif gsym == "COL1A1":
                pq, pp, pr = 1e-4, 2e-5, 0.80
                sq, sp, sr = 0.60, 0.55, 0.02
                sig = False
            elif gsym == "CD8A":
                pq, pp, pr = 0.40, 0.35, 0.05
                sq, sp, sr = 1e-4, 1e-5, 0.85
                sig = True
            else:
                pq, pp, pr = 0.60, 0.55, 0.02
                sq, sp, sr = 0.60, 0.55, 0.02
                sig = False
            eval_rows.append({
                "gene": f"ENSG{idx:011d}.1",
                "gene_name": gsym,
                "gene_type": "protein_coding",
                "gene_idx": idx,
                "pearson_r": pr,
                "pearson_p": pp,
                "pearson_q": pq,
                "spearman_rho": sr,
                "spearman_p": sp,
                "spearman_q": sq,
                "mse": 0.1,
                "mae": 0.2,
                "significant_fdr": sig,
                "spearman_significant_fdr": sig,
                "pearson_significant_fdr": pq < 0.05,
            })
        pd.DataFrame(eval_rows).to_csv(os.path.join(res_v3, "ridge_cv_tuned_gene_evaluations.csv"), index=False)
        with open(os.path.join(res_v3, "final_benchmark_report.json"), "w") as f:
            json.dump({"linear_baselines": {"ridge_cv_tuned": {"median_pearson_r": 0.2}}, "deep_architectures": {}}, f)
        hyp_payload = {
            "cohort": "Test",
            "primary_model": "ridge_cv_tuned",
            "hypotheses": {
                "A": {
                    "hypothesis_description": "Immune",
                    "genes_tested": ["CD3D", "CD8A"],
                    "median_pearson": 0.45,
                    "median_spearman": 0.45,
                    "composite_pearson_r": 0.5,
                    "overall_test_method": "composite_signature_pearson_greater",
                    "n_significant_fdr": 1,
                    "n_genes": 2,
                    "overall_p_value": 0.01,
                    "overall_significant": True,
                    "gene_results": [
                        {
                            "gene_name": "CD3D",
                            "gene_id": "ENSG00000000000.1",
                            "pearson_r": 0.85,
                            "spearman_rho": 0.05,
                            "pearson_q": 1e-4,
                            "spearman_q": 0.40,
                            "significant_fdr": False,
                            "correlate": "TILs",
                        },
                        {
                            "gene_name": "CD8A",
                            "gene_id": "ENSG00000000001.1",
                            "pearson_r": 0.05,
                            "spearman_rho": 0.85,
                            "pearson_q": 0.40,
                            "spearman_q": 1e-4,
                            "significant_fdr": True,
                            "correlate": "CTLs",
                        },
                    ],
                }
            },
            "per_model_hypotheses": {},
            "per_model_top_bottom": {
                "ridge_cv_tuned": {
                    "top_10": [
                        {
                            "rank": 1,
                            "gene": "CD3D",
                            "gene_id": "ENSG00000000000.1",
                            "pearson_r": 0.85,
                            "spearman_rho": 0.05,
                            "pearson_q": 1e-4,
                            "spearman_q": 0.40,
                            "status": "Not Significant",
                        }
                    ],
                    "bottom_10": [
                        {
                            "rank": 1,
                            "gene": "CD8A",
                            "gene_id": "ENSG00000000001.1",
                            "pearson_r": 0.05,
                            "spearman_rho": 0.85,
                            "pearson_q": 0.40,
                            "spearman_q": 1e-4,
                            "status": "Significant (FDR < 0.05)",
                        }
                    ],
                }
            },
        }
        hyp_payload["per_model_hypotheses"]["ridge_cv_tuned"] = hyp_payload["hypotheses"]
        with open(os.path.join(hyp_dir, "hypothesis_summary.json"), "w") as f:
            json.dump(hyp_payload, f)

        import marimo_app

        orig_cwd = os.getcwd()
        os.chdir(marimo_root)
        try:
            _, defs = marimo_app.app.run()
        finally:
            os.chdir(orig_cwd)

        import html as _html

        # Check Section 4 & Section 6 HTML rendering contains Spearman FDR q matching Status / Significant
        hyp_html = _html.unescape(defs["hyp_view"].text)
        self.assertIn("Spearman FDR q", hyp_html)
        self.assertIn("4.00e-01", hyp_html)
        tb_html = _html.unescape(defs["tb_view"].text)
        self.assertIn("Spearman FDR q", tb_html)
        self.assertIn("4.00e-01", tb_html)
        self.assertEqual(defs["MODEL_OPTIONS"][defs["model_selector"].value]["sig_fdr"], 1)
        # Check Section 8 Volcano uses Spearman BH-FDR (=1 sig gene, CD8A) instead of Pearson BH-FDR (=2 sig genes)
        volcano_html = _html.unescape(defs["volcano_view"].text).replace("\\u003c", "<").replace("\\u002f", "/")
        self.assertIn("Spearman FDR q < 0.05 (1 genes)", volcano_html)
        self.assertIn("Benjamini-Hochberg FDR Volcano Plot (Spearman)", volcano_html)
        self.assertIn("(1/4 Significant at alpha = 0.05)", volcano_html)


class TestLinearBaselinesImprovements(unittest.TestCase):
    """Tests for normalize_features, ridge_cv, fit_with_validation, gene_means fallback, and evaluate."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_normalize_features_honored_in_fit_predict_save_load(self):
        rng = np.random.default_rng(11)
        X_train = rng.normal(size=(30, 8))
        X_train[:, 0] *= 1000.0  # stark scale difference
        X_train[:, 1] *= 0.001
        X_test = rng.normal(size=(10, 8))
        X_test[:, 0] *= 1000.0
        X_test[:, 1] *= 0.001

        y_train = (0.01 * X_train[:, 0] + 500.0 * X_train[:, 1] + rng.normal(scale=0.1, size=30))[:, None]

        m_norm = LinearBaseline(model_type="ridge", alpha=1.0, normalize_features=True).fit(X_train, y_train)
        m_raw = LinearBaseline(model_type="ridge", alpha=1.0, normalize_features=False).fit(X_train, y_train)

        preds_norm = m_norm.predict(X_test)
        preds_raw = m_raw.predict(X_test)
        # Unnormalized Ridge with alpha=1.0 differs sharply from standardized Ridge
        self.assertFalse(np.allclose(preds_norm, preds_raw, atol=1e-2))

        # Verify unnormalized matches sklearn Ridge directly without scaler
        from sklearn.linear_model import Ridge
        direct_preds = Ridge(alpha=1.0).fit(X_train, y_train[:, 0]).predict(X_test)[:, None]
        np.testing.assert_allclose(preds_raw, direct_preds, atol=1e-10)

        # Verify save & load preserves normalize_features=False
        save_path = os.path.join(self.temp_dir, "ridge_unnorm.joblib")
        m_raw.save(save_path)
        loaded = LinearBaseline.load(save_path)
        self.assertFalse(loaded.normalize_features)
        np.testing.assert_allclose(loaded.predict(X_test), preds_raw, atol=1e-10)

    def test_ridge_cv_vectorized_multioutput_and_edge_cases(self):
        rng = np.random.default_rng(42)
        X_train = rng.normal(size=(40, 12))
        X_test = rng.normal(size=(15, 12))
        y_train = np.column_stack([
            X_train[:, 0] * 2.0 + rng.normal(scale=0.05, size=40),
            X_train[:, 1] * -1.5 + rng.normal(scale=2.0, size=40),
            np.full(40, 7.5),  # constant target gene
        ])
        y_test = np.column_stack([
            X_test[:, 0] * 2.0 + rng.normal(scale=0.05, size=15),
            X_test[:, 1] * -1.5 + rng.normal(scale=2.0, size=15),
            X_test[:, 2],  # non-constant at test time
        ])

        model = LinearBaseline(model_type="ridge_cv").fit(X_train, y_train)
        self.assertTrue(model.is_fitted)
        self.assertIsNotNone(model.multi_model)
        preds = model.predict(X_test)
        self.assertEqual(preds.shape, (15, 3))
        np.testing.assert_allclose(preds[:, 2], 7.5, atol=1e-6)

        metrics = model.evaluate(X_test, y_test)
        self.assertEqual(metrics["n_genes_fitted"], 3)
        self.assertEqual(len(metrics["gene_correlations"]), 3)
        self.assertGreater(metrics["gene_correlations"][0]["pearson"], 0.9)
        self.assertEqual(metrics["gene_correlations"][2]["pearson"], 0.0)

        # Save & load round-trip
        save_path = os.path.join(self.temp_dir, "ridge_cv.joblib")
        model.save(save_path)
        loaded = LinearBaseline.load(save_path)
        np.testing.assert_allclose(loaded.predict(X_test), preds, atol=1e-10)

        # Single-sample and single-gene edge cases without warning/crash
        m_one = LinearBaseline(model_type="ridge_cv").fit(X_train[:1], y_train[:1])
        self.assertEqual(m_one.predict(X_test[:2]).shape, (2, 3))
        m_one_gene = LinearBaseline(model_type="ridge_cv").fit(X_train, y_train[:, :1])
        self.assertEqual(m_one_gene.predict(X_test).shape, (15, 1))

        suite = create_baseline_suite()
        self.assertIn("ridge_cv", suite)

    def test_fit_with_validation_tunes_hyperparams_and_avoids_collapse(self):
        rng = np.random.default_rng(101)
        X_train = rng.normal(size=(35, 6))
        X_val = rng.normal(size=(20, 6))
        y_train = np.column_stack([
            X_train[:, 0] * 3.0 + rng.normal(scale=0.1, size=35),
            X_train[:, 1] * -2.0 + rng.normal(scale=0.1, size=35),
        ])
        y_val = np.column_stack([
            X_val[:, 0] * 3.0 + rng.normal(scale=0.1, size=20),
            X_val[:, 1] * -2.0 + rng.normal(scale=0.1, size=20),
        ])

        enet = LinearBaseline(model_type="elastic_net")
        ret = enet.fit_with_validation(
            X_train, y_train, X_val, y_val,
            param_grid={"alpha": [0.01, 50.0], "l1_ratio": [0.5]},
        )
        self.assertIs(ret, enet)
        self.assertTrue(enet.is_fitted)
        self.assertEqual(enet.best_params_["alpha"], 0.01)
        self.assertGreater(enet.best_val_score_, 0.9)

    def test_gene_means_fallback_and_evaluate_keeps_collapsed_predictions(self):
        rng = np.random.default_rng(55)
        X_train = rng.normal(size=(20, 5))
        X_test = rng.normal(size=(10, 5))
        # Gene 0 is constant 42.0 in train; Gene 1 varies in train
        y_train = np.column_stack([
            np.full(20, 42.0),
            X_train[:, 0] * 1.5 + 10.0,
        ])
        y_test = np.column_stack([
            rng.normal(loc=42.0, scale=1.0, size=10),
            X_test[:, 0] * 1.5 + 10.0,
        ])

        # High alpha elastic_net shrinks Gene 1 weights to zero too -> collapsed predictions
        enet = LinearBaseline(model_type="elastic_net", alpha=100.0, l1_ratio=0.5).fit(X_train, y_train)
        self.assertIsNotNone(enet.gene_means)
        np.testing.assert_allclose(enet.gene_means[0], 42.0)

        preds = enet.predict(X_test)
        # Constant/collapsed gene must predict training mean (42.0), not 0.0
        np.testing.assert_allclose(preds[:, 0], 42.0)
        np.testing.assert_allclose(preds[:, 1], enet.gene_means[1])

        metrics = enet.evaluate(X_test, y_test)
        # Must NOT drop collapsed predictions; both non-constant test genes appear with r=0.0
        self.assertEqual(len(metrics["gene_correlations"]), 2)
        self.assertEqual(metrics["median_pearson"], 0.0)
        self.assertEqual(metrics["median_spearman"], 0.0)

    def test_parallel_elastic_net_and_vectorized_ridge_match_sequential(self):
        from sklearn.linear_model import ElasticNet as SkElasticNet, Ridge as SkRidge
        from sklearn.preprocessing import StandardScaler

        rng = np.random.default_rng(77)
        n_train, n_test, d, g_total = 32, 10, 12, 48  # >= 32 hits parallel ElasticNet path
        X_train = rng.normal(size=(n_train, d))
        X_test = rng.normal(size=(n_test, d))
        y_train = X_train[:, :4] @ rng.normal(size=(4, g_total)) + rng.normal(scale=0.1, size=(n_train, g_total))
        # Make gene 5 strictly constant in train
        y_train[:, 5] = 7.5

        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_train)
        X_te_s = scaler.transform(X_test)

        # 1. Parallel ElasticNet vs sequential per-gene ElasticNet
        enet = LinearBaseline(model_type="elastic_net", alpha=0.1, l1_ratio=0.5, random_state=42).fit(X_train, y_train)
        self.assertIsNone(enet.multi_model)
        self.assertEqual(len(enet.models), g_total - 1)  # Constant gene 5 skipped, falls back to gene_means[5]
        preds_par = enet.predict(X_test)

        preds_seq = np.tile(np.mean(y_train, axis=0), (n_test, 1))
        for j in range(g_total):
            if np.var(y_train[:, j]) == 0:
                continue
            m = SkElasticNet(alpha=0.1, l1_ratio=0.5, max_iter=2000, random_state=42).fit(X_tr_s, y_train[:, j])
            preds_seq[:, j] = m.predict(X_te_s)
        np.testing.assert_allclose(preds_par, preds_seq, atol=1e-10)

        enet_path = os.path.join(self.temp_dir, "enet_parallel.joblib")
        enet.save(enet_path)
        enet_loaded = LinearBaseline.load(enet_path)
        np.testing.assert_allclose(enet_loaded.predict(X_test), preds_seq, atol=1e-10)

        # 2. Vectorized Ridge vs sequential per-gene Ridge
        ridge = LinearBaseline(model_type="ridge", alpha=5.0).fit(X_train, y_train)
        self.assertIsNotNone(ridge.multi_model)
        preds_vec = ridge.predict(X_test)
        preds_r_seq = np.zeros((n_test, g_total), dtype=np.float64)
        for j in range(g_total):
            m = SkRidge(alpha=5.0).fit(X_tr_s, y_train[:, j])
            preds_r_seq[:, j] = m.predict(X_te_s)
        np.testing.assert_allclose(preds_vec, preds_r_seq, atol=1e-10)

        ridge_path = os.path.join(self.temp_dir, "ridge_vec.joblib")
        ridge.save(ridge_path)
        ridge_loaded = LinearBaseline.load(ridge_path)
        np.testing.assert_allclose(ridge_loaded.predict(X_test), preds_r_seq, atol=1e-10)


class TestBenchmarkSuiteLeakageAndGeneCap(unittest.TestCase):
    """Tests for cross_modal zero-leakage and removal of 100-gene cap / collapsed gene drop."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_cross_modal_never_receives_batch_targets_and_evaluates_all_genes(self):
        from models.transformer_models import CrossModalTransformer

        suite = BenchmarkSuite(output_dir=os.path.join(self.temp_dir, "bench"), device="cpu", random_seed=42)
        rng = np.random.default_rng(0)
        n_genes = 120  # > 100 to verify removal of min(..., 100) cap
        X_train = rng.normal(size=(8, 512)).astype(np.float32)
        Y_train = rng.normal(size=(8, n_genes)).astype(np.float32)
        X_val = rng.normal(size=(6, 512)).astype(np.float32)
        Y_val = rng.normal(size=(6, n_genes)).astype(np.float32)

        observed_genomic_priors = []
        orig_forward = CrossModalTransformer.forward

        def spy_forward(self_mod, image_features, genomic_prior=None):
            observed_genomic_priors.append(genomic_prior)
            return orig_forward(self_mod, image_features, genomic_prior)

        # Restrict transformer suite to cross_modal + foundation_adapter for fast deterministic verification
        small_suite = {
            "cross_modal": CrossModalTransformer(image_dim=512, genomic_dim=n_genes),
        }

        with patch("benchmark_suite.create_transformer_suite", return_value=small_suite), \
             patch.object(CrossModalTransformer, "forward", autospec=True, side_effect=spy_forward):
            results = suite.benchmark_transformer_models(
                X_train, Y_train, X_val, Y_val, max_epochs=2
            )

        self.assertGreater(len(observed_genomic_priors), 0)
        self.assertTrue(all(gp is None for gp in observed_genomic_priors))
        self.assertIn("cross_modal", results)
        self.assertNotIn("error", results["cross_modal"])
        # All 120 genes evaluated (no 100-gene cap)
        self.assertEqual(results["cross_modal"]["n_genes_evaluated"], n_genes)

    def test_collapsed_constant_predictions_recorded_as_zero_in_benchmark_suite(self):
        import torch.nn as nn

        class ConstantAdapter(nn.Module):
            def __init__(self, n_genes):
                super().__init__()
                self.bias = nn.Parameter(torch.zeros(n_genes))

            def forward(self, x):
                # Identical output for every sample regardless of x -> var(y_pred) == 0
                return self.bias.unsqueeze(0).expand(x.size(0), -1) * 0.0 + 3.0

        suite = BenchmarkSuite(output_dir=os.path.join(self.temp_dir, "bench_const"), device="cpu", random_seed=7)
        rng = np.random.default_rng(7)
        n_genes = 115
        X_train = rng.normal(size=(6, 512)).astype(np.float32)
        Y_train = rng.normal(size=(6, n_genes)).astype(np.float32)
        X_val = rng.normal(size=(5, 512)).astype(np.float32)
        Y_val = rng.normal(size=(5, n_genes)).astype(np.float32)

        with patch("benchmark_suite.create_transformer_suite", return_value={"foundation_const": ConstantAdapter(n_genes)}):
            results = suite.benchmark_transformer_models(X_train, Y_train, X_val, Y_val, max_epochs=1)

        res = results["foundation_const"]
        self.assertEqual(res["n_genes_evaluated"], n_genes)
        self.assertEqual(res["median_pearson"], 0.0)
        self.assertEqual(res["median_spearman"], 0.0)


class TestEvalStatisticalHygieneAndFailFast(unittest.TestCase):
    """Tests for eval.py: one-sided metrics, z-scored scatter, load_expression_data, and fail-fast."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_compute_metrics_one_sided_and_constant_preds(self):
        model = MILRegressor(input_dim=16, hidden_dim=16, output_dim=3)
        evaluator = ModelEvaluator(model, torch.device("cpu"), {})

        rng = np.random.default_rng(1)
        n = 25
        y_pos = rng.normal(size=n)
        y_neg = rng.normal(size=n)
        y_const = rng.normal(size=n)
        targets = np.column_stack([y_pos, y_neg, y_const])
        preds = np.column_stack([
            y_pos + rng.normal(scale=0.1, size=n),
            -y_neg + rng.normal(scale=0.1, size=n),
            np.full(n, 4.0),  # constant prediction
        ])

        metrics = evaluator.compute_metrics(preds, targets, gene_names=["POS", "NEG", "CONST"])
        self.assertEqual(metrics["n_genes_evaluated"], 3)
        gm = {m["gene_name"]: m for m in metrics["gene_metrics"]}

        # Positive gene significant
        self.assertGreater(gm["POS"]["pearson"], 0.8)
        self.assertLess(gm["POS"]["pearson_p"], 1e-4)
        self.assertTrue(gm["POS"]["spearman_significant"])

        # Negative gene has p > 0.5 and is NOT significant
        self.assertLess(gm["NEG"]["pearson"], -0.8)
        self.assertGreater(gm["NEG"]["pearson_p"], 0.5)
        self.assertGreater(gm["NEG"]["spearman_p"], 0.5)
        self.assertFalse(gm["NEG"]["pearson_significant"])
        self.assertFalse(gm["NEG"]["spearman_significant"])

        # Constant prediction recorded honestly with 0.0, p=1.0
        self.assertEqual(gm["CONST"]["pearson"], 0.0)
        self.assertEqual(gm["CONST"]["pearson_p"], 1.0)
        self.assertEqual(gm["CONST"]["spearman"], 0.0)
        self.assertEqual(gm["CONST"]["spearman_p"], 1.0)

    def test_create_visualizations_zscores_genes_to_eliminate_simpsons_paradox(self):
        rng = np.random.default_rng(12)
        n_samples, n_genes = 20, 40
        gene_means = np.arange(n_genes, dtype=float) * 3.0  # strong between-gene offset
        noise = rng.normal(scale=0.5, size=(n_samples, n_genes))
        targets = gene_means[None, :] + noise
        # Anti-correlated within every gene, yet identical gene-level baseline means!
        preds = gene_means[None, :] - 0.5 * noise

        # Raw flattened correlation is > 0.99 (Simpson's paradox), but gene-wise z-scored is negative
        _, _, r_p, r_s = compute_zscored_overall_correlation(preds, targets)
        self.assertLess(r_p, -0.5)
        self.assertLess(r_s, -0.5)

        model = MILRegressor(input_dim=16, hidden_dim=16, output_dim=n_genes)
        evaluator = ModelEvaluator(model, torch.device("cpu"), {})
        metrics = evaluator.compute_metrics(preds, targets)
        viz_stats = evaluator.create_visualizations(
            {"predictions": preds, "targets": targets},
            metrics,
            self.temp_dir,
        )
        self.assertLess(viz_stats["overall_pearson"], -0.5)
        self.assertTrue(os.path.exists(os.path.join(self.temp_dir, "figures", "overall_correlation.png")))

    def test_eval_main_fails_fast_when_expression_missing_and_loads_tpm_unstranded(self):
        # Create minimal checkpoint
        n_genes = 2
        ckpt_path = os.path.join(self.temp_dir, "model.pt")
        model = MILRegressor(input_dim=8, hidden_dim=8, output_dim=n_genes)
        config = {
            "data": {
                "features_dir": os.path.join(self.temp_dir, "features"),
                "expression_dir": os.path.join(self.temp_dir, "expr"),
            },
            "training": {"model": {"fdim": 8, "hidden": 8, "out_dim": n_genes}},
        }
        torch.save({"model_state_dict": model.state_dict(), "config": config}, ckpt_path)

        # Create slide features for 3 patients
        os.makedirs(config["data"]["features_dir"], exist_ok=True)
        np.save(os.path.join(config["data"]["features_dir"], "slide_features.npy"), np.ones((3, 8), dtype=np.float32))
        pd.DataFrame({"slide_id": ["S1", "S2", "S3"]}).to_csv(
            os.path.join(config["data"]["features_dir"], "slide_features_metadata.csv"), index=False
        )

        paired_csv = os.path.join(self.temp_dir, "paired.csv")
        pd.DataFrame({
            "patient_barcode": ["TCGA-AA-0001", "TCGA-AA-0002", "TCGA-AA-0003"],
            "slide_id": ["S1", "S2", "S3"],
            "rna_filename": ["p1.tsv", "p2.tsv", "p3.tsv"],
        }).to_csv(paired_csv, index=False)

        out_missing = os.path.join(self.temp_dir, "out_missing")
        # Missing expression files -> MUST fail fast (exit code 1), no np.zeros fallback!
        with patch.object(
            sys, "argv",
            ["eval.py", "--checkpoint", ckpt_path, "--paired-csv", paired_csv, "--out", out_missing, "--device", "cpu"],
        ):
            rc = eval_main()
        self.assertEqual(rc, 1)
        self.assertFalse(os.path.exists(os.path.join(out_missing, "predictions.json")))

        # Create authentic GENCODE v36 STAR TSVs with N_* header rows and tpm_unstranded distinct from unstranded
        os.makedirs(config["data"]["expression_dir"], exist_ok=True)
        expected_tpms = {
            "p1.tsv": [3.0, 15.0],
            "p2.tsv": [7.0, 31.0],
            "p3.tsv": [63.0, 1.0],
        }
        for fname, (t1, t2) in expected_tpms.items():
            tsv_path = os.path.join(config["data"]["expression_dir"], fname)
            with open(tsv_path, "w") as f:
                f.write("# gene-model: GENCODE v36\n")
                f.write("gene_id\tgene_name\tgene_type\tunstranded\tstranded_first\tstranded_second\ttpm_unstranded\tfpkm_unstranded\tfpkm_uq_unstranded\n")
                f.write("N_unmapped\t\t\t1000\t500\t500\t\t\t\n")
                f.write("N_multimapping\t\t\t200\t100\t100\t\t\t\n")
                f.write(f"ENSG00000000001.1\tTP53\tprotein_coding\t9999\t4000\t5999\t{t1}\t1.0\t1.0\n")
                f.write(f"ENSG00000000002.1\tCD8A\tprotein_coding\t8888\t4000\t4888\t{t2}\t2.0\t2.0\n")

        out_ok = os.path.join(self.temp_dir, "out_ok")
        with patch.object(
            sys, "argv",
            ["eval.py", "--checkpoint", ckpt_path, "--paired-csv", paired_csv, "--out", out_ok, "--device", "cpu"],
        ):
            rc_ok = eval_main()
        self.assertEqual(rc_ok, 0)
        with open(os.path.join(out_ok, "predictions.json")) as f:
            pred_payload = json.load(f)
        targets_loaded = np.asarray(pred_payload["targets"], dtype=float)
        # Verify targets match log2(tpm_unstranded + 1), NOT unstranded (log2(9999+1) ~ 13.28)!
        expected_log2 = np.log2(np.array([[3.0, 15.0], [7.0, 31.0], [63.0, 1.0]]) + 1.0)
        np.testing.assert_allclose(targets_loaded, expected_log2, atol=1e-5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
