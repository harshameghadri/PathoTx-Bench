#!/usr/bin/env python3
"""
Deterministic unit tests covering all core ML, statistical, spatial graph,
QC warning, and data/training hygiene audit fixes.
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from src import eval as eval_mod
from src import hypothesis_test
from src import train_mil
from src import benchmark_suite as benchmark_suite_mod
from src.benchmark_suite import BenchmarkSuite
from src.dataset import MILDataset, PatchDataset
from src.extract_features import TileDataset
from src.models.spatial_graph_models import (
    EdgeAwareSpatialTransformer,
    KNNGraphBuilder,
    PatchGCNRegressor,
)
from src.tile_wsi import WSITiler
from src.utils import (
    apply_fdr_correction,
    benjamini_hochberg_correction,
    compute_correlation_metrics,
    get_tcga_barcode,
)
import scripts.run_full_cohort_training as fct


# ---------------------------------------------------------------------------
# 1. Spatial Graph Models: FP16 .half(), tiny bags, coord_scale, docstrings
# ---------------------------------------------------------------------------

def test_knn_graph_builder_half_fp16_no_overflow_and_tiny_bags():
    # Pure .half() coords where pairwise diff**2 exceeds FP16 max (65504)
    coords_half = torch.tensor(
        [[0.0, 0.0], [512.0, 512.0], [60000.0, 40000.0]],
        dtype=torch.float16,
    )
    ei, ew, rc = KNNGraphBuilder.build_knn_graph(coords_half, k=8)
    assert ew.dtype == torch.float16
    assert rc.dtype == torch.float16
    assert torch.isfinite(ew).all()
    assert torch.isfinite(rc).all()
    # N=3, k=8 dynamically caps k_eff=2 -> 3 * 2 = 6 edges
    assert ei.shape == (2, 6)

    # Tiny bag N=1 self-loop fallback in both float16 and float32
    for dtype in (torch.float16, torch.float32):
        ei_1, ew_1, rc_1 = KNNGraphBuilder.build_knn_graph(
            torch.tensor([[10.0, 20.0]], dtype=dtype), k=8
        )
        assert ei_1.tolist() == [[0], [0]]
        assert ew_1.dtype == dtype
        assert rc_1.dtype == dtype
        assert torch.allclose(ew_1, torch.ones((1, 1), dtype=dtype))
        assert torch.allclose(rc_1, torch.zeros((1, 2), dtype=dtype))

    # Full PatchGCNRegressor in pure .half() on N=1, N=3 scaled bags, and coords=None
    torch.manual_seed(42)
    gcn = PatchGCNRegressor(input_dim=16, hidden_dim=16, n_genes=4, n_layers=2, k_neighbors=8, coord_scale=1.0).half().eval()
    with torch.no_grad():
        p1, a1 = gcn(torch.randn(1, 16, dtype=torch.float16), coords=torch.tensor([[100.0, 200.0]], dtype=torch.float16) / 512.0, return_attention=True)
        p3, a3 = gcn(torch.randn(3, 16, dtype=torch.float16), coords=coords_half / 512.0, return_attention=True)
        p_none, a_none = gcn(torch.randn(3, 16, dtype=torch.float16), coords=None, return_attention=True)
    assert p1.shape == (1, 4) and torch.isfinite(p1).all()
    assert p3.shape == (1, 4) and torch.isfinite(p3).all()
    assert p_none.shape == (1, 4) and torch.isfinite(p_none).all()
    assert torch.allclose(a1.float().sum(), torch.tensor(1.0), atol=1e-2)
    assert torch.allclose(a3.float().sum(), torch.tensor(1.0), atol=1e-2)
    assert torch.allclose(a_none.float().sum(), torch.tensor(1.0), atol=1e-2)


def test_patch_gcn_coord_scale_and_edge_aware_transformer_docstrings():
    gcn_default = PatchGCNRegressor(input_dim=8, hidden_dim=16, n_genes=3)
    assert gcn_default.coord_scale == 512.0

    gcn_custom = PatchGCNRegressor(input_dim=8, hidden_dim=16, n_genes=3, coord_scale=256.0)
    assert gcn_custom.coord_scale == 256.0
    # Verify coord_scale does not alter state_dict schema (backward compatible with checkpoints)
    gcn_default.load_state_dict(gcn_custom.state_dict(), strict=True)

    captured_coords = []
    orig_build = KNNGraphBuilder.build_knn_graph

    def spy_build(coords, k=8, slide_ids=None):
        captured_coords.append(coords.detach().clone())
        return orig_build(coords, k=k, slide_ids=slide_ids)

    with patch.object(KNNGraphBuilder, "build_knn_graph", side_effect=spy_build):
        gcn_custom(torch.randn(4, 8))
    assert float(captured_coords[0].max()) == pytest.approx(256.0)

    # EdgeAwareSpatialTransformer docstring accurately describes geometric bias isolation + semantic cross-slide attention
    cls_doc = (EdgeAwareSpatialTransformer.__doc__ or "").lower()
    fwd_doc = (EdgeAwareSpatialTransformer.forward.__doc__ or "").lower()
    assert "geometric" in cls_doc and "semantic" in cls_doc
    assert "geometric" in fwd_doc and "semantic" in fwd_doc


# ---------------------------------------------------------------------------
# 2. MILTrainer checkpoint_dir isolation & BenchmarkSuite & CLI train_patients
# ---------------------------------------------------------------------------

def test_mil_trainer_and_benchmark_suite_checkpoint_isolation(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    model = train_mil.MILRegressor(input_dim=8, hidden_dim=16, output_dim=2)

    out_dir = tmp_path / "exp_run"
    trainer = train_mil.MILTrainer(
        model=model,
        config={"training": {"optimization": {"lr": 1e-3}}},
        device=torch.device("cpu"),
        run_id="isolated",
        output_dir=str(out_dir),
    )
    assert Path(trainer.checkpoint_dir) == out_dir / "checkpoints"
    trainer.save_checkpoint(epoch=0, val_loss=1.0, is_best=True)
    assert (out_dir / "checkpoints" / "isolated_best.pt").is_file()
    assert not (tmp_path / "results" / "checkpoints").exists()

    # Explicit checkpoint_dir overrides output_dir
    explicit_ckpt = tmp_path / "custom_ckpts"
    trainer2 = train_mil.MILTrainer(
        model=model,
        config={},
        device=torch.device("cpu"),
        run_id="explicit",
        checkpoint_dir=str(explicit_ckpt),
        output_dir=str(out_dir),
    )
    assert Path(trainer2.checkpoint_dir) == explicit_ckpt

    # BenchmarkSuite passes output_dir/checkpoints into MILTrainer (no CWD results/checkpoints)
    suite = BenchmarkSuite(output_dir=str(tmp_path / "bench_out"), device="cpu", random_seed=7)
    train_ds = [{"features": torch.randn(3, 512), "expression": torch.randn(4)} for _ in range(4)]
    val_ds = [{"features": torch.randn(3, 512), "expression": torch.randn(4)} for _ in range(2)]

    def _collate(batch):
        return {
            "features": [b["features"] for b in batch],
            "expression": torch.stack([b["expression"] for b in batch]),
        }

    loader_tr = torch.utils.data.DataLoader(train_ds, batch_size=2, collate_fn=_collate)
    loader_va = torch.utils.data.DataLoader(val_ds, batch_size=2, collate_fn=_collate)

    captured_ckpt_dirs = []
    suite_trainer_cls = benchmark_suite_mod.MILTrainer
    orig_trainer_init = suite_trainer_cls.__init__

    def spy_init(self, *args, **kwargs):
        orig_trainer_init(self, *args, **kwargs)
        captured_ckpt_dirs.append(self.checkpoint_dir)

    with patch.object(suite_trainer_cls, "__init__", spy_init):
        suite.benchmark_traditional_mil(loader_tr, loader_va, n_genes=4, max_epochs=1)

    assert len(captured_ckpt_dirs) == 3
    assert all(Path(d) == tmp_path / "bench_out" / "checkpoints" for d in captured_ckpt_dirs)
    assert (tmp_path / "bench_out" / "checkpoints" / "benchmark_mil_small_best.pt").is_file()
    assert not (tmp_path / "results" / "checkpoints").exists()


def test_train_mil_cli_passes_train_patients_zero_leakage(tmp_path, monkeypatch):
    splits_dir = tmp_path / "splits"
    data_dir = tmp_path / "data"
    expr_dir = data_dir / "expression"
    feat_dir = data_dir / "features"
    splits_dir.mkdir(parents=True)
    expr_dir.mkdir(parents=True)
    feat_dir.mkdir(parents=True)

    train_pts = ["TCGA-AA-0001", "TCGA-AA-0002", "TCGA-AA-0003"]
    val_pts = ["TCGA-AA-0004"]
    (splits_dir / "train_patients.json").write_text(json.dumps(train_pts))
    (splits_dir / "val_patients.json").write_text(json.dumps(val_pts))
    (splits_dir / "test_patients.json").write_text(json.dumps(["TCGA-AA-0005"]))

    def _write_tsv(fname, val_train_gene, val_leak_gene):
        lines = [
            "gene_id\tgene_name\tgene_type\ttpm_unstranded",
            f"G_TRAIN\tG_TRAIN\tprotein_coding\t{val_train_gene}",
            f"G_LEAK\tG_LEAK\tprotein_coding\t{val_leak_gene}",
        ]
        (expr_dir / fname).write_text("\n".join(lines) + "\n")

    _write_tsv("p1.tsv", 0.0, 1.0)
    _write_tsv("p2.tsv", 10.0, 1.1)
    _write_tsv("p3.tsv", 20.0, 1.2)
    _write_tsv("p4.tsv", 5.0, 1.0)
    _write_tsv("p5.tsv", 5.0, 100000.0)  # Huge variance in test only

    all_pts = train_pts + val_pts + ["TCGA-AA-0005"]
    pd.DataFrame({
        "standard_barcode": all_pts,
        "slide_id": [f"s{i}" for i in range(1, 6)],
        "rna_filename": [f"p{i}.tsv" for i in range(1, 6)],
    }).to_csv(data_dir / "paired_samples.csv", index=False)

    np.save(feat_dir / "slide_features.npy", np.ones((5, 8), dtype=np.float32))
    pd.DataFrame({"slide_id": [f"s{i}" for i in range(1, 6)]}).to_csv(
        feat_dir / "slide_features_metadata.csv", index=False
    )

    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(
        json.dumps({
            "expression": {"expr_dir": str(expr_dir), "transform": "log2_tpm_plus1", "filter_top_genes": 1},
            "data": {"features_dir": str(feat_dir)},
            "training": {"seed": 42, "model": {"fdim": 8, "hidden": 16, "out_dim": 1}},
        })
    )

    captured_expr_genes = []
    orig_create_loaders = train_mil.create_data_loaders

    def spy_create_loaders(*args, **kwargs):
        captured_expr_genes.extend(list(kwargs["expression_data"].index))
        return orig_create_loaders(*args, **kwargs)

    monkeypatch.chdir(tmp_path)
    with patch.object(train_mil, "create_data_loaders", side_effect=spy_create_loaders), \
         patch.object(
             sys,
             "argv",
             [
                 "train_mil.py",
                 "--config", str(cfg_path),
                 "--device", "cpu",
                 "--split-dir", str(splits_dir),
                 "--run-id", "cli_leak_check",
                 "--dry-run",
             ],
         ):
        rc = train_mil.main()

    assert rc == 0
    assert captured_expr_genes == ["G_TRAIN"]


# ---------------------------------------------------------------------------
# 3. utils.py: one-sided metrics, empty BH guard, opaque IDs
# ---------------------------------------------------------------------------

def test_utils_one_sided_metrics_empty_fdr_guard_and_opaque_ids():
    # Positive correlation
    pos = compute_correlation_metrics([1.0, 2.0, 3.0, 4.0, 5.0], [1.1, 2.0, 2.9, 4.1, 5.0])
    assert pos["pearson"] > 0.99
    assert pos["pearson_p"] < 0.01
    assert pos["spearman_p"] < 0.01

    # Negative correlation: preserves negative r, one-sided p > 0.5 (never significant)
    neg = compute_correlation_metrics([1.0, 2.0, 3.0, 4.0, 5.0], [5.0, 4.0, 3.0, 2.0, 1.0])
    assert neg["pearson"] < -0.99
    assert neg["pearson_p"] > 0.5
    assert neg["spearman_p"] > 0.5

    # Constant prediction OR constant target: recorded as 0.0, p=1.0
    const_pred = compute_correlation_metrics([1.0, 2.0, 3.0, 4.0], [5.0, 5.0, 5.0, 5.0])
    assert const_pred == {"pearson": 0.0, "pearson_p": 1.0, "spearman": 0.0, "spearman_p": 1.0, "n_samples": 4}
    const_tgt = compute_correlation_metrics([2.0, 2.0, 2.0, 2.0], [1.0, 2.0, 3.0, 4.0])
    assert const_tgt == {"pearson": 0.0, "pearson_p": 1.0, "spearman": 0.0, "spearman_p": 1.0, "n_samples": 4}

    # Empty BH-FDR guard
    rejected, q_vals = apply_fdr_correction([])
    assert len(rejected) == 0 and rejected.dtype == bool
    assert len(q_vals) == 0 and q_vals.dtype == float
    assert len(benjamini_hochberg_correction([])) == 0

    # Non-empty BH-FDR check
    rej, qv = apply_fdr_correction([0.001, 0.9, 0.04], alpha=0.05)
    assert list(rej) == [True, False, False]
    assert qv[0] < 0.01 and qv[1] == pytest.approx(0.9)

    # Opaque IDs vs backward-compatible TCGA-only mode
    assert get_tcga_barcode("CPTAC-C3L-001") is None
    assert get_tcga_barcode("CPTAC-C3L-001", allow_opaque_ids=True) == "CPTAC-C3L-001"
    assert get_tcga_barcode("GTEX-1117F", allow_opaque_ids=True) == "GTEX-1117F"
    assert get_tcga_barcode("HOSP_0042", allow_opaque_ids=True) == "HOSP_0042"
    assert get_tcga_barcode("TCGA-A6-2671-01A", allow_opaque_ids=True) == "TCGA-A6-2671"
    assert get_tcga_barcode("", allow_opaque_ids=True) is None
    assert get_tcga_barcode(None, allow_opaque_ids=True) is None


# ---------------------------------------------------------------------------
# 4. eval.py: split filtering, gene symbols, constant targets, one-sided FDR
# ---------------------------------------------------------------------------

def test_eval_split_filtering_gene_symbols_and_constant_targets(tmp_path):
    model = train_mil.MILRegressor(input_dim=8, hidden_dim=8, output_dim=3)
    evaluator = eval_mod.ModelEvaluator(model, torch.device("cpu"), {})

    rng = np.random.default_rng(7)
    n = 15
    y_pos = rng.normal(size=n)
    targets = np.column_stack([y_pos, rng.normal(size=n), np.full(n, 3.0)])  # col 2 constant target
    preds = np.column_stack([y_pos + 0.05 * rng.normal(size=n), np.full(n, 1.0), rng.normal(size=n)])

    metrics = evaluator.compute_metrics(preds, targets, gene_names=["TP53", "CONST_PRED", "CONST_TGT"])
    assert metrics["n_genes_evaluated"] == 3
    by_name = {g["gene_name"]: g for g in metrics["gene_metrics"]}
    assert by_name["CONST_TGT"]["pearson"] == 0.0 and by_name["CONST_TGT"]["pearson_p"] == 1.0
    assert by_name["CONST_PRED"]["pearson"] == 0.0 and by_name["CONST_PRED"]["pearson_p"] == 1.0
    assert "pearson_q" in by_name["TP53"] and "spearman_q" in by_name["TP53"]

    # End-to-end eval.main() split filtering (split column) + real gene symbols from STAR TSVs
    ckpt_path = tmp_path / "m.pt"
    m2 = train_mil.MILRegressor(input_dim=8, hidden_dim=8, output_dim=2)
    expr_dir = tmp_path / "expr"
    feat_dir = tmp_path / "feats"
    expr_dir.mkdir()
    feat_dir.mkdir()
    cfg = {
        "data": {"features_dir": str(feat_dir), "expression_dir": str(expr_dir)},
        "training": {"model": {"fdim": 8, "hidden": 8, "out_dim": 2}},
    }
    torch.save({"model_state_dict": m2.state_dict(), "config": cfg}, ckpt_path)

    np.save(feat_dir / "slide_features.npy", np.ones((4, 8), dtype=np.float32))
    pd.DataFrame({"slide_id": ["S1", "S2", "S3", "S4"]}).to_csv(
        feat_dir / "slide_features_metadata.csv", index=False
    )

    for fname, vals in [("p1.tsv", [2.0, 4.0]), ("p2.tsv", [3.0, 5.0]), ("p3.tsv", [6.0, 8.0]), ("p4.tsv", [10.0, 1.0])]:
        (expr_dir / fname).write_text(
            "gene_id\tgene_name\tgene_type\ttpm_unstranded\n"
            f"ENSG00000000001.1\tTP53\tprotein_coding\t{vals[0]}\n"
            f"ENSG00000000002.1\tCD8A\tprotein_coding\t{vals[1]}\n"
        )

    paired_csv = tmp_path / "paired.csv"
    pd.DataFrame({
        "patient_barcode": ["TCGA-AA-0001", "TCGA-AA-0002", "TCGA-AA-0003", "TCGA-AA-0004"],
        "slide_id": ["S1", "S2", "S3", "S4"],
        "rna_filename": ["p1.tsv", "p2.tsv", "p3.tsv", "p4.tsv"],
        "split": ["train", "test", "test", "test"],
    }).to_csv(paired_csv, index=False)

    out_eval = tmp_path / "out_eval"
    with patch.object(
        sys, "argv",
        ["eval.py", "--checkpoint", str(ckpt_path), "--paired-csv", str(paired_csv), "--out", str(out_eval), "--split", "test", "--device", "cpu"],
    ):
        rc = eval_mod.main()
    assert rc == 0

    pred_json = json.loads((out_eval / "predictions.json").read_text())
    assert sorted(pred_json["barcodes"]) == ["TCGA-AA-0002", "TCGA-AA-0003", "TCGA-AA-0004"]
    assert pred_json["gene_names"] == ["TP53", "CD8A"]

    metrics_json = json.loads((out_eval / "metrics.json").read_text())
    assert [g["gene_name"] for g in metrics_json["gene_metrics"]] == ["TP53", "CD8A"]

    # Also verify --split-dir filters strictly to <split>_patients.json even without a split column
    split_dir = tmp_path / "splits_json"
    split_dir.mkdir()
    (split_dir / "test_patients.json").write_text(json.dumps(["TCGA-AA-0002", "TCGA-AA-0003"]))
    paired_no_split = tmp_path / "paired_no_split.csv"
    pd.DataFrame({
        "patient_barcode": ["TCGA-AA-0001", "TCGA-AA-0002", "TCGA-AA-0003", "TCGA-AA-0004"],
        "slide_id": ["S1", "S2", "S3", "S4"],
        "rna_filename": ["p1.tsv", "p2.tsv", "p3.tsv", "p4.tsv"],
    }).to_csv(paired_no_split, index=False)
    out_eval_dir = tmp_path / "out_eval_split_dir"
    with patch.object(
        sys, "argv",
        [
            "eval.py",
            "--checkpoint", str(ckpt_path),
            "--paired-csv", str(paired_no_split),
            "--out", str(out_eval_dir),
            "--split", "test",
            "--split-dir", str(split_dir),
            "--device", "cpu",
        ],
    ):
        rc_sd = eval_mod.main()
    assert rc_sd == 0
    pred_sd = json.loads((out_eval_dir / "predictions.json").read_text())
    assert sorted(pred_sd["barcodes"]) == ["TCGA-AA-0002", "TCGA-AA-0003"]


# ---------------------------------------------------------------------------
# 5. hypothesis_test.py: 6-domain BH-FDR composite_q_value & mannwhitney_z
# ---------------------------------------------------------------------------

def test_hypothesis_test_6_domain_fdr_mannwhitney_z_and_docstrings(tmp_path):
    assert "full_cohort_v3" in (hypothesis_test.__doc__ or "")
    assert "full_cohort_v2" not in (hypothesis_test.__doc__ or "")

    rng = np.random.default_rng(2026)
    n_patients = 40
    domain_genes = [
        "CD8A", "CD3D", "CD3E", "PTPRC", "CD68", "CD163", "IGKC",  # A
        "MKI67", "PCNA", "TOP2A",  # B
        "COL1A1", "ACTA2", "FAP", "VIM",  # C
        "VEGFA", "CD34", "PECAM1",  # D
        "TP53", "BAX", "BCL2",  # E
        "PDCD1", "CTLA4", "CD274",  # Checkpoint
    ]
    bg_genes = [f"BG_{i}" for i in range(40)]
    all_gene_names = domain_genes + bg_genes
    all_gene_ids = [f"ENSG{i:011d}.1" for i in range(len(all_gene_names))]

    targets = rng.normal(size=(n_patients, len(all_gene_names)))
    preds = rng.normal(size=(n_patients, len(all_gene_names)))

    # Strong positive signal for A, C, D, Checkpoint; noise for B and E
    latent = rng.normal(size=n_patients)
    for idx, sym in enumerate(all_gene_names):
        if sym in {"CD8A", "CD3D", "CD3E", "PTPRC", "CD68", "CD163", "IGKC", "COL1A1", "ACTA2", "FAP", "VIM", "VEGFA", "CD34", "PECAM1", "PDCD1", "CTLA4", "CD274"}:
            targets[:, idx] = latent + rng.normal(scale=0.2, size=n_patients)
            preds[:, idx] = latent + rng.normal(scale=0.2, size=n_patients)

    np.savez(
        tmp_path / "test_predictions.npz",
        targets=targets.astype(np.float32),
        patients=np.array([f"TCGA-AA-{i:04d}" for i in range(n_patients)]),
        slide_stems=np.array([f"TCGA-AA-{i:04d}" for i in range(n_patients)]),
        genes=np.array(all_gene_ids),
        gene_names=np.array(all_gene_names),
        edge_aware_transformer_preds=preds.astype(np.float32),
    )

    tester = hypothesis_test.HypothesisTester(str(tmp_path), model_name="edge_aware_transformer")
    all_res = tester.test_all_hypotheses()
    assert set(all_res.keys()) == {"A", "B", "C", "D", "E", "Checkpoint"}

    # Verify composite_q_value matches exact 6-domain BH adjustment
    p_vec = np.array([all_res[k]["composite_p_value"] for k in ["A", "B", "C", "D", "E", "Checkpoint"]])
    q_expected = hypothesis_test.compute_bh_q_values(p_vec)
    for k, q_exp in zip(["A", "B", "C", "D", "E", "Checkpoint"], q_expected):
        assert all_res[k]["composite_q_value"] == pytest.approx(float(q_exp), rel=1e-6)

    # Verify a borderline domain (single p=0.025 among 6 domains) gets BH-adjusted q >= 0.05 -> overall_significant=False
    with patch.object(
        tester,
        "test_gene_set_hypothesis",
        side_effect=lambda k: {
            "hypothesis_name": k,
            "hypothesis_description": k,
            "median_pearson": 0.30,
            "median_spearman": 0.30,
            "composite_p_value": 0.025 if k == "E" else 0.80,
            "overall_p_value": 0.025 if k == "E" else 0.80,
            "overall_significant": (k == "E"),
        },
    ):
        fdr_res = tester.test_all_hypotheses()
    assert fdr_res["E"]["composite_q_value"] == pytest.approx(0.15, rel=1e-6)
    assert fdr_res["E"]["overall_significant"] is False

    # Hallmark enrichment returns mannwhitney_z, nes alias, and explicit non-MSigDB-GSEA method string
    df_hm = tester.compute_hallmark_enrichment()
    assert "mannwhitney_z" in df_hm.columns
    assert "nes" in df_hm.columns
    assert "method" in df_hm.columns
    assert (df_hm["method"] == "curated_subset_mannwhitney_z_not_msigdb_gsea").all()
    np.testing.assert_allclose(df_hm["mannwhitney_z"].values, df_hm["nes"].values)

    # CLI writes hypothesis_summary.json containing 6-domain composite_q_value & method tag
    out_hyp = tmp_path / "hyp_out"
    with patch.object(
        sys, "argv",
        ["hypothesis_test.py", "--eval-dir", str(tmp_path), "--hypothesis", "all", "--out", str(out_hyp)],
    ):
        rc = hypothesis_test.main()
    assert rc == 0
    summary = json.loads((out_hyp / "hypothesis_summary.json").read_text())
    assert set(summary["domain_validation_summary"].keys()) == {"A", "B", "C", "D", "E", "Checkpoint"}
    for k in summary["domain_validation_summary"]:
        assert "composite_q_value" in summary["domain_validation_summary"][k]
    assert summary["hallmark_enrichment"][0]["method"] == "curated_subset_mannwhitney_z_not_msigdb_gsea"
    assert "mannwhitney_z" in summary["hallmark_enrichment"][0]


# ---------------------------------------------------------------------------
# 6. dataset.py & extract_features.py fail-fast on missing/corrupt files
# ---------------------------------------------------------------------------

def test_dataset_and_tile_dataset_fail_fast_no_silent_zeros(tmp_path):
    feat_dir = tmp_path / "feats"
    feat_dir.mkdir()
    np.save(feat_dir / "features.npy", np.ones((2, 16), dtype=np.float32))
    pd.DataFrame({"slide_id": ["s_ok", "s_ok"]}).to_csv(feat_dir / "features_metadata.csv", index=False)

    paired_df = pd.DataFrame({
        "standard_barcode": ["P1", "P2"],
        "slide_id": ["s_ok", "s_missing"],
    })
    expr_df = pd.DataFrame({"P1": [1.0, 2.0], "P2": [3.0, 4.0]}, index=["G1", "G2"])

    ds = MILDataset(paired_df, str(feat_dir), expr_df, patches_per_slide=4)
    assert ds[0]["features"].shape == (2, 16)
    with pytest.raises(FileNotFoundError):
        _ = ds[1]

    # Missing expression column at __getitem__ time raises ValueError
    ds.expression_data = ds.expression_data.drop(columns=["P1"])
    with pytest.raises(ValueError, match="Expression data missing"):
        _ = ds[0]

    # PatchDataset and TileDataset fail fast on missing and corrupt image files
    corrupt_img = tmp_path / "corrupt.png"
    corrupt_img.write_bytes(b"not-a-valid-png")

    pds_missing = PatchDataset([str(tmp_path / "missing.png")])
    with pytest.raises(FileNotFoundError):
        _ = pds_missing[0]

    pds_corrupt = PatchDataset([str(corrupt_img)])
    with pytest.raises(ValueError):
        _ = pds_corrupt[0]

    tds_missing = TileDataset([str(tmp_path / "missing.png")])
    with pytest.raises(FileNotFoundError):
        _ = tds_missing[0]

    tds_corrupt = TileDataset([str(corrupt_img)])
    with pytest.raises(ValueError):
        _ = tds_corrupt[0]


# ---------------------------------------------------------------------------
# 7. tile_wsi.py: zero skimage FutureWarnings
# ---------------------------------------------------------------------------

def test_tile_wsi_extract_tissue_mask_zero_future_warnings(tmp_path):
    arr = np.full((512, 512, 3), 255, dtype=np.uint8)
    rng = np.random.default_rng(12)
    arr[128:384, 128:384] = rng.integers(30, 140, size=(256, 256, 3), dtype=np.uint8)
    img_path = tmp_path / "slide.png"
    Image.fromarray(arr).save(img_path)

    tiler = WSITiler(tile_size=128, step=128, stain_normalization=False)
    slide = tiler.open_slide(str(img_path))
    assert slide is not None

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        mask, thumb = tiler.extract_tissue_mask(slide)

    future_warns = [w for w in caught if issubclass(w.category, FutureWarning)]
    assert future_warns == []
    assert mask is not None and mask.dtype == bool and np.any(mask)
    assert thumb is not None


# ---------------------------------------------------------------------------
# 8. run_full_cohort_training.py: rng reset, NaN audit cleanup, backbone infer
# ---------------------------------------------------------------------------

def test_run_full_cohort_training_rng_reset_nan_audit_and_backbone_infer(tmp_path):
    # Check RNG reset inside deep model training loop source and runtime determinism
    script_text = (REPO_ROOT / "scripts" / "run_full_cohort_training.py").read_text()
    assert "train_dataset.rng = np.random.default_rng(args.seed)" in script_text

    # SlideFeatureDataset determinism after resetting train_dataset.rng
    h5_a = tmp_path / "TCGA-AA-0001-01A-01-TS1.h5"
    h5_b = tmp_path / "TCGA-AA-0002-01A-01-BS1.h5"
    h5_c = tmp_path / "TCGA-AA-0003-01A-01-DX1.h5"
    with h5py.File(h5_a, "w") as hf:
        hf.create_dataset("features", data=np.arange(20 * 4, dtype=np.float32).reshape(20, 4))
        hf.attrs["backbone"] = "owkin/phikon"
        hf.attrs["objective_power"] = float("nan")
        hf.attrs["mpp_x"] = float("nan")
    with h5py.File(h5_b, "w") as hf:
        hf.create_dataset("features", data=np.ones((6, 4), dtype=np.float32))
        hf.attrs["backbone"] = "owkin/phikon"
        hf.attrs["objective_power"] = "nan"
        hf.attrs["mpp_x"] = 0.25
    with h5py.File(h5_c, "w") as hf:
        hf.create_dataset("features", data=np.ones((6, 4), dtype=np.float32))
        hf.attrs["objective_power"] = 40.0
        hf.attrs["mpp_x"] = 0.50

    records = [
        {"patient_barcode": "TCGA-AA-0001", "h5_paths": [str(h5_a)], "slide_stems": [h5_a.stem]},
        {"patient_barcode": "TCGA-AA-0002", "h5_paths": [str(h5_b)], "slide_stems": [h5_b.stem]},
        {"patient_barcode": "TCGA-AA-0003", "h5_paths": [str(h5_c)], "slide_stems": [h5_c.stem]},
    ]
    expr_df = pd.DataFrame(
        {"TCGA-AA-0001": [1.0, 2.0], "TCGA-AA-0002": [2.0, 3.0], "TCGA-AA-0003": [3.0, 4.0]},
        index=["G1", "G2"],
    )
    ds = fct.SlideFeatureDataset(records, expr_df, max_patches=5, is_train=True, seed=42)
    draw_1 = ds[0][0].clone()
    ds.rng = np.random.default_rng(42)
    draw_2 = ds[0][0].clone()
    assert torch.equal(draw_1, draw_2)

    # compute_slide_modality_audit drops "nan"/NaN cleanly and normalizes numeric objective_power
    audit = fct.compute_slide_modality_audit(records)
    assert "nan" not in audit["magnification_counts"]
    assert "NaN" not in audit["magnification_counts"]
    assert audit["magnification_counts"] == {"40x": 1}
    assert audit["mpp_summary"]["n_slides_with_mpp"] == 2

    # infer_backbone_label reads .h5 attrs instead of hardcoding ResNet-50
    assert fct.infer_backbone_label(records, 768) == "owkin/phikon (768D)"
    assert fct.infer_backbone_label([records[2]], 2048) == "ResNet-50 (2048D)"
