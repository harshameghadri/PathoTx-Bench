#!/usr/bin/env python3
"""
Unit tests for Wave 2 training, Phikon benchmark, biology/heatmap,
figure generation, and Marimo explorer pipelines.
"""

import json
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest
import torch
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

import scripts.generate_whitepaper_figures as gwf
import scripts.run_cohort_biology_and_heatmaps as bio
import scripts.run_full_cohort_training as fct
import scripts.run_phikon_benchmark as phikon_bench
from src.models.loss_functions import HybridMSEPearsonLoss
from src.models.spatial_graph_models import EdgeAwareSpatialTransformer, PatchGCNRegressor
from src.models.transformer_models import FoundationModelAdapter
from src.train_mil import MILRegressor


def _make_h5_bag(path: Path, feats: np.ndarray, coords: np.ndarray, attrs: dict = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as hf:
        hf.create_dataset("features", data=feats.astype(np.float32))
        hf.create_dataset("coordinates", data=coords.astype(np.float32))
        if attrs:
            for k, v in attrs.items():
                hf.attrs[k] = v


def test_compute_patch_normalization_stats_exact_and_differs_from_slide_mean(tmp_path: Path):
    rng = np.random.default_rng(7)
    # Construct bags with strongly varying patch counts and intra-slide spread
    bag_a = rng.normal(loc=2.0, scale=4.0, size=(30, 8)).astype(np.float32)
    bag_b = rng.normal(loc=-1.0, scale=0.2, size=(3, 8)).astype(np.float32)
    bag_c = rng.normal(loc=0.5, scale=2.5, size=(12, 8)).astype(np.float32)

    p_a = tmp_path / "TCGA-AA-0001-01A-01-TS1.h5"
    p_b = tmp_path / "TCGA-AA-0001-01A-01-BS1.h5"
    p_c = tmp_path / "TCGA-A6-0002-01A-01-TS1.h5"
    _make_h5_bag(p_a, bag_a, np.zeros((len(bag_a), 2), dtype=np.float32))
    _make_h5_bag(p_b, bag_b, np.zeros((len(bag_b), 2), dtype=np.float32))
    _make_h5_bag(p_c, bag_c, np.zeros((len(bag_c), 2), dtype=np.float32))

    records = [
        {"patient_barcode": "TCGA-AA-0001", "h5_paths": [str(p_a), str(p_b)]},
        {"patient_barcode": "TCGA-A6-0002", "h5_paths": [str(p_c)]},
    ]

    feat_mean, feat_std = fct.compute_patch_normalization_stats(records)
    concat = np.concatenate([bag_a, bag_b, bag_c], axis=0).astype(np.float64)
    expected_mean = concat.mean(axis=0).astype(np.float32)
    expected_std = np.clip(concat.std(axis=0), 1e-6, None).astype(np.float32)

    np.testing.assert_allclose(feat_mean, expected_mean, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(feat_std, expected_std, rtol=1e-5, atol=1e-5)

    # Slide-mean std ignores intra-bag patch variance and severely underestimates patch std
    slide_means = np.stack(
        [
            np.concatenate([bag_a, bag_b], axis=0).mean(axis=0),
            bag_c.mean(axis=0),
        ],
        axis=0,
    )
    slide_mean_std = slide_means.std(axis=0)
    assert np.all(feat_std > slide_mean_std * 1.2)


def test_evaluate_model_predictions_one_sided_bh_fdr_and_collapsed_constant():
    rng = np.random.default_rng(11)
    n_samples = 45
    n_genes = 6
    targets = rng.normal(size=(n_samples, n_genes))
    preds = np.zeros_like(targets)

    # Gene 0: strongly negative correlation (~ -0.95) -> MUST NOT be significant under one-sided BH-FDR
    preds[:, 0] = -targets[:, 0] + rng.normal(scale=0.1, size=n_samples)
    # Gene 1: strongly positive correlation (~ +0.95) -> MUST be significant
    preds[:, 1] = targets[:, 1] + rng.normal(scale=0.1, size=n_samples)
    # Gene 2: moderately positive correlation (~ +0.65) -> MUST be significant
    preds[:, 2] = 0.7 * targets[:, 2] + rng.normal(scale=0.6, size=n_samples)
    # Gene 3: collapsed constant predictions -> r=0.0, rho=0.0, p=1.0
    preds[:, 3] = 3.14
    # Genes 4-5: noise
    preds[:, 4] = rng.normal(size=n_samples)
    preds[:, 5] = rng.normal(size=n_samples)

    genes = [f"ENSG{i:011d}.1" for i in range(n_genes)]
    gene_names = [f"GENE_{i}" for i in range(n_genes)]
    gene_types = ["protein_coding"] * n_genes

    df = fct.evaluate_model_predictions(preds, targets, genes, gene_names, gene_types)

    assert "pearson_significant_fdr" in df.columns
    assert "spearman_significant_fdr" in df.columns

    # Negative correlation rejected by one-sided test
    assert df.loc[0, "pearson_r"] < -0.6
    assert df.loc[0, "pearson_p"] > 0.5
    assert df.loc[0, "spearman_p"] > 0.5
    assert not bool(df.loc[0, "significant_fdr"])
    assert not bool(df.loc[0, "pearson_significant_fdr"])

    # Strong & moderate positive correlations pass one-sided BH-FDR
    assert df.loc[1, "pearson_r"] > 0.6
    assert bool(df.loc[1, "significant_fdr"])
    assert bool(df.loc[1, "pearson_significant_fdr"])
    assert df.loc[2, "pearson_r"] > 0.45
    assert bool(df.loc[2, "significant_fdr"])

    # Collapsed constant predictions recorded honestly as r=0.0, p=1.0
    assert df.loc[3, "pearson_r"] == 0.0
    assert df.loc[3, "spearman_rho"] == 0.0
    assert df.loc[3, "pearson_p"] == 1.0
    assert df.loc[3, "spearman_p"] == 1.0
    assert not bool(df.loc[3, "significant_fdr"])


def test_slide_feature_dataset_slide_ids_and_stochastic_vs_deterministic_sampling(tmp_path: Path):
    rng = np.random.default_rng(42)
    s0 = tmp_path / "TCGA-AA-1000-01A-01-TS1.h5"
    s1 = tmp_path / "TCGA-AA-1000-01A-01-BS1.h5"
    # Unique feature patterns per patch so sampled subsets can be compared directly
    feats_0 = np.arange(40 * 6, dtype=np.float32).reshape(40, 6)
    coords_0 = np.stack([np.arange(40) * 512.0, np.zeros(40)], axis=-1).astype(np.float32)
    feats_1 = (1000.0 + np.arange(30 * 6, dtype=np.float32).reshape(30, 6))
    coords_1 = np.stack([np.arange(30) * 512.0, np.ones(30) * 512.0], axis=-1).astype(np.float32)

    _make_h5_bag(s0, feats_0, coords_0)
    _make_h5_bag(s1, feats_1, coords_1)

    records = [
        {
            "patient_barcode": "TCGA-AA-1000",
            "h5_paths": [str(s0), str(s1)],
            "slide_stems": [s0.stem, s1.stem],
        }
    ]
    expr_df = pd.DataFrame({"TCGA-AA-1000": [1.0, 2.0, 3.0]}, index=["G1", "G2", "G3"])
    feat_mean, feat_std = fct.compute_patch_normalization_stats(records)

    # Eval dataset: deterministic linspace sampling & exact slide_ids
    eval_ds = fct.SlideFeatureDataset(
        records, expr_df, max_patches=20, feat_mean=feat_mean, feat_std=feat_std, is_train=False, seed=42
    )
    f_eval_1, e_eval_1, p_eval_1, c_eval_1, sid_eval_1 = eval_ds[0]
    f_eval_2, _, _, c_eval_2, sid_eval_2 = eval_ds[0]

    assert f_eval_1.shape == (20, 6)
    assert c_eval_1.shape == (20, 2)
    assert sid_eval_1.shape == (20,)
    assert sid_eval_1.dtype == torch.int64
    assert torch.equal(f_eval_1, f_eval_2)
    assert torch.equal(c_eval_1, c_eval_2)
    assert torch.equal(sid_eval_1, sid_eval_2)
    assert set(sid_eval_1.tolist()) == {0, 1}
    # Verify coords were NOT artificially shifted by 100,000
    assert float(c_eval_1[:, 0].max()) < 50000.0

    # Train dataset: stochastic sampling without replacement across calls
    train_ds = fct.SlideFeatureDataset(
        records, expr_df, max_patches=20, feat_mean=feat_mean, feat_std=feat_std, is_train=True, seed=42
    )
    f_tr_1, _, _, _, sid_tr_1 = train_ds[0]
    f_tr_2, _, _, _, sid_tr_2 = train_ds[0]

    assert f_tr_1.shape == (20, 6)
    assert sid_tr_1.shape == (20,)
    assert not torch.equal(f_tr_1, f_tr_2), "Expected stochastic training bag draws to differ across __getitem__ calls"
    assert set(sid_tr_1.tolist()).issubset({0, 1})

    # Verify collate_bag + forward_deep_batch with grad_checkpoint on EdgeAwareSpatialTransformer & PatchGCNRegressor
    loader = DataLoader(train_ds, batch_size=1, collate_fn=fct.collate_bag)
    feats_list, exprs, patients, coords_list, slide_ids_list = next(iter(loader))
    assert patients == ["TCGA-AA-1000"]
    for model in (
        EdgeAwareSpatialTransformer(input_dim=6, d_model=16, n_heads=4, n_layers=2, n_genes=3),
        PatchGCNRegressor(input_dim=6, hidden_dim=16, n_genes=3, n_layers=2, k_neighbors=4),
    ):
        model.train()
        out = fct.forward_deep_batch(
            model,
            feats_list,
            coords_list,
            torch.device("cpu"),
            use_checkpoint=True,
            slide_ids_list=slide_ids_list,
        )
        assert out.shape == (1, 3)
        out.sum().backward()


def test_tss_hospital_and_slide_modality_audits(tmp_path: Path):
    rng = np.random.default_rng(99)
    n_genes = 5
    # Create 6 TSS sites with >= 5 test patients in AA and A6
    cohort_records = []
    test_records = []
    tss_list = ["AA"] * 6 + ["A6"] * 6 + ["CM"] * 3 + ["D5"] * 3 + ["G4"] * 3 + ["AZ"] * 3
    for i, tss in enumerate(tss_list):
        pid = f"TCGA-{tss}-{i:04d}"
        s_ts = tmp_path / f"{pid}-01A-01-TS1.h5"
        s_bs = tmp_path / f"{pid}-01A-01-BS1.h5"
        _make_h5_bag(
            s_ts,
            rng.normal(size=(4, 6)).astype(np.float32),
            np.zeros((4, 2), dtype=np.float32),
            attrs={"objective_power": "40x", "mpp_x": 0.25},
        )
        h5_paths = [str(s_ts)]
        stems = [s_ts.stem]
        if i % 2 == 0:
            _make_h5_bag(
                s_bs,
                rng.normal(size=(4, 6)).astype(np.float32),
                np.zeros((4, 2), dtype=np.float32),
                attrs={"objective_power": "20x", "mpp_x": 0.50},
            )
            h5_paths.append(str(s_bs))
            stems.append(s_bs.stem)
        rec = {"patient_barcode": pid, "h5_paths": h5_paths, "slide_stems": stems}
        cohort_records.append(rec)
        if tss in ("AA", "A6"):
            test_records.append(rec)

    X_all = rng.normal(size=(len(cohort_records), 6)).astype(np.float32)
    Y_all = (X_all[:, :n_genes] * 0.8 + rng.normal(scale=0.2, size=(len(cohort_records), n_genes))).astype(np.float32)
    test_preds = {"edge_aware_transformer": Y_all[: len(test_records)] + 0.05}

    tss_audit = fct.compute_tss_hospital_audit(
        cohort_records=cohort_records,
        X_all=X_all,
        Y_all=Y_all,
        test_records=test_records,
        test_preds_by_model=test_preds,
    )
    assert tss_audit["n_unique_tss_cohort"] == 6
    assert set(tss_audit["within_tss_test"]["by_tss"].keys()) == {"AA", "A6"}
    assert tss_audit["within_tss_test"]["by_tss"]["AA"]["n_patients"] == 6
    assert tss_audit["site_disjoint_group_kfold"]["n_splits"] == 5
    assert tss_audit["site_disjoint_group_kfold"]["group_kfold_mean_median_r"] is not None

    mod_audit = fct.compute_slide_modality_audit(cohort_records)
    assert mod_audit["total_slides"] == 36
    assert mod_audit["counts"]["TS"] == 24
    assert mod_audit["counts"]["BS"] == 12
    assert mod_audit["percentages"]["TS"] == pytest.approx(66.67, abs=0.05)
    assert mod_audit["magnification_counts"]["40x"] == 24
    assert mod_audit["magnification_counts"]["20x"] == 12


def test_phikon_benchmark_uses_canonical_src_classes_and_one_sided_eval():
    # Assert identity of imported canonical classes (no local duplicates)
    assert phikon_bench.HybridMSEPearsonLoss is HybridMSEPearsonLoss
    assert phikon_bench.MILRegressor is MILRegressor
    assert phikon_bench.FoundationModelAdapter is FoundationModelAdapter
    assert not hasattr(phikon_bench, "DifferentiablePearsonLoss")
    assert not hasattr(phikon_bench, "GatedAttentionMIL")
    assert not hasattr(phikon_bench, "LoRAFoundationAdapter")

    # Verify one-sided predictability evaluation in run_phikon_benchmark
    rng = np.random.default_rng(19)
    n_samples = 30
    targets = rng.normal(size=(n_samples, 4))
    preds = np.column_stack([
        -targets[:, 0] + rng.normal(scale=0.05, size=n_samples),
        targets[:, 1] + rng.normal(scale=0.05, size=n_samples),
        np.full(n_samples, 1.5),
        rng.normal(size=n_samples),
    ])
    gene_ids = ["G0", "G1", "G2", "G3"]
    gene_meta = pd.DataFrame(
        {"gene_name": ["CD8A", "COL1A1", "MKI67", "TP53"], "gene_type": ["protein_coding"] * 4},
        index=gene_ids,
    )
    df_eval, summary = phikon_bench.evaluate_predictions(preds, targets, gene_ids, gene_meta)
    assert df_eval.loc[0, "pearson_r"] < -0.7
    assert df_eval.loc[0, "pearson_p"] > 0.5
    assert not bool(df_eval.loc[0, "significant_fdr"])
    assert bool(df_eval.loc[1, "significant_fdr"])
    assert df_eval.loc[2, "pearson_r"] == 0.0
    assert df_eval.loc[2, "pearson_p"] == 1.0
    assert summary["significant_genes_spearman_fdr05"] >= 1

    # Verify train_and_eval_deep_model runs cleanly with canonical MILRegressor & FoundationModelAdapter
    train_bags = [torch.randn(10, 16) for _ in range(6)]
    val_bags = [torch.randn(8, 16) for _ in range(3)]
    test_bags = [torch.randn(12, 16) for _ in range(4)]
    Y_tr = rng.normal(size=(6, 4)).astype(np.float32)
    Y_val = rng.normal(size=(3, 4)).astype(np.float32)

    for builder in (
        lambda: MILRegressor(input_dim=16, hidden_dim=32, output_dim=4, dropout=0.1),
        lambda: FoundationModelAdapter(foundation_dim=16, n_genes=4, adapter_rank=4, dropout=0.1),
    ):
        test_preds, best_val_r, best_ep = phikon_bench.train_and_eval_deep_model(
            model_builder=builder,
            train_bags=train_bags,
            Y_train=Y_tr,
            val_bags=val_bags,
            Y_val=Y_val,
            test_bags=test_bags,
            device=torch.device("cpu"),
            epochs=2,
            batch_size=3,
            seed=42,
        )
        assert test_preds.shape == (4, 4)
        assert np.isfinite(test_preds).all()
        assert np.isfinite(best_val_r)
        assert 1 <= best_ep <= 2


def test_edge_aware_transformer_attention_and_distinct_gene_specific_attribution(tmp_path: Path):
    torch.manual_seed(123)
    model = EdgeAwareSpatialTransformer(
        input_dim=16,
        d_model=32,
        n_heads=4,
        n_layers=2,
        n_genes=6,
        dropout=0.0,
    ).eval()

    # Roundtrip checkpoint loading via _load_attention_checkpoint
    ckpt_path = tmp_path / "edge_aware_transformer.pt"
    feat_mean = np.zeros(16, dtype=np.float32)
    feat_std = np.ones(16, dtype=np.float32)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "feat_mean": torch.from_numpy(feat_mean),
            "feat_std": torch.from_numpy(feat_std),
        },
        ckpt_path,
    )
    loaded = bio._load_attention_checkpoint(ckpt_path, "edge_aware_transformer", torch.device("cpu"))
    assert loaded is not None
    loaded_model, l_mean, l_std, _ = loaded
    assert isinstance(loaded_model, EdgeAwareSpatialTransformer)

    rng = np.random.default_rng(77)
    feats_np = rng.normal(size=(12, 16)).astype(np.float32)
    coords_np = (rng.uniform(0, 4096, size=(12, 2))).astype(np.float32)

    infer_out = bio._infer_slide_with_attention(
        loaded_model, "edge_aware_transformer", feats_np, coords_np, l_mean, l_std, torch.device("cpu")
    )
    assert infer_out is not None
    preds_np, attn_np = infer_out
    assert preds_np.shape == (6,)
    assert attn_np.shape == (12,)
    assert np.all(attn_np >= 0.0)
    assert attn_np.sum() == pytest.approx(1.0, abs=1e-5)

    feats_t = torch.tensor(feats_np, dtype=torch.float32)
    coords_t = torch.tensor(coords_np, dtype=torch.float32)
    slide_ids_t = torch.zeros(12, dtype=torch.long)

    attr_g0 = bio._compute_gene_specific_attribution(
        loaded_model, "edge_aware_transformer", feats_t, coords_t, slide_ids_t, gene_idx=0
    )
    attr_g1 = bio._compute_gene_specific_attribution(
        loaded_model, "edge_aware_transformer", feats_t, coords_t, slide_ids_t, gene_idx=1
    )
    attr_g2 = bio._compute_gene_specific_attribution(
        loaded_model, "edge_aware_transformer", feats_t, coords_t, slide_ids_t, gene_idx=2
    )

    assert attr_g0 is not None and attr_g1 is not None and attr_g2 is not None
    assert attr_g0.shape == (12,)
    assert np.all(attr_g0 >= 0.0)
    assert attr_g0.sum() == pytest.approx(1.0, abs=1e-5)
    assert attr_g1.sum() == pytest.approx(1.0, abs=1e-5)
    # Different target genes MUST yield distinct patch attribution profiles
    assert not np.allclose(attr_g0, attr_g1, atol=1e-4)
    assert not np.allclose(attr_g1, attr_g2, atol=1e-4)


def test_whitepaper_figures_and_marimo_app_smoke(tmp_path: Path, monkeypatch):
    # Whitepaper figure script should resolve directories cleanly and include tuned linear labels
    assert "ridge_cv_tuned" in gwf.MODEL_LABELS
    assert "elastic_net_tuned" in gwf.MODEL_LABELS
    assert gwf.resolve_cohort_dir().name in {"full_cohort_v2", "full_cohort_v3", "full_cohort_v4_20x"}
    assert gwf.resolve_phikon_dir().name in {"phikon_vs_resnet50_benchmark", "phikon_vs_resnet50_benchmark_v2", "sprint3_coad_parity"}

    # Verify Fig 5 & S1 dynamically prefer edge_aware_transformer in fallback mode
    from PIL import Image
    cohort_tmp = tmp_path / "cohort_v3"
    att_dir = cohort_tmp / "attention_heatmaps"
    fig_tmp = tmp_path / "figures"
    plos_tmp = tmp_path / "plos_one" / "figures"
    att_dir.mkdir(parents=True)
    fig_tmp.mkdir(parents=True)
    plos_tmp.mkdir(parents=True)

    dummy_ea = att_dir / "SLIDE1__edge_aware_transformer_attention.png"
    dummy_mil = att_dir / "SLIDE1__gated_attention_mil_attention.png"
    dummy_cd8a = att_dir / "SLIDE1__edge_aware_transformer__gene_CD8A_attribution.png"
    Image.new("RGB", (600, 200), (20, 80, 120)).save(dummy_ea)
    Image.new("RGB", (600, 200), (200, 20, 20)).save(dummy_mil)
    Image.new("RGB", (600, 200), (40, 140, 60)).save(dummy_cd8a)

    meta_payload = {
        "primary_model": "edge_aware_transformer",
        "models_generated": ["edge_aware_transformer", "gated_attention_mil"],
        "slides": [
            {
                "slide_id": "SLIDE1",
                "model_name": "gated_attention_mil",
                "selection_rationale": "High CD8A",
                "png_filename": dummy_mil.name,
            },
            {
                "slide_id": "SLIDE1",
                "model_name": "edge_aware_transformer",
                "selection_rationale": "High CD8A",
                "png_filename": dummy_ea.name,
            },
        ],
        "gene_specific_attributions": [
            {
                "slide_id": "SLIDE1",
                "model_name": "edge_aware_transformer",
                "target_gene": "CD8A",
                "png_filename": dummy_cd8a.name,
            }
        ],
    }
    (att_dir / "attention_metadata.json").write_text(json.dumps(meta_payload))
    monkeypatch.setattr(gwf, "FIG_DIR", fig_tmp)
    monkeypatch.setattr(gwf, "PLOS_FIG_DIR", plos_tmp)
    gwf.build_fig4_spatial_attention_composite(cohort_tmp, wsi_dir=tmp_path / "missing_wsi")
    assert (fig_tmp / "fig4_spatial_attribution_and_crops.png").exists()
    assert (fig_tmp / "figS4_global_attention_gallery.png").exists()
    assert (fig_tmp / "figS5_gene_attribution_full_gallery.png").exists()

    # Confirm edge_aware_transformer image (blue-ish) was selected rather than gated_attention_mil (red)
    comp_im = np.asarray(Image.open(fig_tmp / "figS4_global_attention_gallery.png"))
    assert comp_im[..., 2].mean() > comp_im[..., 0].mean()

    # Marimo app must run cleanly end-to-end without exceptions
    import marimo_app
    outputs, defs = marimo_app.app.run()
    assert len(outputs) >= 10
    assert "MODEL_OPTIONS" in defs
    assert "PHIKON_COMPARISON" in defs


def test_compute_adaptive_heatmap_surface_smooth_and_no_gaps():
    # Create synthetic H&E thumbnail: white glass (248) with a central pink/purple tissue disk
    h, w = 400, 500
    thumb_np = np.full((h, w, 3), 248, dtype=np.uint8)
    yy, xx = np.ogrid[:h, :w]
    tissue_disk = ((xx - 250) ** 2 + (yy - 200) ** 2) <= (120 ** 2)
    thumb_np[tissue_disk] = np.array([185, 115, 165], dtype=np.uint8)

    # Sparse subsampled patch grid (~28 px spacing on thumbnail for a 40x WSI)
    w0, h0, tile_size = 50000, 40000, 512
    scale_x, scale_y = w / float(w0), h / float(h0)
    coords = []
    weights = []
    for py in range(110, 290, 28):
        for px in range(160, 340, 28):
            if (px - 250) ** 2 + (py - 200) ** 2 <= (95 ** 2):
                coords.append([px / scale_x, py / scale_y])
                weights.append(1.0 + 3.0 * np.exp(-((px - 240) ** 2 + (py - 190) ** 2) / (40.0 ** 2)))

    coords_np = np.asarray(coords, dtype=np.float64)
    attn_weights = np.asarray(weights, dtype=np.float64)
    attn_weights /= attn_weights.sum()

    norm_attn, valid_mask, stats = bio.compute_adaptive_heatmap_surface(
        thumb_np=thumb_np,
        coords_np=coords_np,
        attn_weights=attn_weights,
        w0=w0,
        h0=h0,
        tile_size=tile_size,
    )

    assert stats["nn_dist"] == pytest.approx(28.0, abs=1.5)
    assert stats["sigma"] >= 0.90 * stats["nn_dist"]
    assert norm_attn.shape == (h, w)
    assert valid_mask.shape == (h, w)
    assert norm_attn.min() >= 0.0 and norm_attn.max() <= 1.0
    assert np.all(norm_attn[~valid_mask] == 0.0)

    # Interior patch hull must be completely continuous without polka-dot gaps
    interior_hull = ((xx - 250) ** 2 + (yy - 200) ** 2) <= (75 ** 2)
    assert valid_mask[interior_hull].mean() > 0.98
    # Glass outside tissue must remain invalid
    outside_glass = ((xx - 250) ** 2 + (yy - 200) ** 2) >= (140 ** 2)
    assert not valid_mask[outside_glass].any()


def test_rerender_heatmaps_from_metadata_preserves_stats(tmp_path: Path, monkeypatch):
    from PIL import Image

    results_dir = tmp_path / "results"
    att_dir = results_dir / "attention_heatmaps"
    wsi_dir = tmp_path / "wsi"
    att_dir.mkdir(parents=True)
    wsi_dir.mkdir(parents=True)

    slide_id = "TCGA-TEST-01A-01-TS1"
    (wsi_dir / f"{slide_id}.svs").write_bytes(b"fake_svs")

    class _FakeSlide:
        dimensions = (20000, 16000)

        def get_thumbnail(self, _size):
            arr = np.full((320, 400, 3), 248, dtype=np.uint8)
            arr[60:260, 80:320] = np.array([185, 115, 165], dtype=np.uint8)
            return Image.fromarray(arr, mode="RGB")

        def close(self):
            pass

    monkeypatch.setattr(bio.openslide, "OpenSlide", lambda _p: _FakeSlide())

    png_name = f"{slide_id}__edge_aware_transformer_attention.png"
    meta_payload = {
        "slides": [
            {
                "slide_id": slide_id,
                "patient_barcode": "TCGA-TEST",
                "patient_slide_count": 1,
                "selection_rationale": "High CD8A",
                "model_name": "edge_aware_transformer",
                "target_gene": None,
                "png_filename": png_name,
                "patch_x": [4000, 6000, 8000, 10000],
                "patch_y": [4000, 5000, 6000, 7000],
                "patch_attn": [0.1, 0.2, 0.3, 0.4],
                "top_patches": [{"rank": 1, "x": 10000, "y": 7000, "tile_size": 512}],
                "key_genes": {
                    "CD8A": {"true_expr": 5.0, "pred_expr": 4.2, "slide_only_pred_expr": 4.2}
                },
                "attention_stats": {"focus_ratio": 1.6, "entropy": 1.28},
            }
        ],
        "gene_specific_attributions": [],
    }
    meta_path = att_dir / "attention_metadata.json"
    meta_path.write_text(json.dumps(meta_payload))

    out = bio.rerender_heatmaps_from_metadata(results_dir=results_dir, wsi_dir=wsi_dir)
    assert out["n_rendered"] == 1
    assert (att_dir / png_name).is_file()
    with Image.open(att_dir / png_name) as im:
        im.verify()
    # Metadata focus_ratio and patch_attn must remain untouched
    after_meta = json.loads(meta_path.read_text())
    assert after_meta["slides"][0]["attention_stats"]["focus_ratio"] == 1.6
    assert after_meta["slides"][0]["patch_attn"] == [0.1, 0.2, 0.3, 0.4]
