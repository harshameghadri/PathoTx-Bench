#!/usr/bin/env python3
"""Unit and smoke tests for Sprint 2 controls, statistics, fixed-T_max ablation, and forensics."""

import json
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn
from scipy import stats
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from scripts.run_epoch_ablation import train_deep_model_with_history
from scripts.run_full_cohort_training import (
    SlideFeatureDataset,
    collate_bag,
    instantiate_deep_model,
)
from scripts.run_sprint2_controls import (
    _audit_cd68_mpdu1_star_counts,
    _split_outer_train_by_hospital,
    main as controls_main,
    run_forensics_stage,
)
from src.models.loss_functions import HybridMSEPearsonLoss
from src.models.mean_pool_controls import MeanPoolLinearRegressor, MeanPoolMLPRegressor
from src.stats_eval import (
    compute_calibration_metrics,
    compute_camera_vif_enrichment,
    paired_patient_bootstrap_and_swap,
    patient_bootstrap_ci,
)


def _write_authentic_star_tsv(
    path: Path,
    gene_rows: list,
) -> None:
    lines = [
        "# gene-model: GENCODE v36",
        "gene_id\tgene_name\tgene_type\tunstranded\tstranded_first\tstranded_second\ttpm_unstranded\tfpkm_unstranded\tfpkm_uq_unstranded",
        "N_unmapped\t\t\t1000\t1000\t1000\t\t\t",
        "N_multimapping\t\t\t2000\t2000\t2000\t\t\t",
        "N_noFeature\t\t\t300\t5000\t5000\t\t\t",
        "N_ambiguous\t\t\t1500\t400\t400\t\t\t",
    ]
    for gid, sym, gtype, unst, sf, ss, tpm in gene_rows:
        lines.append(f"{gid}\t{sym}\t{gtype}\t{unst}\t{sf}\t{ss}\t{tpm:.4f}\t{tpm * 0.5:.4f}\t{tpm * 0.6:.4f}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


class TestMeanPoolControls:
    def test_shapes_masking_bias_and_gradients(self):
        torch.manual_seed(0)
        lin = MeanPoolLinearRegressor(input_dim=8, output_dim=5)
        mlp = MeanPoolMLPRegressor(input_dim=8, output_dim=5, hidden_dim=16, dropout=0.1)
        y_mean = np.array([1.0, -0.5, 2.5, 0.0, 3.0], dtype=np.float32)
        lin.init_output_bias(y_mean)
        mlp.init_output_bias(y_mean)
        assert torch.allclose(lin.head.bias, torch.from_numpy(y_mean))
        assert torch.allclose(mlp.net[-1].bias, torch.from_numpy(y_mean))

        # Verify mask ignores padded patches identically (including NaN in padded rows)
        x = torch.randn(3, 6, 8)
        mask = torch.tensor([[1, 1, 1, 0, 0, 0], [1, 1, 1, 1, 1, 0], [1, 1, 0, 0, 0, 0]], dtype=torch.bool)
        x_pad_mutated = x.clone()
        x_pad_mutated[~mask] += 999.0
        x_pad_nan = x.clone()
        x_pad_nan[~mask] = float("nan")

        lin.eval()
        mlp.eval()
        assert torch.allclose(lin(x, mask=mask), lin(x_pad_mutated, mask=mask), atol=1e-5)
        assert torch.allclose(mlp(x, mask=mask), mlp(x_pad_mutated, mask=mask), atol=1e-5)
        assert torch.allclose(lin(x, mask=mask), lin(x_pad_nan, mask=mask), atol=1e-5)
        assert torch.allclose(mlp(x, mask=mask), mlp(x_pad_nan, mask=mask), atol=1e-5)

        # Sequence of variable bags + 2D single bag + gradient flow under Hybrid and MSE losses
        bags = [x[0, :3], x[1, :5], x[2, :2]]
        out_lin_seq = lin(bags)
        assert out_lin_seq.shape == (3, 5)
        assert torch.allclose(out_lin_seq, lin(x, mask=mask), atol=1e-5)
        assert lin(x[0, :3]).shape == (1, 5)

        mlp.train()
        y_true = torch.randn(3, 5)
        for loss_fn in (HybridMSEPearsonLoss(0.25, 0.75), nn.MSELoss()):
            mlp.zero_grad()
            loss = loss_fn(mlp(bags), y_true)
            loss.backward()
            grad_norm = sum(p.grad.abs().sum().item() for p in mlp.parameters() if p.grad is not None)
            assert grad_norm > 0.0


class TestStatsEval:
    def test_calibration_metrics_exact_and_constant(self):
        rng = np.random.default_rng(12)
        y = rng.normal(loc=2.0, scale=1.5, size=(40, 6))
        exact_cal = compute_calibration_metrics(y, y)
        assert exact_cal["mean_r2"] == pytest.approx(1.0, abs=1e-9)
        assert exact_cal["median_ols_slope"] == pytest.approx(1.0, abs=1e-9)
        assert exact_cal["mean_mse"] == pytest.approx(0.0, abs=1e-9)
        assert exact_cal["pct_r2_gt_0"] == pytest.approx(100.0)

        # Shrunken predictions (p = 0.5 * y) have calibration slope Cov(p, y)/Var(p) = 2.0
        half_cal = compute_calibration_metrics(0.5 * y, y)
        assert half_cal["median_ols_slope"] == pytest.approx(2.0, abs=1e-6)

        # Constant predictions do not emit NaNs
        const_p = np.zeros_like(y)
        const_cal = compute_calibration_metrics(const_p, y)
        assert const_cal["median_ols_slope"] == 0.0
        assert const_cal["mean_r2"] < 0.0
        assert np.isfinite(const_cal["mean_r2"])

    def test_patient_bootstrap_and_paired_swap(self):
        rng = np.random.default_rng(99)
        y = rng.normal(size=(36, 25))
        signal = y + rng.normal(scale=0.35, size=(36, 25))
        weak = y * 0.1 + rng.normal(scale=1.5, size=(36, 25))

        ci1 = patient_bootstrap_ci(signal, y, n_boot=300, seed=42)
        ci2 = patient_bootstrap_ci(signal, y, n_boot=300, seed=42)
        assert ci1 == ci2
        assert ci1["ci95_low"] < ci1["point_median_r"] < ci1["ci95_high"]

        null_cmp = paired_patient_bootstrap_and_swap(signal, signal, y, n_boot=200, n_perm=200, seed=42)
        assert null_cmp["delta_median_r"] == pytest.approx(0.0, abs=1e-12)
        assert null_cmp["ci95_low"] == pytest.approx(0.0, abs=1e-12)
        assert null_cmp["swap_p_value"] == pytest.approx(1.0, abs=1e-12)

        sig_cmp = paired_patient_bootstrap_and_swap(signal, weak, y, n_boot=400, n_perm=400, seed=7)
        assert sig_cmp["delta_median_r"] > 0.4
        assert sig_cmp["ci95_low"] > 0.3
        assert sig_cmp["swap_p_value"] < 0.01

    def test_camera_vif_accounts_for_correlation(self):
        rng = np.random.default_rng(5)
        n_train = 80
        genes = [f"G{i}" for i in range(60)]
        # Make set S_corr (G0..G9) highly co-expressed on training split (~0.92 correlation)
        latent = rng.normal(size=(1, n_train))
        expr = rng.normal(scale=1.0, size=(60, n_train))
        expr[:10, :] = latent + rng.normal(scale=0.25, size=(10, n_train))
        train_expr_df = pd.DataFrame(expr, index=genes)

        # Scores: S_corr genes score higher by +0.18 than background
        scores = pd.Series(rng.normal(loc=0.10, scale=0.05, size=60), index=genes)
        scores.iloc[:10] += 0.18

        df_cam = compute_camera_vif_enrichment(
            scores,
            {"COEXPRESSED_SET": genes[:10], "UNCORR_SET": genes[10:20]},
            train_expr_df,
        )
        assert np.issubdtype(df_cam["q_value"].dtype, np.floating)
        assert (df_cam["q_value"] >= 0.0).all() and (df_cam["q_value"] <= 1.0).all()
        assert (df_cam["q_value"] >= df_cam["p_value"] - 1e-12).all()
        assert list(df_cam["q_value"]) == sorted(df_cam["q_value"].tolist())
        row_corr = df_cam[df_cam["gene_set"] == "COEXPRESSED_SET"].iloc[0]
        assert row_corr["vif"] > 5.0
        assert row_corr["mean_intergene_corr"] > 0.7

        # Naive independent t-test p-value must be artificially much smaller than CAMERA VIF p-value
        _, naive_p = stats.ttest_ind(scores.iloc[:10], scores.iloc[10:], alternative="greater")
        assert row_corr["p_value"] > naive_p * 10.0


class TestEpochAblationAndSprint2Controls:
    def test_fixed_cosine_tmax_schedule(self, tmp_path):
        rng = np.random.default_rng(11)
        expr_cols = {f"P{i}": rng.normal(size=8).astype(np.float32) for i in range(10)}
        genes = [f"G{j}" for j in range(8)]
        expr_df = pd.DataFrame(expr_cols, index=genes)
        records = []
        for i in range(10):
            h5p = tmp_path / f"S{i}.h5"
            with h5py.File(h5p, "w") as hf:
                hf.create_dataset("features", data=rng.normal(size=(4, 16)).astype(np.float32))
                hf.create_dataset("coordinates", data=np.zeros((4, 2), dtype=np.int32))
            records.append({"patient_barcode": f"P{i}", "h5_paths": [str(h5p)], "primary_slide_stem": f"S{i}"})

        tr_ds = SlideFeatureDataset(records[:6], expr_df, max_patches=4, cache_in_memory=True, is_train=True, seed=42)
        va_ds = SlideFeatureDataset(records[6:], expr_df, max_patches=4, cache_in_memory=True, is_train=False, seed=42)
        tr_loader = DataLoader(tr_ds, batch_size=3, shuffle=False, collate_fn=collate_bag)
        va_loader = DataLoader(va_ds, batch_size=4, shuffle=False, collate_fn=collate_bag)

        m_short, _ = instantiate_deep_model("gated_attention_mil", 16, 8)
        _, meta_short, hist_short, _ = train_deep_model_with_history(
            m_short, tr_loader, va_loader, torch.device("cpu"), epochs=2, lr=3e-4, cosine_t_max=None
        )
        m_fixed, _ = instantiate_deep_model("gated_attention_mil", 16, 8)
        _, meta_fixed, hist_fixed, _ = train_deep_model_with_history(
            m_fixed, tr_loader, va_loader, torch.device("cpu"), epochs=2, lr=3e-4, cosine_t_max=10
        )

        assert meta_short["cosine_t_max"] == 2
        assert meta_fixed["cosine_t_max"] == 10
        assert "best_val_loss_at_best_epoch" in meta_fixed
        assert meta_fixed["best_val_loss"] <= meta_fixed["best_val_loss_at_best_epoch"] + 1e-9
        assert meta_fixed["best_val_loss"] == pytest.approx(min(h["val_loss"] for h in hist_fixed))
        assert meta_fixed["best_val_loss_at_best_epoch"] == pytest.approx(
            next(h["val_loss"] for h in hist_fixed if h["epoch"] == meta_fixed["best_epoch"])
        )
        assert hist_fixed[-1]["lr"] > hist_short[-1]["lr"] * 1.5

    def test_sprint2_controls_end_to_end_synthetic_zero_leakage(self, tmp_path):
        rng = np.random.default_rng(77)
        feat_dir = tmp_path / "features" / "slide_features"
        expr_dir = tmp_path / "expression"
        splits_dir = tmp_path / "splits"
        map_dir = tmp_path / "mappings"
        v4_dir = tmp_path / "v4_out"
        out_dir = tmp_path / "sprint2_out"
        for d in (feat_dir, expr_dir, splits_dir, map_dir, v4_dir):
            d.mkdir(parents=True)

        # 18 patients across 6 TSS hospitals (3 patients/TSS) with authentic STAR schema + CD68/MPDU1
        tss_list = ["H1", "H2", "H3", "H4", "H5", "H6"]
        gene_defs = [
            ("ENSG00000129226.14", "CD68", "protein_coding"),
            ("ENSG00000129255.16", "MPDU1", "protein_coding"),
            ("ENSG00000153563.1", "CD8A", "protein_coding"),
            ("ENSG00000167286.1", "CD3D", "protein_coding"),
            ("ENSG00000108821.1", "COL1A1", "protein_coding"),
            ("ENSG00000107796.1", "ACTA2", "protein_coding"),
            ("ENSG00000148773.1", "MKI67", "protein_coding"),
            ("ENSG00000112715.1", "VEGFA", "protein_coding"),
            ("ENSG00000141510.1", "TP53", "protein_coding"),
            ("ENSG00000211592.1", "IGKC", "IG_C_gene"),
            ("ENSG00000900001.1", "AUTOG1", "protein_coding"),
            ("ENSG00000900002.1", "XYGENE", "protein_coding"),
        ]
        n_genes = len(gene_defs)

        pids = []
        mapping_rows = []
        latents = {}
        for idx in range(18):
            tss = tss_list[idx % len(tss_list)]
            pid = f"TCGA-{tss}-{idx:04d}"
            pids.append(pid)
            rna_fn = f"{pid}.tsv"
            wsi_fn = f"{pid}-01A-01-TS1.svs"
            sb = f"{pid}-01A"
            stem = Path(wsi_fn).stem

            lat = rng.normal(size=n_genes).astype(np.float32)
            latents[pid] = lat
            tpms = np.exp(0.5 * lat) * 20.0
            gene_rows = []
            for j, (gid, sym, gtype) in enumerate(gene_defs):
                if sym == "CD68":
                    gene_rows.append((gid, sym, gtype, 0, 8, 5, 0.0))
                elif sym == "MPDU1":
                    gene_rows.append((gid, sym, gtype, 500, 260, 240, float(tpms[j])))
                else:
                    gene_rows.append((gid, sym, gtype, 200, 100, 100, float(tpms[j])))
            _write_authentic_star_tsv(expr_dir / rna_fn, gene_rows)

            feats = np.tile(np.hstack([lat[:8], rng.normal(size=8).astype(np.float32)]), (5, 1))
            feats += rng.normal(scale=0.1, size=(5, 16)).astype(np.float32)
            coords = np.column_stack([np.arange(5) * 512, np.zeros(5)]).astype(np.int32)
            with h5py.File(feat_dir / f"{stem}.h5", "w") as hf:
                hf.create_dataset("features", data=feats.astype(np.float32))
                hf.create_dataset("coordinates", data=coords)
                hf.attrs["backbone"] = "resnet50_synthetic"

            mapping_rows.append({
                "patient_barcode": pid,
                "wsi_filename": wsi_fn,
                "wsi_sample_barcode": sb,
                "sample_type_wsi": "Primary Tumor",
                "rna_filename": rna_fn,
                "rna_sample_barcode": sb,
                "sample_type_rna": "Primary Tumor",
            })

        pd.DataFrame(mapping_rows).to_csv(map_dir / "paired_samples_full_cohort.csv", index=False)
        tr_p, va_p, te_p = pids[:10], pids[10:14], pids[14:]
        (splits_dir / "train_patients.json").write_text(json.dumps(tr_p))
        (splits_dir / "val_patients.json").write_text(json.dumps(va_p))
        (splits_dir / "test_patients.json").write_text(json.dumps(te_p))

        # Mock minimal v4_dir/test_predictions.npz
        gids = [g[0] for g in gene_defs]
        gsyms = [g[1] for g in gene_defs]
        gtypes = [g[2] for g in gene_defs]
        y_te = np.log2(np.exp(0.5 * np.vstack([latents[p] for p in te_p])) * 20.0 + 1.0).astype(np.float32)
        np.savez_compressed(
            v4_dir / "test_predictions.npz",
            patients=np.array(te_p),
            genes=np.array(gids),
            gene_names=np.array(gsyms),
            gene_types=np.array(gtypes),
            targets=y_te,
            ridge_cv_tuned_preds=y_te + rng.normal(scale=0.1, size=y_te.shape).astype(np.float32),
            edge_aware_transformer_preds=y_te + rng.normal(scale=0.05, size=y_te.shape).astype(np.float32),
            gated_attention_mil_preds=y_te + rng.normal(scale=0.15, size=y_te.shape).astype(np.float32),
        )

        # Pre-populate Ensembl lookup cache & synthetic multitissue arm (exact test_predictions.npz filename)
        chr_cache = {g[0].split(".")[0]: {"chr": "Y" if g[1] == "XYGENE" else "17", "strand": 1} for g in gene_defs}
        (out_dir).mkdir(parents=True)
        (out_dir / "ensembl_grch38_gene_lookup.json").write_text(json.dumps(chr_cache))

        mt_arm_dir = tmp_path / "multitissue_v1" / "luad_ffpe_phikon"
        mt_arm_dir.mkdir(parents=True)
        np.savez_compressed(
            mt_arm_dir / "test_predictions.npz",
            patients=np.array(te_p),
            genes=np.array(gids),
            targets=y_te,
            ridge_cv_tuned_preds=y_te + rng.normal(scale=0.2, size=y_te.shape).astype(np.float32),
            edge_aware_transformer_preds=y_te + rng.normal(scale=0.1, size=y_te.shape).astype(np.float32),
        )

        controls_main([
            "--stage", "all",
            "--smoke-test",
            "--device", "cpu",
            "--no-resume",
            "--features-dir", str(tmp_path / "features"),
            "--expression-dir", str(expr_dir),
            "--splits-dir", str(splits_dir),
            "--mappings-dir", str(map_dir),
            "--v4-dir", str(v4_dir),
            "--multitissue-dir", str(tmp_path / "multitissue_v1"),
            "--out-dir", str(out_dir),
            "--n-genes", "12",
            "--max-patients", "18",
        ])

        for expected in (
            "loss_controls_summary.json",
            "loss_controls_table.csv",
            "loss_controls_predictions.npz",
            "multiseed_summary.json",
            "multiseed_table.csv",
            "deep_group_kfold.json",
            "deep_group_kfold.csv",
            "patient_bootstrap_stats.json",
            "patient_bootstrap_table.csv",
            "transcriptomics_forensics.json",
            "sprint2_master_summary.json",
        ):
            assert (out_dir / expected).is_file(), f"Missing Sprint 2 artifact {expected}"

        gkf = json.loads((out_dir / "deep_group_kfold.json").read_text())
        for fold in gkf["folds"]:
            assert set(fold["inner_train_tss"]).isdisjoint(fold["inner_val_tss"])
            assert set(fold["inner_train_tss"]).isdisjoint(fold["held_out_tss"])
            assert set(fold["inner_val_tss"]).isdisjoint(fold["held_out_tss"])
            assert set(fold["models"].keys()) == {"ridge_cv_tuned", "mean_pool_linear_hybrid", "edge_aware_transformer"}

        boot = json.loads((out_dir / "patient_bootstrap_stats.json").read_text())
        assert "luad_ffpe_phikon" in {r["cohort_arm"] for r in boot["model_cis"]}
        assert "luad_ffpe_phikon" in {r["cohort_arm"] for r in boot["pairwise_comparisons"]}

        foren = json.loads((out_dir / "transcriptomics_forensics.json").read_text())
        assert foren["cd68_mpdu1_star_audit"]["CD68"]["unstranded_median"] == pytest.approx(0.0)
        assert foren["cd68_mpdu1_star_audit"]["MPDU1"]["unstranded_median"] == pytest.approx(500.0)
        assert foren["autosomal_sensitivity"]["n_non_autosomal_xy_mt"] == 1
        assert "ridge_cv_autosomal_refit" in foren["autosomal_sensitivity"]
        for cam_rows in foren["camera_vif_enrichment"].values():
            for row in cam_rows:
                assert isinstance(row["q_value"], float)

        # Verify atomic resume works cleanly on multiseed stage
        controls_main([
            "--stage", "multiseed",
            "--smoke-test",
            "--device", "cpu",
            "--features-dir", str(tmp_path / "features"),
            "--expression-dir", str(expr_dir),
            "--splits-dir", str(splits_dir),
            "--mappings-dir", str(map_dir),
            "--v4-dir", str(v4_dir),
            "--out-dir", str(out_dir),
            "--n-genes", "12",
            "--max-patients", "18",
        ])
