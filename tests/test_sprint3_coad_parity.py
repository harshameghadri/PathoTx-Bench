#!/usr/bin/env python3
"""
Deterministic CPU unit and end-to-end tests for Sprint 3 COAD-120
3-Backbone Exact-Coordinate Parity & 5-Fold TSS GroupKFold pipeline.
"""

import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import h5py
import numpy as np
import pandas as pd
from PIL import Image
import pytest
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from scripts.run_full_cohort_training import (  # noqa: E402
    evaluate_model_predictions,
    load_candidate_expression_matrix,
    select_target_genes_zero_leakage,
)
from scripts.run_sprint3_coad_parity import (  # noqa: E402
    BACKBONE_ORDER,
    GROUP_KFOLD_MODELS,
    PARITY_MODELS,
    _drop_last_for_singleton,
    compute_aligned_patch_normalization_stats,
    extract_dinov2_for_manifest,
    load_aligned_3backbone_bags,
    load_cohort_manifest,
    main as coad_parity_main,
)


def _write_authentic_star_tsv(path: Path, gene_rows: List[Tuple[str, str, str, int, int, int, float]]) -> None:
    """Write an authentic GENCODE v36 STAR gene counts TSV with comment and N_* rows."""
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


def _write_h5(
    path: Path,
    feats: np.ndarray,
    coords: np.ndarray,
    attrs: Dict[str, Any] = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as hf:
        hf.create_dataset("features", data=feats.astype(np.float32))
        hf.create_dataset("coordinates", data=coords.astype(np.int32))
        if attrs:
            for k, v in attrs.items():
                hf.attrs[k] = v


class _MockDinov2Extractor(nn.Module):
    """Lightweight deterministic 768D ViT-style extractor stub."""

    def __init__(self):
        super().__init__()
        self.model_id = "facebook/dinov2-base"
        self.feature_dim = 768
        self.backend = "transformers"

    def preprocess_pil(self, images: List[Image.Image]) -> torch.Tensor:
        arrs = [np.asarray(img.resize((32, 32)), dtype=np.float32) / 255.0 for img in images]
        stacked = np.stack(arrs, axis=0).transpose(0, 3, 1, 2)
        return torch.from_numpy(stacked)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        b = pixel_values.size(0)
        mean_rgb = pixel_values.mean(dim=(2, 3))  # (B, 3)
        out = torch.zeros((b, 768), dtype=torch.float32, device=pixel_values.device)
        out[:, :3] = mean_rgb
        out[:, 3:] = mean_rgb[:, :1] * 0.25
        return out


class TestExtractDinov2Parity:
    def test_extract_uses_exact_phikon_coords_read_size_and_atomic_resume(self, tmp_path):
        wsi_dir = tmp_path / "wsi"
        phikon_dir = tmp_path / "phikon"
        dinov2_dir = tmp_path / "dinov2"
        out_dir = tmp_path / "out"
        wsi_dir.mkdir()
        phikon_dir.mkdir()

        manifest_rows = []
        expected_coords: Dict[str, np.ndarray] = {}
        for idx, split in enumerate(("train", "train", "val", "test")):
            stem = f"TCGA-AA-000{idx}-01A-01-TS1"
            (wsi_dir / f"{stem}.svs").write_bytes(b"SVS_PLACEHOLDER")
            coords = np.column_stack([np.arange(6) * 512 + idx * 10, np.arange(6) * 256]).astype(np.int32)
            expected_coords[stem] = coords
            attrs = {"slide_id": stem, "feature_dim": 768}
            if idx < 2:
                attrs["read_size"] = 1024
            _write_h5(phikon_dir / f"{stem}.h5", np.zeros((6, 768), dtype=np.float32), coords, attrs=attrs)
            manifest_rows.append({
                "patient_barcode": f"TCGA-AA-000{idx}",
                "slide_stem": stem,
                "wsi_filename": f"{stem}.svs",
                "rna_filename": f"rna_{idx}.tsv",
                "split": split,
            })

        manifest_csv = tmp_path / "manifest.csv"
        pd.DataFrame(manifest_rows).to_csv(manifest_csv, index=False)
        manifest_df = load_cohort_manifest(manifest_csv)

        observed_calls: List[Tuple[str, int, bool, int]] = []

        def fake_patch_reader(wsi_path, coords, tile_size=512, num_workers=8, filter_blur=False, read_size=None):
            observed_calls.append((Path(wsi_path).stem, int(read_size), bool(filter_blur), int(tile_size)))
            imgs = [Image.new("RGB", (tile_size, tile_size), color=(50 + i * 20, 80, 110)) for i in range(len(coords))]
            return imgs, [[int(x), int(y)] for x, y in coords]

        loader_calls: List[str] = []

        def fake_loader(model_id: str, device):
            loader_calls.append(model_id)
            return _MockDinov2Extractor().to(device)

        summary1 = extract_dinov2_for_manifest(
            manifest_df=manifest_df,
            wsi_dir=wsi_dir,
            phikon_dir=phikon_dir,
            dinov2_dir=dinov2_dir,
            out_dir=out_dir,
            device=torch.device("cpu"),
            batch_size=4,
            num_workers=1,
            no_resume=False,
            extractor_loader=fake_loader,
            patch_reader=fake_patch_reader,
        )

        assert summary1["extracted_count"] == 4
        assert summary1["resumed_count"] == 0
        assert summary1["total_patches"] == 24
        assert loader_calls == ["facebook/dinov2-base"]
        assert [c[1] for c in observed_calls] == [1024, 1024, 512, 512]
        assert all(c[2] is False and c[3] == 512 for c in observed_calls)

        for idx, row in manifest_df.iterrows():
            stem = row["slide_stem"]
            out_h5 = dinov2_dir / f"{stem}.h5"
            assert out_h5.is_file()
            with h5py.File(out_h5, "r") as hf:
                feats = hf["features"][:]
                coords = hf["coordinates"][:]
                assert feats.shape == (6, 768)
                assert feats.dtype == np.float32
                assert np.isfinite(feats).all()
                assert np.array_equal(coords, expected_coords[stem])
                assert int(hf.attrs["read_size"]) == (1024 if idx < 2 else 512)
                assert hf.attrs["backbone"] == "facebook/dinov2-base"

        # Second run resumes all 4 slides without even instantiating extractor
        loader_calls.clear()
        observed_calls.clear()
        summary2 = extract_dinov2_for_manifest(
            manifest_df=manifest_df,
            wsi_dir=wsi_dir,
            phikon_dir=phikon_dir,
            dinov2_dir=dinov2_dir,
            out_dir=out_dir,
            device=torch.device("cpu"),
            no_resume=False,
            extractor_loader=fake_loader,
            patch_reader=fake_patch_reader,
        )
        assert summary2["resumed_count"] == 4
        assert summary2["extracted_count"] == 0
        assert loader_calls == []
        assert observed_calls == []

        # Tampering with 1 slide's coordinates forces selective recomputation of that slide only
        tamper_stem = manifest_df.iloc[0]["slide_stem"]
        with h5py.File(dinov2_dir / f"{tamper_stem}.h5", "r+") as hf:
            hf["coordinates"][0, 0] += 999
        summary3 = extract_dinov2_for_manifest(
            manifest_df=manifest_df,
            wsi_dir=wsi_dir,
            phikon_dir=phikon_dir,
            dinov2_dir=dinov2_dir,
            out_dir=out_dir,
            device=torch.device("cpu"),
            no_resume=False,
            extractor_loader=fake_loader,
            patch_reader=fake_patch_reader,
        )
        assert summary3["extracted_count"] == 1
        assert summary3["resumed_count"] == 3
        with h5py.File(dinov2_dir / f"{tamper_stem}.h5", "r") as hf:
            assert np.array_equal(hf["coordinates"][:], expected_coords[tamper_stem])


class TestExactCoordinateAlignmentAndZeroLeakage:
    def test_resnet50_strict_coordinate_filtering_and_missing_coord_guard(self, tmp_path):
        ph_dir = tmp_path / "phikon"
        dn_dir = tmp_path / "dinov2"
        rn_dir = tmp_path / "resnet50"
        rng = np.random.default_rng(7)

        stem = "TCGA-A6-2680-01A-01-TS1"
        pid = "TCGA-A6-2680"
        manifest_df = pd.DataFrame([{
            "patient_barcode": pid,
            "slide_stem": stem,
            "wsi_filename": f"{stem}.svs",
            "rna_filename": f"{pid}.tsv",
            "split": "train",
        }])

        ph_coords = np.array([[100, 200], [600, 200], [100, 700], [600, 700]], dtype=np.int32)
        ph_feats = rng.normal(size=(4, 768)).astype(np.float32)
        _write_h5(ph_dir / f"{stem}.h5", ph_feats, ph_coords)

        # Permuted DINOv2 coordinates must align to Phikon order
        perm = np.array([2, 0, 3, 1])
        dn_feats_orig = rng.normal(size=(4, 768)).astype(np.float32)
        _write_h5(dn_dir / f"{stem}.h5", dn_feats_orig[perm], ph_coords[perm])

        # Superset ResNet-50 bag (10 coords) with huge decoy values on non-matching coords
        extra_coords = np.array([[9900 + i * 10, 9900] for i in range(6)], dtype=np.int32)
        rn_all_coords = np.vstack([extra_coords[:3], ph_coords[::-1], extra_coords[3:]])
        rn_all_feats = np.full((10, 2048), 9999.0, dtype=np.float32)
        rn_matched_expected = rng.normal(size=(4, 2048)).astype(np.float32)
        rn_all_feats[3:7] = rn_matched_expected[::-1]
        _write_h5(rn_dir / f"{stem}.h5", rn_all_feats, rn_all_coords)

        bags_by_bb, coords_by_pt, audit = load_aligned_3backbone_bags(manifest_df, ph_dir, dn_dir, rn_dir)
        assert audit["exact_3backbone_coordinate_parity"] is True
        assert audit["total_patches"] == 4
        assert np.array_equal(coords_by_pt[pid].astype(np.int32), ph_coords)
        assert np.allclose(bags_by_bb["phikon"][pid], ph_feats)
        assert np.allclose(bags_by_bb["dinov2"][pid], dn_feats_orig)
        assert np.allclose(bags_by_bb["resnet50"][pid], rn_matched_expected)

        # Missing coordinate in ResNet-50 must raise ValueError immediately
        _write_h5(rn_dir / f"{stem}.h5", rn_all_feats[:3], extra_coords[:3])
        with pytest.raises(ValueError, match="Coordinate mismatch"):
            load_aligned_3backbone_bags(manifest_df, ph_dir, dn_dir, rn_dir)

    def test_zero_leakage_patch_scaling_and_gene_selection(self, tmp_path):
        rng = np.random.default_rng(13)
        # Patch-level float64 scaling ignores val/test even when poisoned with +1e6
        bags = {
            "P_TR1": rng.normal(loc=2.0, scale=0.5, size=(5, 8)).astype(np.float32),
            "P_TR2": rng.normal(loc=4.0, scale=1.5, size=(7, 8)).astype(np.float32),
            "P_VA1": np.full((4, 8), 1e6, dtype=np.float32),
            "P_TE1": np.full((4, 8), -1e6, dtype=np.float32),
        }
        mean_clean, std_clean = compute_aligned_patch_normalization_stats(bags, ["P_TR1", "P_TR2"])
        bags_alt = {
            **bags,
            "P_VA1": rng.normal(loc=-5e5, scale=1e4, size=(4, 8)).astype(np.float32),
            "P_TE1": rng.normal(loc=9e5, scale=1e4, size=(4, 8)).astype(np.float32),
        }
        mean_alt, std_alt = compute_aligned_patch_normalization_stats(bags_alt, ["P_TR1", "P_TR2"])
        assert np.allclose(mean_clean, mean_alt, atol=0.0, rtol=0.0)
        assert np.allclose(std_clean, std_alt, atol=0.0, rtol=0.0)
        # Verify true patch-level variance (not slide-mean variance) even when slide means match
        same_slide_mean_bags = {
            "P1": np.array([[0.0, 2.0], [4.0, 2.0]], dtype=np.float32),
            "P2": np.array([[2.0, 0.0], [2.0, 4.0]], dtype=np.float32),
        }
        m_sm, s_sm = compute_aligned_patch_normalization_stats(same_slide_mean_bags, ["P1", "P2"])
        assert np.allclose(m_sm, [2.0, 2.0])
        assert np.allclose(s_sm, [np.sqrt(2.0), np.sqrt(2.0)])

        # Zero-leakage STAR expression gene selection
        expr_dir = tmp_path / "expr"
        expr_dir.mkdir()
        pids = ["P_TR1", "P_TR2", "P_TR3", "P_VA1", "P_TE1"]
        records = {}
        for idx, pid in enumerate(pids):
            is_train = pid.startswith("P_TR")
            fn = f"{pid}.tsv"
            records[pid] = {"rna_filename": fn}
            rows = [
                ("ENSG00000153563.1", "CD8A", "protein_coding", 100, 50, 50, 5.0 + idx),
                ("ENSG00000211592.1", "IGKC", "IG_C_gene", 120, 60, 60, 10.0 + idx * 2.0),
                ("ENSG00000900001.1", "PC_TRAIN_HIGH", "protein_coding", 200, 100, 100, (1.0 + 40.0 * idx) if is_train else 2.0),
                ("ENSG00000900002.1", "PC_VALTEST_LEAK", "protein_coding", 200, 100, 100, 5.0 if is_train else (500.0 * (idx + 1))),
                ("ENSG00000900003.1", "LNCRNA_HIGH", "lncRNA", 500, 250, 250, 10.0 * (idx + 1) ** 2),
            ]
            _write_authentic_star_tsv(expr_dir / fn, rows)

        cand_df, gene_meta = load_candidate_expression_matrix(records, expr_dir, logging.getLogger("test"))
        assert "ENSG00000900003.1" not in cand_df.index  # lncRNA excluded
        assert "ENSG00000211592.1" in cand_df.index      # IGKC retained

        selected_gids, selected_names, _ = select_target_genes_zero_leakage(
            cand_df, gene_meta, {"P_TR1", "P_TR2", "P_TR3"}, n_genes=3, logger=logging.getLogger("test")
        )
        assert "CD8A" in selected_names
        assert "IGKC" in selected_names
        assert "PC_TRAIN_HIGH" in selected_names
        assert "PC_VALTEST_LEAK" not in selected_names

    def test_drop_last_singleton_guard_and_constant_prediction_r_zero(self):
        assert _drop_last_for_singleton(22, 21) is True
        assert _drop_last_for_singleton(21, 21) is False
        assert _drop_last_for_singleton(18, 21) is False

        preds = np.column_stack([
            np.array([1.0, 2.0, 3.0, 4.0, 5.0]),
            np.full(5, 3.14),  # collapsed constant gene must stay at r=0.0
        ])
        targets = np.column_stack([
            np.array([1.0, 2.0, 3.0, 4.0, 5.0]),
            np.array([1.0, 3.0, 2.0, 5.0, 4.0]),
        ])
        df_eval = evaluate_model_predictions(
            preds, targets, ["G1", "G2"], ["CD8A", "COL1A1"], ["protein_coding", "protein_coding"]
        )
        assert len(df_eval) == 2
        assert df_eval.loc[df_eval["gene"] == "G1", "pearson_r"].iloc[0] == pytest.approx(1.0)
        assert df_eval.loc[df_eval["gene"] == "G2", "pearson_r"].iloc[0] == pytest.approx(0.0)


class TestParityAndGroupKFoldEndToEndSynthetic:
    def test_3backbone_7model_parity_and_5fold_tss_group_kfold_e2e(self, tmp_path):
        rng = np.random.default_rng(101)
        expr_dir = tmp_path / "expression"
        ph_dir = tmp_path / "phikon" / "slide_features"
        dn_dir = tmp_path / "dinov2" / "slide_features"
        rn_dir = tmp_path / "resnet50" / "slide_features"
        out_dir = tmp_path / "results_coad_parity"
        expr_dir.mkdir(parents=True)

        # 20 patients across 5 distinct TSS hospitals (4 patients each) -> 5-fold GroupKFold
        tss_codes = ["H1", "H2", "H3", "H4", "H5"]
        gene_defs = [
            ("ENSG00000153563.1", "CD8A", "protein_coding"),
            ("ENSG00000167286.1", "CD3D", "protein_coding"),
            ("ENSG00000198851.1", "CD3E", "protein_coding"),
            ("ENSG00000081237.1", "PTPRC", "protein_coding"),
            ("ENSG00000148773.1", "MKI67", "protein_coding"),
            ("ENSG00000108821.1", "COL1A1", "protein_coding"),
            ("ENSG00000107796.1", "ACTA2", "protein_coding"),
            ("ENSG00000112715.1", "VEGFA", "protein_coding"),
            ("ENSG00000141510.1", "TP53", "protein_coding"),
            ("ENSG00000211592.1", "IGKC", "IG_C_gene"),
            ("ENSG00000900010.1", "SIG1", "protein_coding"),
            ("ENSG00000900011.1", "SIG2", "protein_coding"),
            ("ENSG00000900012.1", "SIG3", "protein_coding"),
            ("ENSG00000900013.1", "SIG4", "protein_coding"),
        ]
        n_genes = len(gene_defs)
        manifest_rows = []

        for idx in range(20):
            tss = tss_codes[idx % len(tss_codes)]
            pid = f"TCGA-{tss}-{1000 + idx}"
            stem = f"{pid}-01A-01-TS1"
            rna_fn = f"{pid}.rna_seq.augmented_star_gene_counts.tsv"
            split = "train" if idx < 12 else ("val" if idx < 16 else "test")

            latent = rng.normal(size=n_genes).astype(np.float32)
            tpms = np.exp(0.6 * latent) * 25.0
            gene_rows = [
                (gid, sym, gtype, 300, 150, 150, float(tpms[j]))
                for j, (gid, sym, gtype) in enumerate(gene_defs)
            ]
            gene_rows.append(("ENSG00000999999.1", "LNCRNA_SKIP", "lncRNA", 400, 200, 200, 99.0 + idx))
            _write_authentic_star_tsv(expr_dir / rna_fn, gene_rows)

            # 8 aligned patches for Phikon/DINOv2 vs 16-patch superset for ResNet-50
            ph_coords = np.column_stack([
                (np.arange(8) % 4) * 512,
                (np.arange(8) // 4) * 512,
            ]).astype(np.int32)

            ph_feats = rng.normal(scale=0.05, size=(8, 768)).astype(np.float32)
            ph_feats[:, :n_genes] += latent[None, :] * 1.5

            dn_feats = rng.normal(scale=0.15, size=(8, 768)).astype(np.float32)
            dn_feats[:, :n_genes] += latent[None, :] * 0.8

            extra_coords = np.column_stack([
                np.arange(8) * 512 + 4096,
                np.full(8, 4096),
            ]).astype(np.int32)
            rn_coords_full = np.vstack([extra_coords, ph_coords[::-1]])
            rn_feats_full = rng.normal(scale=0.4, size=(16, 2048)).astype(np.float32)
            rn_feats_full[8:, :n_genes] += latent[None, :] * 0.4
            rn_feats_full[:8, :] += 50.0  # Decoy signal outside Phikon coords

            _write_h5(ph_dir / f"{stem}.h5", ph_feats, ph_coords, attrs={"backbone": "owkin/phikon"})
            _write_h5(dn_dir / f"{stem}.h5", dn_feats, ph_coords, attrs={"backbone": "facebook/dinov2-base"})
            _write_h5(rn_dir / f"{stem}.h5", rn_feats_full, rn_coords_full, attrs={"backbone": "resnet50"})

            manifest_rows.append({
                "patient_barcode": pid,
                "slide_stem": stem,
                "wsi_filename": f"{stem}.svs",
                "rna_filename": rna_fn,
                "split": split,
            })

        manifest_csv = tmp_path / "cohort_120_manifest.csv"
        pd.DataFrame(manifest_rows).to_csv(manifest_csv, index=False)

        # 1. Parity stage end-to-end
        report_parity = coad_parity_main([
            "--stage", "parity",
            "--smoke-test",
            "--device", "cpu",
            "--no-resume",
            "--manifest-csv", str(manifest_csv),
            "--expression-dir", str(expr_dir),
            "--phikon-dir", str(ph_dir),
            "--resnet50-dir", str(rn_dir),
            "--dinov2-dir", str(dn_dir),
            "--out-dir", str(out_dir),
            "--n-genes", "14",
        ])

        for expected in (
            "coad120_parity_summary.json",
            "coad120_parity_table.csv",
            "coad120_pairwise_backbone_stats.csv",
            "coad120_test_predictions.npz",
            "sprint3_coad_parity_master.json",
        ):
            assert (out_dir / expected).is_file(), f"Missing parity artifact: {expected}"

        parity_json = json.loads((out_dir / "coad120_parity_summary.json").read_text(encoding="utf-8"))
        assert parity_json["cohort"]["alignment_audit"]["min_patches_per_slide"] == 8
        assert parity_json["cohort"]["alignment_audit"]["max_patches_per_slide"] == 8
        assert parity_json["cohort"]["alignment_audit"]["total_patches"] == 160
        assert parity_json["genes"]["n_genes"] == 14

        parity_tbl = pd.read_csv(out_dir / "coad120_parity_table.csv")
        assert len(parity_tbl) == 21
        assert set(parity_tbl["backbone"]) == set(BACKBONE_ORDER)
        assert set(parity_tbl["model"]) == set(PARITY_MODELS)
        for col in ("median_pearson_r", "mean_r2", "pct_r2_gt_0", "median_mse", "median_ols_slope", "boot_ci95_low", "boot_ci95_high"):
            assert np.isfinite(parity_tbl[col].to_numpy(dtype=float)).all()

        for bb in BACKBONE_ORDER:
            for model_name in PARITY_MODELS:
                gene_csv = out_dir / f"{bb}_{model_name}_gene_evaluations.csv"
                assert gene_csv.is_file(), f"Missing gene eval CSV: {gene_csv}"
                gdf = pd.read_csv(gene_csv)
                assert len(gdf) == 14
                assert {"pearson_r", "pearson_q", "spearman_rho", "spearman_q", "significant_fdr"}.issubset(gdf.columns)

        swap_tbl = pd.read_csv(out_dir / "coad120_pairwise_backbone_stats.csv")
        # 7 models * 3 backbone pairs + 3 backbones * edge_aware_vs_ridge_cv = 24
        assert len(swap_tbl) == 24
        assert set(swap_tbl["comparison"]) == {
            "phikon_vs_dinov2",
            "phikon_vs_resnet50",
            "dinov2_vs_resnet50",
            "edge_aware_vs_ridge_cv",
        }
        assert np.isfinite(swap_tbl["swap_p_value"].to_numpy(dtype=float)).all()
        assert np.isfinite(swap_tbl["delta_median_r"].to_numpy(dtype=float)).all()
        assert "parity" in report_parity

        # 2. 5-fold TSS-disjoint GroupKFold stage end-to-end
        coad_parity_main([
            "--stage", "group_kfold",
            "--smoke-test",
            "--device", "cpu",
            "--no-resume",
            "--manifest-csv", str(manifest_csv),
            "--expression-dir", str(expr_dir),
            "--phikon-dir", str(ph_dir),
            "--resnet50-dir", str(rn_dir),
            "--dinov2-dir", str(dn_dir),
            "--out-dir", str(out_dir),
            "--n-genes", "14",
        ])

        assert (out_dir / "coad120_group_kfold.json").is_file()
        assert (out_dir / "coad120_group_kfold.csv").is_file()
        gkf_json = json.loads((out_dir / "coad120_group_kfold.json").read_text(encoding="utf-8"))
        assert gkf_json["n_splits"] == 5
        assert len(gkf_json["folds"]) == 5

        for fold in gkf_json["folds"]:
            tr_tss = set(fold["inner_train_tss"])
            va_tss = set(fold["inner_val_tss"])
            te_tss = set(fold["held_out_tss"])
            assert tr_tss and va_tss and te_tss
            assert tr_tss.isdisjoint(va_tss)
            assert tr_tss.isdisjoint(te_tss)
            assert va_tss.isdisjoint(te_tss)
            assert set(fold["results_by_backbone"].keys()) == set(BACKBONE_ORDER)
            for bb in BACKBONE_ORDER:
                assert set(fold["results_by_backbone"][bb].keys()) == set(GROUP_KFOLD_MODELS)

        gkf_tbl = pd.read_csv(out_dir / "coad120_group_kfold.csv")
        assert len(gkf_tbl) == 5 * 3 * 3
        assert np.isfinite(gkf_tbl["median_pearson_r"].to_numpy(dtype=float)).all()
        assert np.isfinite(gkf_tbl["median_ols_slope"].to_numpy(dtype=float)).all()

        # Verify GroupKFold cache resume works cleanly
        coad_parity_main([
            "--stage", "group_kfold",
            "--smoke-test",
            "--device", "cpu",
            "--manifest-csv", str(manifest_csv),
            "--expression-dir", str(expr_dir),
            "--phikon-dir", str(ph_dir),
            "--resnet50-dir", str(rn_dir),
            "--dinov2-dir", str(dn_dir),
            "--out-dir", str(out_dir),
            "--n-genes", "14",
        ])
