#!/usr/bin/env python3
"""
Comprehensive unit and end-to-end CLI tests for the modular tissue-agnostic
``pathotx`` package (PathoTx-Bench).
"""

from __future__ import annotations

import gzip
import json
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, List

import h5py
import numpy as np
import pandas as pd
from PIL import Image
import pytest
import tifffile
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from pathotx.cli import main as pathotx_main
from pathotx.config import (
    BenchmarkConfig,
    load_panel_presets,
    load_qc_presets,
    resolve_qc_config,
)
from pathotx.io.bags import read_bag, resolve_bag_path, write_bag
from pathotx.io.expression import (
    apply_expression_transform,
    filter_by_biotype,
    load_combined_expression_matrix,
    load_expression_for_samplesheet,
    select_top_variable_genes,
)
from pathotx.io.importers.tcga import import_tcga_to_samplesheet
from pathotx.io.samplesheet import load_and_validate_samplesheet
from pathotx.io.wsi import (
    WSIReader,
    compute_tissue_mask,
    extract_candidate_coords,
    is_patch_valid,
    resolve_mpp,
    spatial_grid_subsample,
)
from pathotx.pipeline import evaluate_predictions, run_generic_ntp


def _make_rgb_tif(path: Path, arr: np.ndarray, *, description: str = "", resolution: tuple | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    kwargs: Dict[str, object] = {}
    if description:
        kwargs["description"] = description
    if resolution is not None:
        kwargs["resolution"] = resolution
        kwargs["resolutionunit"] = "CENTIMETER"
    tifffile.imwrite(str(path), arr.astype(np.uint8), **kwargs)
    return path


def _make_star_tsv(path: Path, tpm_values: Dict[str, float]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# gene-model: GENCODE v36",
        "gene_id\tgene_name\tgene_type\tunstranded\ttpm_unstranded",
        "N_unmapped\t\t\t500\t",
        "N_multimapping\t\t\t200\t",
        "N_noFeature\t\t\t100\t",
        "N_ambiguous\t\t\t50\t",
    ]
    for idx, (gid, tpm) in enumerate(tpm_values.items()):
        gtype = "IG_C_gene" if gid == "IGKC" else ("lncRNA" if gid.startswith("LINC") else "protein_coding")
        lines.append(f"ENSG{idx + 1:011d}.1\t{gid}\t{gtype}\t{int(tpm * 10)}\t{tpm:.4f}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


class TestPresetsAndConfig:
    def test_bundled_qc_and_panel_presets_load(self):
        qc_presets = load_qc_presets()
        assert set(qc_presets.keys()) == {
            "standard_he",
            "clear_or_mucinous",
            "aerated_or_papillary",
            "biopsy_small",
            "pigment_safe",
        }
        assert qc_presets["clear_or_mucinous"].blur_laplacian_min == pytest.approx(25.0)
        assert qc_presets["clear_or_mucinous"].fill_holes is True
        assert qc_presets["clear_or_mucinous"].use_optical_density is True
        assert qc_presets["clear_or_mucinous"].dark_nuclei_check is True

        assert qc_presets["aerated_or_papillary"].tissue_threshold == pytest.approx(0.06)
        assert qc_presets["aerated_or_papillary"].closing_radius >= 9
        assert qc_presets["aerated_or_papillary"].preserve_pigment is True

        assert qc_presets["biopsy_small"].adaptive_thumbnail is True
        assert qc_presets["biopsy_small"].thumbnail_max_dim >= 2048
        assert qc_presets["biopsy_small"].min_patches == 1
        assert qc_presets["biopsy_small"].min_object_size <= 100

        assert qc_presets["pigment_safe"].stain_norm is False
        assert qc_presets["pigment_safe"].ink_saturation_min >= 195

        panels = load_panel_presets(selected_organs=["lung", "kidney"])
        assert len(panels.core_domains) == 6
        assert {
            "colorectal",
            "breast",
            "lung",
            "kidney",
            "liver",
            "pancreas",
            "prostate",
            "melanoma",
            "cns_glioma",
            "normal_atlas",
        }.issubset(panels.organ_modules.keys())
        curated = panels.get_curated_genes()
        assert {"CD8A", "MKI67", "COL1A1", "VEGFA", "TP53", "PDCD1", "NKX2-1", "PAX8"}.issubset(curated)

    def test_config_roundtrip_and_qc_override(self, tmp_path):
        cfg = BenchmarkConfig.from_dict(
            {
                "qc": {"preset": "clear_or_mucinous", "tissue_threshold": 0.09},
                "panels": ["melanoma"],
                "expression": {"transform": "cpm_log2_p1"},
            }
        )
        assert cfg.qc.preset == "clear_or_mucinous"
        assert cfg.qc.tissue_threshold == pytest.approx(0.09)
        assert cfg.qc.blur_laplacian_min == pytest.approx(25.0)
        assert cfg.expr_transform == "cpm_log2_p1"
        saved = cfg.save_yaml(tmp_path / "bench.yaml")
        reloaded = BenchmarkConfig.from_yaml(saved)
        assert reloaded.qc.preset == "clear_or_mucinous"
        assert reloaded.panels.selected_organs == ["melanoma"]


class TestSamplesheetOpaqueIDs:
    def test_opaque_ids_multi_slide_and_paired_prep_detection(self, tmp_path):
        slides = []
        for idx, (pid, smp, sid, prep, site, tissue) in enumerate(
            [
                ("CPTAC-C3L-001", "C3L-001-S1", "C3L-001-FFPE-1", "ffpe", "CPTAC_SITE_1", "kidney"),
                ("CPTAC-C3L-001", "C3L-001-S1", "C3L-001-FRZ-1", "frozen", "CPTAC_SITE_1", "kidney"),
                ("GTEX-1117F", "GTEX-1117F-0226", "GTEX-1117F-SL1", "frozen", "GTEX_B1", "lung"),
                ("GTEX-1117F", "GTEX-1117F-0226", "GTEX-1117F-SL2", "frozen", "GTEX_B1", "lung"),
                ("HOSP_0042", "SMP_0042_A", "SLD_0042_A", "ffpe", "HOSP_Z", "breast"),
            ]
        ):
            s_path = _make_rgb_tif(tmp_path / f"{sid}.tif", np.full((64, 64, 3), 180 + idx))
            slides.append(
                {
                    "patient_id": pid,
                    "sample_id": smp,
                    "slide_id": sid,
                    "slide_path": str(s_path),
                    "cohort_id": "mixed_non_tcga",
                    "tissue_type": tissue,
                    "specimen_prep": prep,
                    "tissue_state": "tumor",
                    "site_id": site,
                    "mpp": 0.5,
                }
            )
        mat_path = tmp_path / "expr.tsv"
        pd.DataFrame(
            {
                "gene_id": ["CD8A", "MKI67"],
                "CPTAC-C3L-001": [10.0, 20.0],
                "GTEX-1117F": [5.0, 8.0],
                "HOSP_0042": [14.0, 30.0],
            }
        ).to_csv(mat_path, sep="\t", index=False)

        sheet_path = tmp_path / "samplesheet.csv"
        pd.DataFrame(slides).to_csv(sheet_path, index=False)

        df, report = load_and_validate_samplesheet(sheet_path, expr_matrix_path=mat_path, verify_files=True, require_expr=True)
        assert report.n_rows == 5
        assert report.n_patients == 3
        assert set(df["patient_id"]) == {"CPTAC-C3L-001", "GTEX-1117F", "HOSP_0042"}
        assert set(report.multi_slide_patients) == {"CPTAC-C3L-001", "GTEX-1117F"}
        assert report.paired_specimen_prep_patients == ["CPTAC-C3L-001"]
        assert report.has_paired_specimen_prep is True
        assert report.expr_mode == "combined_matrix"

    def test_fail_fast_missing_files_and_split_leakage(self, tmp_path):
        sheet_path = tmp_path / "bad_sheet.csv"
        pd.DataFrame(
            [
                {
                    "patient_id": "HOSP_0042",
                    "sample_id": "S1",
                    "slide_id": "SL1",
                    "slide_path": str(tmp_path / "nonexistent.svs"),
                }
            ]
        ).to_csv(sheet_path, index=False)
        with pytest.raises(FileNotFoundError):
            load_and_validate_samplesheet(sheet_path, verify_files=True)

        # Conflicting splits for same patient must fail fast
        s1 = _make_rgb_tif(tmp_path / "a.tif", np.full((32, 32, 3), 120))
        s2 = _make_rgb_tif(tmp_path / "b.tif", np.full((32, 32, 3), 120))
        conflict_path = tmp_path / "conflict.csv"
        pd.DataFrame(
            [
                {"patient_id": "CPTAC-C3L-001", "sample_id": "S1", "slide_id": "SL1", "slide_path": str(s1), "split": "train"},
                {"patient_id": "CPTAC-C3L-001", "sample_id": "S1", "slide_id": "SL2", "slide_path": str(s2), "split": "test"},
            ]
        ).to_csv(conflict_path, index=False)
        with pytest.raises(ValueError, match="multiple splits"):
            load_and_validate_samplesheet(conflict_path, verify_files=True)


class TestExpressionIngestionAndZeroLeakage:
    def test_gct_gz_and_transforms_and_train_only_variance(self, tmp_path):
        # Write GTEx-format .gct.gz
        gct_path = tmp_path / "gtex_test.gct.gz"
        gct_lines = [
            "#1.2",
            "4\t4",
            "Name\tDescription\tGTEX-1117F\tGTEX-2222G\tCPTAC-C3L-001\tHOSP_0042",
            "ENSG00000153563.1\tCD8A\t10.0\t12.0\t20.0\t10.0",
            "ENSG00000148773.1\tMKI67\t2.0\t100.0\t50.0\t10.0",
            "ENSG00000000001.1\tLOW_TRAIN_HIGH_TEST\t5.0\t5.0\t5.0\t99999.0",
            "N_unmapped\tN_unmapped\t1\t1\t1\t1",
        ]
        with gzip.open(gct_path, "wt", encoding="utf-8") as fh:
            fh.write("\n".join(gct_lines) + "\n")

        expr_raw, meta = load_combined_expression_matrix(gct_path)
        assert "N_unmapped" not in expr_raw.index
        assert expr_raw.shape == (3, 4)
        assert meta.loc["ENSG00000153563.1", "gene_name"] == "CD8A"

        # Check explicit transforms
        log2_df = apply_expression_transform(expr_raw, "log2_p1")
        assert log2_df.loc["ENSG00000153563.1", "GTEX-1117F"] == pytest.approx(np.log2(11.0), rel=1e-5)

        cpm_df = apply_expression_transform(expr_raw, "cpm_log2_p1")
        col_sum = expr_raw["GTEX-1117F"].sum()
        expected_cpm = np.log2((10.0 / col_sum) * 1e6 + 1.0)
        assert cpm_df.loc["ENSG00000153563.1", "GTEX-1117F"] == pytest.approx(expected_cpm, rel=1e-5)

        id_df = apply_expression_transform(expr_raw, "identity")
        assert id_df.loc["ENSG00000153563.1", "GTEX-1117F"] == pytest.approx(10.0)

        # Zero-leakage test: LOW_TRAIN_HIGH_TEST has 0 variance in train (GTEX-1117F, GTEX-2222G, CPTAC-C3L-001)
        # and huge variance only via test sample HOSP_0042! Must NOT be chosen in top-2!
        sel_df, _, _ = select_top_variable_genes(
            log2_df,
            train_patient_ids=["GTEX-1117F", "GTEX-2222G", "CPTAC-C3L-001"],
            n_genes=2,
            gene_meta=meta,
        )
        assert list(sel_df.index) == ["ENSG00000148773.1", "ENSG00000153563.1"]
        assert "ENSG00000000001.1" not in sel_df.index

    def test_star_tsv_and_biotype_filter_with_igkc(self, tmp_path):
        s_path = _make_rgb_tif(tmp_path / "s1.tif", np.full((32, 32, 3), 150))
        e1 = _make_star_tsv(tmp_path / "p1.tsv", {"CD8A": 15.0, "IGKC": 300.0, "LINC001": 500.0})
        e2 = _make_star_tsv(tmp_path / "p2.tsv", {"CD8A": 5.0, "IGKC": 20.0, "LINC001": 900.0})
        sheet = tmp_path / "sheet.csv"
        pd.DataFrame(
            [
                {"patient_id": "P1", "sample_id": "S1", "slide_id": "SL1", "slide_path": str(s_path), "expr_path": str(e1)},
                {"patient_id": "P2", "sample_id": "S2", "slide_id": "SL2", "slide_path": str(s_path), "expr_path": str(e2)},
            ]
        ).to_csv(sheet, index=False)
        df_sheet, _ = load_and_validate_samplesheet(sheet, verify_files=True, require_expr=True)
        expr_df, meta_df = load_expression_for_samplesheet(df_sheet, transform="log2_p1")
        assert not any(str(g).startswith("N_") for g in expr_df.index)

        filtered, _ = filter_by_biotype(
            expr_df, meta_df, allowed_biotypes=["protein_coding"], force_include_genes=["IGKC"]
        )
        kept_names = set(meta_df.loc[filtered.index, "gene_name"])
        assert kept_names == {"CD8A", "IGKC"}
        assert "LINC001" not in kept_names


class TestWSIQCAndBags:
    def test_canonical_and_legacy_h5_bags(self, tmp_path):
        feats = np.random.RandomState(0).randn(5, 16).astype(np.float32)
        coords_px = np.array([[0, 0], [512, 0], [0, 512], [512, 512], [1024, 512]], dtype=np.int32)
        coords_um = coords_px.astype(np.float32) * 0.25
        canon_path = tmp_path / "SLIDE_1.h5"
        write_bag(
            canon_path,
            feats,
            coords_px,
            coords_um=coords_um,
            slide_id="SLIDE_1",
            backbone="phikon",
            mpp=0.25,
            tile_um=128.0,
            qc_preset="clear_or_mucinous",
        )
        bag = read_bag(resolve_bag_path(tmp_path, "SLIDE_1"))
        assert bag.coords_px.dtype == np.int32
        assert bag.coords_um.dtype == np.float32
        assert np.allclose(bag.coords_um, coords_um)
        assert bag.mpp == pytest.approx(0.25)
        assert bag.tile_um == pytest.approx(128.0)
        assert bag.qc_preset == "clear_or_mucinous"

        # Legacy bag fallback with `coordinates` and `coords`
        for leg_key in ("coordinates", "coords"):
            leg_path = tmp_path / "slide_features" / f"LEGACY_{leg_key}.h5"
            leg_path.parent.mkdir(parents=True, exist_ok=True)
            with h5py.File(leg_path, "w") as hf:
                hf.create_dataset("features", data=feats)
                hf.create_dataset(leg_key, data=coords_px)
                hf.attrs["mpp_x"] = 0.5
            leg_bag = read_bag(resolve_bag_path(tmp_path, f"LEGACY_{leg_key}"))
            assert np.allclose(leg_bag.coords_um, coords_px * 0.5)

    def test_wsi_reader_pyramid_and_mpp_cascade(self, tmp_path):
        # Multi-page TIFF pyramid
        lvl0 = np.full((256, 256, 3), 200, dtype=np.uint8)
        lvl1 = np.full((128, 128, 3), 200, dtype=np.uint8)
        pyr_path = tmp_path / "pyr.tif"
        with tifffile.TiffWriter(str(pyr_path)) as tif:
            tif.write(lvl0, subifds=1, description="Aperio Image |MPP = 0.25|AppMag = 40")
            tif.write(lvl1, subfiletype=1)

        with WSIReader(pyr_path) as reader:
            assert reader.dimensions == (256, 256)
            assert reader.get_best_level_for_downsample(2.0) in (0, 1)
            patch = reader.read_region((0, 0), 0, (64, 64))
            assert patch.size == (64, 64)

            # Cascade step 1: samplesheet overrides everything
            mpp_ss, src_ss = resolve_mpp(reader, samplesheet_mpp=0.40)
            assert (mpp_ss, src_ss) == (pytest.approx(0.40), "samplesheet")

            # Cascade step 3: Aperio ImageDescription MPP
            mpp_ap, src_ap = resolve_mpp(reader, samplesheet_mpp=None)
            assert (mpp_ap, src_ap) == (pytest.approx(0.25), "tiff_aperio")

        # Cascade step 4 & 5: 10 / obj -> fallback_mpp
        obj_path = _make_rgb_tif(tmp_path / "obj.tif", lvl0, description="AppMag = 20")
        with WSIReader(obj_path) as r_obj:
            mpp_obj, src_obj = resolve_mpp(r_obj)
            assert (mpp_obj, src_obj) == (pytest.approx(0.5), "objective_power")

        plain_path = _make_rgb_tif(tmp_path / "plain.tif", lvl0)
        with WSIReader(plain_path) as r_plain:
            mpp_fb, src_fb = resolve_mpp(r_plain, fallback_mpp=0.75)
            assert (mpp_fb, src_fb) == (pytest.approx(0.75), "fallback")

    def test_all_five_qc_presets_and_no_warnings(self, tmp_path):
        rng = np.random.default_rng(7)
        # 1. Clear-cell / mucinous patch: mostly pale cytoplasm (gray~238) + sparse crisp dark nuclei
        clear_patch = np.full((128, 128, 3), 240, dtype=np.uint8)
        for y in range(16, 112, 24):
            for x in range(16, 112, 24):
                clear_patch[y : y + 4, x : x + 4] = [70, 40, 110]
        assert is_patch_valid(clear_patch, resolve_qc_config("clear_or_mucinous")) is True
        assert is_patch_valid(clear_patch, resolve_qc_config("standard_he")) is False

        # 2. Aerated / papillary: thin dark alveolar septa surrounding huge white airspaces
        lung_img = np.full((256, 256, 3), 252, dtype=np.uint8)
        for y in range(20, 240, 28):
            lung_img[y : y + 3, 20:236] = [170, 120, 160]
        for x in range(20, 240, 28):
            lung_img[20:236, x : x + 3] = [170, 120, 160]
        lung_tif = _make_rgb_tif(tmp_path / "lung.tif", lung_img)
        with warnings.catch_warnings(record=True) as rec_w:
            warnings.simplefilter("always")
            with WSIReader(lung_tif) as r_lung:
                coords_lung = extract_candidate_coords(
                    r_lung, resolve_qc_config("aerated_or_papillary"), read_size_px=64, step_px=64
                )
        assert len(coords_lung) > 0
        assert not [w for w in rec_w if issubclass(w.category, FutureWarning)]

        # 3. Biopsy small: thin 18px strip on large white background
        biopsy_img = np.full((256, 256, 3), 252, dtype=np.uint8)
        biopsy_img[118:136, 30:226] = rng.integers(90, 170, size=(18, 196, 3), dtype=np.uint8)
        biopsy_tif = _make_rgb_tif(tmp_path / "biopsy.tif", biopsy_img)
        qc_bio = resolve_qc_config("biopsy_small")
        with WSIReader(biopsy_tif) as r_bio:
            mask_bio, _, _ = compute_tissue_mask(r_bio, qc_bio)
            assert mask_bio.any()
            coords_bio = extract_candidate_coords(r_bio, qc_bio, read_size_px=64, step_px=64)
            assert len(coords_bio) >= 1

        # 4. Pigment safe: brown melanin preserved, hyper-saturated blue surgical pen ink rejected
        melanin_patch = np.full((64, 64, 3), [130, 85, 55], dtype=np.uint8)
        melanin_patch[::4, ::4] = [60, 35, 20]
        ink_patch = np.full((64, 64, 3), [0, 30, 235], dtype=np.uint8)  # pure saturated blue ink
        qc_pig = resolve_qc_config("pigment_safe")
        assert qc_pig.stain_norm is False
        assert is_patch_valid(melanin_patch, qc_pig) is True
        assert is_patch_valid(ink_patch, qc_pig) is False

    def test_2d_spatial_grid_subsampling_covers_all_quadrants(self):
        xs, ys = np.meshgrid(np.arange(0, 1000, 50), np.arange(0, 1000, 50))
        coords = np.stack([xs.ravel(), ys.ravel()], axis=1)  # 400 patches across 1000x1000
        idx = spatial_grid_subsample(coords, max_patches=32, seed=42)
        assert len(idx) == 32
        sub = coords[idx]
        # Verify all 4 quadrants (x<500/x>=500 x y<500/y>=500) have multiple patches
        assert np.sum((sub[:, 0] < 500) & (sub[:, 1] < 500)) >= 4
        assert np.sum((sub[:, 0] >= 500) & (sub[:, 1] < 500)) >= 4
        assert np.sum((sub[:, 0] < 500) & (sub[:, 1] >= 500)) >= 4
        assert np.sum((sub[:, 0] >= 500) & (sub[:, 1] >= 500)) >= 4


class TestStatsModelsAndImporters:
    def test_one_sided_and_constant_predictions(self):
        # Negative correlation must NOT be marked significant and constant must be r=0.0
        n_samp = 20
        targets = np.column_stack(
            [
                np.linspace(0, 10, n_samp),
                np.linspace(0, 10, n_samp),
                np.linspace(0, 10, n_samp),
            ]
        )
        preds = np.column_stack(
            [
                np.linspace(0, 10, n_samp),   # strong positive
                np.linspace(10, 0, n_samp),   # strong negative (anti-correlated!)
                np.ones(n_samp) * 3.0,        # collapsed constant
            ]
        )
        df = evaluate_predictions(
            preds,
            targets,
            genes=["G_POS", "G_NEG", "G_CONST"],
            gene_names=["G_POS", "G_NEG", "G_CONST"],
            gene_types=["protein_coding"] * 3,
        )
        assert len(df) == 3
        assert df.loc[0, "pearson_r"] == pytest.approx(1.0)
        assert df.loc[0, "significant_fdr"] == True  # noqa: E712
        assert df.loc[1, "pearson_r"] == pytest.approx(-1.0)
        assert df.loc[1, "pearson_p"] > 0.5
        assert df.loc[1, "significant_fdr"] == False  # noqa: E712
        assert df.loc[2, "pearson_r"] == pytest.approx(0.0)
        assert df.loc[2, "spearman_rho"] == pytest.approx(0.0)

    def test_tiny_n_bags_forward_across_canonical_deep_models(self):
        from pathotx.pipeline import _forward_deep, _import_canonical_models, _instantiate_deep_model

        models_lib = _import_canonical_models()
        device = torch.device("cpu")
        fdim, n_genes = 32, 10
        for m_name in (
            "gated_attention_mil",
            "foundation_lora_adapter",
            "patch_gcn_network",
            "edge_aware_transformer",
            "m2ost_transformer",
            "cross_modal_transformer",
        ):
            model, _ = _instantiate_deep_model(m_name, fdim, n_genes, models_lib)
            for n_p in (1, 2, 3):
                feats = [torch.randn(n_p, fdim), torch.randn(n_p, fdim)]
                coords = [torch.rand(n_p, 2) * 4.0, torch.rand(n_p, 2) * 4.0]
                sids = [torch.zeros(n_p, dtype=torch.long), torch.arange(n_p, dtype=torch.long) % 2]
                out = _forward_deep(model, feats, coords, sids, device, models_lib)
                assert out.shape == (2, n_genes)
                assert torch.isfinite(out).all()

    def test_isolated_tcga_importer(self, tmp_path):
        wsi_dir = tmp_path / "wsi"
        expr_dir = tmp_path / "expr"
        wsi_dir.mkdir()
        expr_dir.mkdir()
        w1 = "TCGA-AA-3514-01Z-00-DX1.uuid1.svs"
        w2 = "TCGA-AA-3514-01A-01-TS1.uuid2.svs"
        r1 = "rna1.tsv"
        (wsi_dir / w1).write_bytes(b"svs1")
        (wsi_dir / w2).write_bytes(b"svs2")
        _make_star_tsv(expr_dir / r1, {"CD8A": 12.0})

        map_csv = tmp_path / "tcga_map.csv"
        pd.DataFrame(
            [
                {
                    "wsi_filename": w1,
                    "patient_barcode": "TCGA-AA-3514",
                    "wsi_sample_barcode": "TCGA-AA-3514-01Z",
                    "sample_type_wsi": "Primary Tumor",
                    "rna_filename": r1,
                    "rna_sample_barcode": "TCGA-AA-3514-01A",
                    "sample_type_rna": "Primary Tumor",
                },
                {
                    "wsi_filename": w2,
                    "patient_barcode": "TCGA-AA-3514",
                    "wsi_sample_barcode": "TCGA-AA-3514-01A",
                    "sample_type_wsi": "Primary Tumor",
                    "rna_filename": r1,
                    "rna_sample_barcode": "TCGA-AA-3514-01A",
                    "sample_type_rna": "Primary Tumor",
                },
                {
                    "wsi_filename": "TCGA-AA-3514-11A-01-TS1.bad.svs",
                    "patient_barcode": "TCGA-AA-3514",
                    "wsi_sample_barcode": "TCGA-AA-3514-11A",
                    "sample_type_wsi": "Solid Tissue Normal",
                    "rna_filename": r1,
                    "rna_sample_barcode": "TCGA-AA-3514-01A",
                    "sample_type_rna": "Primary Tumor",
                },
            ]
        ).to_csv(map_csv, index=False)

        out_csv = tmp_path / "samplesheet.csv"
        out_df = import_tcga_to_samplesheet(map_csv, wsi_dir, expr_dir, out_csv)
        assert len(out_df) == 2
        assert set(out_df["specimen_prep"]) == {"ffpe", "frozen"}
        assert set(out_df["site_id"]) == {"AA"}
        assert set(out_df["tissue_state"]) == {"primary_tumor"}

    def test_generic_multi_hot_ntp(self):
        rng = np.random.default_rng(11)
        genes = [f"G{i}" for i in range(12)]
        pts = [f"PT_{i}" for i in range(8)]
        X = rng.normal(5.0, 0.2, size=(12, 8))
        # PT_0..3 high in subtype A (G0..G4), PT_4..7 high in subtype B (G3..G9; G3,G4 multi-hot!)
        X[:5, :4] += 3.0
        X[3:10, 4:] += 3.0
        expr_df = pd.DataFrame(X, index=genes, columns=pts)

        tpl_rows = [{"gene_id": f"G{i}", "subtype_class": "CLASS_A"} for i in range(5)] + [
            {"gene_id": f"G{i}", "subtype_class": "CLASS_B"} for i in range(3, 10)
        ]
        tpl_df = pd.DataFrame(
            [{"gene_id": r["gene_id"], "gene_symbol": r["gene_id"], "subtype_class": r["subtype_class"]} for r in tpl_rows]
        )
        calls = run_generic_ntp(expr_df, tpl_df, n_perm=100, fdr_threshold=0.2, seed=42)
        assert list(calls.loc[pts[:4], "nearest_subtype"]) == ["CLASS_A"] * 4
        assert list(calls.loc[pts[4:], "nearest_subtype"]) == ["CLASS_B"] * 4


class TestEndToEndCLIChain:
    def test_full_11_step_cli_chain_and_zero_leakage_bag_stats(self, tmp_path):
        syn_dir = tmp_path / "synthetic"
        t0 = time.perf_counter()
        rc = pathotx_main(["make-synthetic", "--out-dir", str(syn_dir), "--n-patients", "12", "--seed", "42"])
        elapsed_syn = time.perf_counter() - t0
        assert rc == 0
        assert elapsed_syn < 5.0  # runs well under 2s in practice

        sheet = syn_dir / "samplesheet.csv"
        cfg_path = syn_dir / "config.yaml"
        tpl_path = syn_dir / "templates.tsv"

        val_json = tmp_path / "validate.json"
        splits_dir = tmp_path / "splits"
        expr_dir = tmp_path / "expr"
        bags_dir = tmp_path / "bags"
        stats_json = tmp_path / "bag_stats.json"
        preds_dir = tmp_path / "preds"
        audit_dir = tmp_path / "audit"
        bio_dir = tmp_path / "biology"
        sub_dir = tmp_path / "subtype"
        rep_dir = tmp_path / "report"

        # 1. validate
        assert pathotx_main(["validate", "--samplesheet", str(sheet), "--config", str(cfg_path), "--out", str(val_json)]) == 0
        val_data = json.loads(val_json.read_text(encoding="utf-8"))
        assert val_data["has_paired_specimen_prep"] is True
        assert val_data["n_patients"] == 12
        assert val_data["n_slides"] == 24

        # 2. split (patient-disjoint)
        assert pathotx_main(["split", "--samplesheet", str(sheet), "--config", str(cfg_path), "--out-dir", str(splits_dir)]) == 0
        tr_p = set(json.loads((splits_dir / "train_patients.json").read_text()))
        va_p = set(json.loads((splits_dir / "val_patients.json").read_text()))
        te_p = set(json.loads((splits_dir / "test_patients.json").read_text()))
        assert len(tr_p) == 6 and len(va_p) == 3 and len(te_p) == 3
        assert tr_p.isdisjoint(va_p) and tr_p.isdisjoint(te_p) and va_p.isdisjoint(te_p)

        # 3. prepare-expr
        assert pathotx_main(["prepare-expr", "--samplesheet", str(sheet), "--splits-dir", str(splits_dir), "--config", str(cfg_path), "--out-dir", str(expr_dir)]) == 0
        assert (expr_dir / "expression_matrix.tsv").is_file()

        # 4. extract (synthetic backbone)
        assert pathotx_main(["extract", "--samplesheet", str(sheet), "--config", str(cfg_path), "--out-dir", str(bags_dir), "--backbone", "synthetic"]) == 0
        first_bag = read_bag(bags_dir / "SYN-PT-001_ffpe.h5")
        assert first_bag.feature_dim == 64
        assert first_bag.coords_um.shape[1] == 2

        # 5. bag-stats (verify STRICTLY train-only patch-level mean/std!)
        assert pathotx_main(["bag-stats", "--samplesheet", str(sheet), "--splits-dir", str(splits_dir), "--bags-dir", str(bags_dir), "--out", str(stats_json)]) == 0
        stats_data = json.loads(stats_json.read_text(encoding="utf-8"))
        assert stats_data["computation_scope"] == "train_patches_only"

        # Compute exact patch-level stats manually on train bags and verify zero leakage from test bags
        train_patches = []
        ss_df = pd.read_csv(sheet, dtype=str)
        for sid in ss_df.loc[ss_df["patient_id"].isin(tr_p), "slide_id"]:
            train_patches.append(read_bag(bags_dir / f"{sid}.h5").features)
        all_tr = np.vstack(train_patches).astype(np.float64)
        assert np.allclose(stats_data["feat_mean"], all_tr.mean(axis=0), atol=1e-4)
        assert np.allclose(stats_data["feat_std"], np.clip(all_tr.std(axis=0), 1e-6, None), atol=1e-4)

        # 6. train-linear
        assert pathotx_main(["train-linear", "--splits-dir", str(splits_dir), "--expr-dir", str(expr_dir), "--bags-dir", str(bags_dir), "--bag-stats", str(stats_json), "--config", str(cfg_path), "--out-dir", str(preds_dir)]) == 0
        assert (preds_dir / "ridge_cv_tuned_gene_evaluations.csv").is_file()

        # 7. train-deep (spatial + MIL)
        for m_name in ("gated_attention_mil", "patch_gcn_network", "edge_aware_transformer"):
            assert pathotx_main(["train-deep", "--model", m_name, "--splits-dir", str(splits_dir), "--expr-dir", str(expr_dir), "--bags-dir", str(bags_dir), "--bag-stats", str(stats_json), "--config", str(cfg_path), "--out-dir", str(preds_dir)]) == 0
            assert (preds_dir / f"{m_name}_gene_evaluations.csv").is_file()
            assert (preds_dir / "checkpoints" / f"{m_name}.pt").is_file()

        # 8. audit (paired Wilcoxon + cross-modality zeroshot/target_norm + 50/50 ensemble)
        assert pathotx_main(["audit", "--splits-dir", str(splits_dir), "--expr-dir", str(expr_dir), "--preds-dir", str(preds_dir), "--samplesheet", str(sheet), "--out-dir", str(audit_dir)]) == 0
        audit_data = json.loads((audit_dir / "audit_summary.json").read_text(encoding="utf-8"))
        assert audit_data["has_paired_specimen_prep"] is True
        assert "ffpe_to_frozen" in audit_data["cross_modality_audit"]
        assert "zeroshot" in audit_data["cross_modality_audit"]["ffpe_to_frozen"]
        assert "target_norm" in audit_data["cross_modality_audit"]["ffpe_to_frozen"]
        assert len(audit_data["ensemble_50_50_audit"]) >= 1

        # 9. biology (6-domain BH-FDR composite_q_value)
        assert pathotx_main(["biology", "--expr-dir", str(expr_dir), "--preds-dir", str(preds_dir), "--config", str(cfg_path), "--out-dir", str(bio_dir)]) == 0
        bio_data = json.loads((bio_dir / "biology_summary.json").read_text(encoding="utf-8"))
        assert bio_data["n_domains"] == 6
        for dom in bio_data["domains"].values():
            assert "composite_q_value" in dom
            assert 0.0 <= dom["composite_q_value"] <= 1.0

        # 10. subtype (generic NTP on true + predicted expression)
        assert pathotx_main(["subtype", "--expr-dir", str(expr_dir), "--template-tsv", str(tpl_path), "--preds-dir", str(preds_dir), "--out-dir", str(sub_dir), "--n-perm", "100"]) == 0
        sub_data = json.loads((sub_dir / "subtype_summary.json").read_text(encoding="utf-8"))
        assert set(sub_data["classes"]) == {"SUBTYPE_IMMUNE", "SUBTYPE_PROLIF", "SUBTYPE_STROMA"}
        assert len(sub_data["predicted_expression_ntp"]) >= 1

        # 11. report
        assert pathotx_main(["report", "--audit-dir", str(audit_dir), "--biology-dir", str(bio_dir), "--subtype-dir", str(sub_dir), "--out-dir", str(rep_dir)]) == 0
        assert (rep_dir / "benchmark_report.json").is_file()
        assert (rep_dir / "benchmark_report.md").is_file()
        assert (rep_dir / "benchmark_report.html").is_file()


class TestSprint1RegressionGuards:
    def test_import_tcga_and_pipeline_isolate_single_tissue_state_per_patient(self, tmp_path):
        from pathotx.pipeline import _build_split_records

        wsi_dir = tmp_path / "wsi"
        expr_dir = tmp_path / "expr"
        bags_dir = tmp_path / "bags"
        splits_dir = tmp_path / "splits"
        wsi_dir.mkdir()
        expr_dir.mkdir()
        bags_dir.mkdir()
        splits_dir.mkdir()

        # Patient P1 has BOTH Solid Tissue Normal (-11A) and Primary Tumor (-01A) slides
        # deliberately ordered with -11A first in mapping CSV
        sids = [
            ("TCGA-AA-1001", "TCGA-AA-1001-11A-01-TS1.svs", "TCGA-AA-1001-11A", "Solid Tissue Normal", "rna_p1_norm.tsv"),
            ("TCGA-AA-1001", "TCGA-AA-1001-01A-01-TS1.svs", "TCGA-AA-1001-01A", "Primary Tumor", "rna_p1_tum.tsv"),
            ("TCGA-AA-1002", "TCGA-AA-1002-01A-01-TS1.svs", "TCGA-AA-1002-01A", "Primary Tumor", "rna_p2_tum.tsv"),
        ]
        rows = []
        for pid, wsi_fn, sb, stype, rna_fn in sids:
            (wsi_dir / wsi_fn).write_bytes(b"svs")
            (expr_dir / rna_fn).write_text("gene_id\tgene_name\tgene_type\ttpm_unstranded\nG1\tG1\tprotein_coding\t1.0\n")
            sid = Path(wsi_fn).stem
            write_bag(
                bags_dir / f"{sid}.h5",
                np.zeros((4, 8), dtype=np.float32),
                np.zeros((4, 2), dtype=np.float32),
                slide_id=sid,
                backbone="synthetic",
                mpp=0.5,
                tile_um=256.0,
            )
            rows.append(
                {
                    "patient_barcode": pid,
                    "slide_id": sid,
                    "wsi_filename": wsi_fn,
                    "wsi_sample_barcode": sb,
                    "sample_type_wsi": stype,
                    "rna_filename": rna_fn,
                    "rna_sample_barcode": sb,
                    "sample_type_rna": stype,
                }
            )
        map_csv = tmp_path / "mapping.csv"
        pd.DataFrame(rows).to_csv(map_csv, index=False)

        out_ss = tmp_path / "samplesheet.csv"
        imported = import_tcga_to_samplesheet(map_csv, wsi_dir, expr_dir, out_ss)
        p1_rows = imported[imported["patient_id"] == "TCGA-AA-1001"]
        assert len(p1_rows) == 1
        assert p1_rows.iloc[0]["tissue_state"] == "primary_tumor"
        assert "11A" not in p1_rows.iloc[0]["slide_id"]

        # Also check pipeline defense-in-depth if fed an unfiltered multi-state split CSV directly
        all_imported = import_tcga_to_samplesheet(map_csv, wsi_dir, expr_dir, tmp_path / "all_ss.csv", one_state_per_patient=False)
        assert len(all_imported[all_imported["patient_id"] == "TCGA-AA-1001"]) == 2
        for sp in ("train", "val", "test"):
            all_imported.to_csv(splits_dir / f"{sp}_samples.csv", index=False)
        expr_df = pd.DataFrame({"TCGA-AA-1001": [1.0, 2.0], "TCGA-AA-1002": [3.0, 4.0]}, index=["G1", "G2"])
        recs = _build_split_records(splits_dir, bags_dir, expr_df)
        p1_rec = [r for r in recs["train"] if r["patient_id"] == "TCGA-AA-1001"][0]
        assert p1_rec["slide_ids"] == ["TCGA-AA-1001-01A-01-TS1"]

    def test_train_linear_supports_random_forest(self, tmp_path):
        from pathotx.pipeline import _fit_and_eval_linear_cohort, _import_canonical_models

        bags_dir = tmp_path / "bags"
        bags_dir.mkdir()
        rng = np.random.default_rng(7)
        records_by_split: Dict[str, List[Dict]] = {"train": [], "val": [], "test": []}
        expr_cols: Dict[str, np.ndarray] = {}
        pids = [f"PT-{i:02d}" for i in range(10)]
        for idx, pid in enumerate(pids):
            sp = "train" if idx < 6 else ("val" if idx < 8 else "test")
            sid = f"{pid}_S1"
            write_bag(
                bags_dir / f"{sid}.h5",
                rng.normal(size=(6, 8)).astype(np.float32),
                np.zeros((6, 2), dtype=np.float32),
                slide_id=sid,
                backbone="synthetic",
                mpp=0.5,
                tile_um=256.0,
            )
            records_by_split[sp].append({"patient_id": pid, "slide_ids": [sid], "bag_paths": [str(bags_dir / f"{sid}.h5")]})
            expr_cols[pid] = rng.normal(size=5).astype(np.float32)

        genes = [f"G{i}" for i in range(5)]
        expr_df = pd.DataFrame(expr_cols, index=genes)
        meta_df = pd.DataFrame({"gene_name": genes, "gene_type": ["protein_coding"] * 5}, index=genes)
        cfg = BenchmarkConfig()
        cfg.train.linear_models = ["random_forest", "mean_predictor"]

        _, eval_dfs, test_preds, summaries, _, _ = _fit_and_eval_linear_cohort(
            records_by_split, expr_df, meta_df, cfg, _import_canonical_models()
        )
        assert "random_forest" in eval_dfs
        assert test_preds["random_forest"].shape == (2, 5)
        assert "median_pearson_r" in summaries["random_forest"]

    def test_run_subtype_does_not_cap_n_perm_at_500(self, tmp_path, monkeypatch):
        from pathotx import pipeline as pl

        expr_dir = tmp_path / "expr"
        preds_dir = tmp_path / "preds"
        out_dir = tmp_path / "subtypes"
        expr_dir.mkdir()
        preds_dir.mkdir()

        genes = [f"G{i}" for i in range(6)]
        pts = [f"P{i}" for i in range(6)]
        rng = np.random.default_rng(1)
        mat = rng.normal(size=(6, 6)).astype(np.float32)
        pd.DataFrame(mat, index=genes, columns=pts).to_csv(expr_dir / "expression_matrix.tsv", sep="\t")
        pd.DataFrame({"gene_id": genes, "gene_name": genes, "gene_type": ["protein_coding"] * 6}).to_csv(
            expr_dir / "gene_metadata.csv", index=False
        )
        tpl_path = tmp_path / "templates.tsv"
        pd.DataFrame({"gene_id": genes, "subtype": ["S1", "S1", "S2", "S2", "S3", "S3"]}).to_csv(tpl_path, sep="\t", index=False)
        np.savez_compressed(
            preds_dir / "ridge_cv_tuned_test_predictions.npz",
            patients=np.asarray(pts),
            genes=np.asarray(genes),
            gene_names=np.asarray(genes),
            gene_types=np.asarray(["protein_coding"] * 6),
            targets=mat.T,
            preds=mat.T,
        )

        seen_n_perms = []
        orig_ntp = pl.run_generic_ntp

        def spy_ntp(*args, **kwargs):
            seen_n_perms.append(kwargs.get("n_perm"))
            return orig_ntp(*args, **kwargs)

        monkeypatch.setattr(pl, "run_generic_ntp", spy_ntp)
        pl.run_subtype(expr_dir, tpl_path, out_dir, preds_dir=preds_dir, n_perm=750, seed=42)
        assert seen_n_perms == [750, 750]
