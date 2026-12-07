#!/usr/bin/env python3
"""
Regression and unit tests for data I/O, WSI tiling, feature extraction,
sample pairing/downloaders, and interactive visualization fixes.
"""

import json
import logging
import os
import sys
import tempfile
import warnings
from pathlib import Path
from unittest.mock import MagicMock, patch

import h5py
import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


# ---------------------------------------------------------------------------
# 1. utils.py tests
# ---------------------------------------------------------------------------

def test_early_stopping_deep_cpu_clone_and_restore():
    from src.utils import EarlyStopping

    model = nn.Linear(4, 2)
    with torch.no_grad():
        model.weight.fill_(1.5)
        model.bias.fill_(0.25)

    es = EarlyStopping(patience=3, restore_best_weights=True)
    # Restore with no checkpoint saved yet must be a safe no-op
    es.restore(model)

    stop = es(1.0, model)
    assert not stop
    assert es.best_weights is not None
    for tensor in es.best_weights.values():
        assert tensor.device.type == "cpu"

    # Mutate model weights in-place after checkpointing
    with torch.no_grad():
        model.weight.fill_(99.0)
        model.bias.fill_(-50.0)

    # Saved best_weights must NOT alias mutated model state
    assert torch.allclose(es.best_weights["weight"], torch.full((2, 4), 1.5))
    assert torch.allclose(es.best_weights["bias"], torch.full((2,), 0.25))

    # Worse loss must not overwrite best_weights
    assert not es(2.0, model)
    assert torch.allclose(es.best_weights["weight"], torch.full((2, 4), 1.5))

    # Restore brings back exact checkpoint values
    es.restore(model)
    assert torch.allclose(model.weight, torch.full((2, 4), 1.5))
    assert torch.allclose(model.bias, torch.full((2,), 0.25))


def test_load_expression_data_prefers_tpm_unstranded_and_falls_back(tmp_path):
    from src.utils import load_expression_data

    # Authentic GENCODE v36 STAR gene counts TSV schema
    star_tsv = tmp_path / "sample.rna_seq.augmented_star_gene_counts.tsv"
    star_tsv.write_text(
        "# gene-model: GENCODE v36\n"
        "gene_id\tgene_name\tgene_type\tunstranded\tstranded_first\tstranded_second\ttpm_unstranded\tfpkm_unstranded\tfpkm_uq_unstranded\n"
        "N_unmapped\t\t\t2333325\t2333325\t2333325\t\t\t\n"
        "N_multimapping\t\t\t2844692\t2844692\t2844692\t\t\t\n"
        "N_noFeature\t\t\t535097\t11656923\t11769315\t\t\t\n"
        "N_ambiguous\t\t\t2134005\t545480\t504128\t\t\t\n"
        "ENSG00000000003.15\tTSPAN6\tprotein_coding\t834\t440\t394\t26.2081\t8.8280\t9.7598\n"
        "ENSG00000000005.6\tTNMD\tprotein_coding\t4\t0\t4\t0.3863\t0.1301\t0.1439\n"
    )

    df_raw = load_expression_data(str(star_tsv), transform="none")
    assert list(df_raw.columns) == ["tpm_unstranded"]
    assert len(df_raw) == 2
    assert "N_unmapped" not in df_raw.index
    assert np.isclose(df_raw.loc["ENSG00000000003.15", "tpm_unstranded"], 26.2081)

    df_log2 = load_expression_data(str(star_tsv), transform="log2_tpm_plus1")
    assert list(df_log2.columns) == ["tpm_unstranded"]
    assert np.isclose(df_log2.loc["ENSG00000000003.15", "tpm_unstranded"], np.log2(26.2081 + 1.0))

    # Fallback when tpm_unstranded is absent (unstranded only)
    legacy_tsv = tmp_path / "legacy_counts.tsv"
    legacy_tsv.write_text(
        "gene_id\tgene_name\tunstranded\n"
        "N_unmapped\tN_unmapped\t12345\n"
        "ENSG000001\tTP53\t500\n"
    )
    df_legacy = load_expression_data(str(legacy_tsv), transform="none")
    assert list(df_legacy.columns) == ["unstranded"]
    assert np.isclose(df_legacy.loc["ENSG000001", "unstranded"], 500.0)


def _write_star_tsv(path: Path, tpm_values: dict):
    lines = [
        "# gene-model: GENCODE v36",
        "gene_id\tgene_name\tgene_type\tunstranded\tstranded_first\tstranded_second\ttpm_unstranded\tfpkm_unstranded\tfpkm_uq_unstranded",
        "N_unmapped\t\t\t100\t50\t50\t\t\t",
    ]
    for gid, val in tpm_values.items():
        tpm_str = "" if val is None or (isinstance(val, float) and np.isnan(val)) else f"{val}"
        lines.append(f"{gid}\t{gid}\tprotein_coding\t9999\t5000\t4999\t{tpm_str}\t1.0\t1.0")
    path.write_text("\n".join(lines) + "\n")


def test_load_and_process_expression_data_uuid_dedup_fillna_and_train_only_stats(tmp_path):
    from src.utils import load_and_process_expression_data

    expr_dir = tmp_path / "expr"
    expr_dir.mkdir()

    # UUID filenames (no TCGA barcode in filename) + one TCGA filename fallback + duplicate patient
    f_p1 = "aaaaaaaa-1111-2222-3333-444444444441.rna_seq.augmented_star_gene_counts.tsv"
    f_p1_dup = "aaaaaaaa-1111-2222-3333-444444444442.rna_seq.augmented_star_gene_counts.tsv"
    f_p2 = "bbbbbbbb-1111-2222-3333-444444444443.rna_seq.augmented_star_gene_counts.tsv"
    f_p3 = "TCGA-AA-0003-01A.tsv"  # Resolved via get_tcga_barcode fallback
    f_p4 = "cccccccc-1111-2222-3333-444444444444.rna_seq.augmented_star_gene_counts.tsv"

    # G_TRAIN_VAR: high variance on train (P1=0, P2=10, P3=20), low variance on test (P4=10)
    # G_TEST_LEAK: tiny variance on train (P1=1, P2=2, P3=3), huge outlier on test (P4=10000)
    # G_NAN: 1 missing value (<50%) that must be imputed with gene median -> 0 NaNs remaining
    _write_star_tsv(expr_dir / f_p1, {"G_TRAIN_VAR": 0.0, "G_TEST_LEAK": 1.0, "G_NAN": 4.0})
    _write_star_tsv(expr_dir / f_p1_dup, {"G_TRAIN_VAR": 999.0, "G_TEST_LEAK": 999.0, "G_NAN": 999.0})
    _write_star_tsv(expr_dir / f_p2, {"G_TRAIN_VAR": 10.0, "G_TEST_LEAK": 2.0, "G_NAN": None})
    _write_star_tsv(expr_dir / f_p3, {"G_TRAIN_VAR": 20.0, "G_TEST_LEAK": 3.0, "G_NAN": 12.0})
    _write_star_tsv(expr_dir / f_p4, {"G_TRAIN_VAR": 10.0, "G_TEST_LEAK": 10000.0, "G_NAN": 8.0})

    paired_df = pd.DataFrame({
        "patient_barcode": ["TCGA-AA-0001", "TCGA-AA-0001", "TCGA-AA-0002", "TCGA-AA-0003", "TCGA-AA-0004"],
        "rna_filename": [f_p1, f_p1_dup, f_p2, "unmatched_name.tsv", f_p4],
    })

    # Verify median fillna & deduplication & log2_tpm_plus1 (no NaNs, 4 unique patient columns)
    df_log = load_and_process_expression_data(
        str(expr_dir),
        paired_df,
        transform="log2_tpm_plus1",
        top_genes=3,
        train_patients=["TCGA-AA-0001", "TCGA-AA-0002", "TCGA-AA-0003"],
    )
    assert df_log.isna().sum().sum() == 0
    assert df_log.shape[1] == 4
    assert len(set(df_log.columns)) == 4
    assert set(df_log.columns) == {"TCGA-AA-0001", "TCGA-AA-0002", "TCGA-AA-0003", "TCGA-AA-0004"}
    # Median of [4.0, 12.0, 8.0] = 8.0 -> log2(8 + 1)
    assert np.isclose(df_log.loc["G_NAN", "TCGA-AA-0002"], np.log2(8.0 + 1.0))

    # Verify train_patients-only zscore AND variance ranking (top_genes=1 picks G_TRAIN_VAR, not G_TEST_LEAK)
    df_z = load_and_process_expression_data(
        str(expr_dir),
        paired_df,
        transform="zscore",
        top_genes=1,
        train_patients=["TCGA-AA-0001", "TCGA-AA-0002", "TCGA-AA-0003"],
    )
    assert list(df_z.index) == ["G_TRAIN_VAR"]
    assert df_z.isna().sum().sum() == 0
    train_vals = df_z.loc["G_TRAIN_VAR", ["TCGA-AA-0001", "TCGA-AA-0002", "TCGA-AA-0003"]].values
    assert np.isclose(train_vals.mean(), 0.0, atol=1e-6)
    assert np.isclose(train_vals.std(ddof=1), 1.0, atol=1e-6)


# ---------------------------------------------------------------------------
# 2. dataset.py tests
# ---------------------------------------------------------------------------

def test_mildataset_sorted_columns_mmap_inferred_dim_and_no_warning(tmp_path):
    from src.dataset import MILDataset, PatchDataset

    features_dir = tmp_path / "features"
    features_dir.mkdir()

    # Non-512 feature dim (768D) stored in features.npy
    feats = np.arange(5 * 768, dtype=np.float32).reshape(5, 768)
    np.save(features_dir / "features.npy", feats)
    pd.DataFrame({"slide_id": ["slide_a", "slide_a", "slide_b", "slide_b", "slide_b"]}).to_csv(
        features_dir / "features_metadata.csv", index=False
    )

    paired_df = pd.DataFrame({
        "standard_barcode": ["TCGA-ZZ-0002", "TCGA-AA-0001", "TCGA-MM-0003"],
        "slide_id": ["slide_b", "slide_a", "slide_missing"],
    })
    # Deliberately unsorted columns
    expr_df = pd.DataFrame({
        "TCGA-ZZ-0002": [2.0, 4.0],
        "TCGA-MM-0003": [3.0, 6.0],
        "TCGA-AA-0001": [1.0, 2.0],
    }, index=["G1", "G2"])

    ds = MILDataset(paired_df, str(features_dir), expr_df, patches_per_slide=4)

    # Deterministic sorted column order
    assert list(ds.expression_data.columns) == ["TCGA-AA-0001", "TCGA-MM-0003", "TCGA-ZZ-0002"]
    assert ds.feature_dim == 768

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        sample_0 = ds[0]
        sample_1 = ds[1]
        with pytest.raises((FileNotFoundError, KeyError, ValueError)):
            _ = ds[2]

    non_writable_warnings = [w for w in caught if "not writable" in str(w.message)]
    assert len(non_writable_warnings) == 0
    assert isinstance(ds._mmap_features, np.memmap)
    assert sample_0["features"].shape[1] == 768
    assert sample_1["features"].shape[1] == 768

    # Also verify HDF5 feature_dim inference (2048D)
    h5_root = tmp_path / "h5_features"
    h5_sub = h5_root / "slide_features"
    h5_sub.mkdir(parents=True)
    with h5py.File(h5_sub / "slide_a.h5", "w") as hf:
        hf.create_dataset("features", data=np.ones((3, 2048), dtype=np.float32))
    ds_h5 = MILDataset(
        paired_df.iloc[:1].assign(slide_id="slide_a", standard_barcode="TCGA-AA-0001"),
        str(h5_root),
        expr_df[["TCGA-AA-0001"]],
    )
    assert ds_h5.feature_dim == 2048

    # PatchDataset fails fast on missing files and resizes real PNGs to custom input_size
    pds_missing = PatchDataset(
        [str(tmp_path / "does_not_exist.png")],
        transform=transforms.ToTensor(),
        input_size=299,
    )
    with pytest.raises((FileNotFoundError, KeyError, ValueError)):
        _ = pds_missing[0]

    real_patch_png = tmp_path / "real_patch.png"
    Image.new("RGB", (64, 64), (120, 90, 140)).save(real_patch_png)
    pds = PatchDataset(
        [str(real_patch_png)],
        transform=transforms.Compose([transforms.Resize((299, 299)), transforms.ToTensor()]),
        input_size=299,
    )
    img_t, _, _ = pds[0]
    assert tuple(img_t.shape) == (3, 299, 299)


# ---------------------------------------------------------------------------
# 3. tile_wsi.py tests
# ---------------------------------------------------------------------------

def test_tile_wsi_level_scaling_background_mask_and_stain_ref_persistence(tmp_path):
    from src import tile_wsi
    from src.tile_wsi import WSITiler

    # 3a. Docstring must not say "--stain-norm True"
    assert "--stain-norm True" not in (tile_wsi.__doc__ or "")

    # 3b. OpenSlide read_region coordinates must be scaled by level_downsamples[level]
    mock_slide = MagicMock()
    mock_slide.level_dimensions = ((4000, 4000), (1000, 1000))
    mock_slide.level_downsamples = (1.0, 4.0)
    mock_slide.read_region.return_value = Image.new("RGBA", (256, 256), (120, 80, 120, 255))

    tiler_lvl = WSITiler(tile_size=256, step=256, level=1, stain_normalization=False)
    tile = tiler_lvl.extract_tile(mock_slide, 100, 200)
    assert tile is not None
    mock_slide.read_region.assert_called_once_with((400, 800), 1, (256, 256))

    # 3c. tile_slide uses tissue_mask to skip pure background BEFORE calling extract_tile
    img_arr = np.full((1024, 1024, 3), 255, dtype=np.uint8)
    # Create a textured, non-white tissue block only in bottom-right [512:1024, 512:1024]
    rng = np.random.default_rng(7)
    tissue_patch = rng.integers(30, 150, size=(512, 512, 3), dtype=np.uint8)
    img_arr[512:1024, 512:1024] = tissue_patch
    slide_path = tmp_path / "synthetic_slide.png"
    Image.fromarray(img_arr).save(slide_path)

    tiler = WSITiler(tile_size=256, step=256, level=0, tissue_threshold=0.1, stain_normalization=False)
    assert tiler.stain_ref_set is False

    out_tiles = tmp_path / "tiles_out"
    with patch.object(tiler, "extract_tile", wraps=tiler.extract_tile) as spy_extract:
        metadata = tiler.tile_slide(str(slide_path), str(out_tiles), slide_id="syn1")

    # 4x4 grid has 16 positions; pure background positions must be skipped before extract_tile
    assert len(metadata) > 0
    assert spy_extract.call_count < 16

    # 3d. stain_ref_set initialized once in __init__, never reset per slide, normalize_stain gated
    slide_path_2 = tmp_path / "synthetic_slide_2.png"
    Image.fromarray(img_arr).save(slide_path_2)

    tiler_stain = WSITiler(tile_size=256, step=256, level=0, tissue_threshold=0.1, stain_normalization=True)
    mock_norm = MagicMock()
    mock_norm.transform.side_effect = lambda arr: arr
    tiler_stain.stain_normalizer = mock_norm
    tiler_stain.stain_ref_set = False

    with patch.object(tiler_stain, "normalize_stain", wraps=tiler_stain.normalize_stain) as spy_norm:
        tiler_stain.tile_slide(str(slide_path), str(tmp_path / "stain_out1"), slide_id="s1")
        tiler_stain.tile_slide(str(slide_path_2), str(tmp_path / "stain_out2"), slide_id="s2")

    assert tiler_stain.stain_ref_set is True
    assert mock_norm.fit.call_count == 1
    assert spy_norm.call_count >= 2


# ---------------------------------------------------------------------------
# 4. extract_features.py tests
# ---------------------------------------------------------------------------

def test_extract_features_tile_dataset_dedup_sort_and_slide_agg_paths(tmp_path):
    from src.extract_features import (
        TileDataset,
        load_tiles_metadata,
        create_slide_level_features,
    )

    # 4a. TileDataset fails fast on missing tiles and resizes real PNGs to input_size
    tds_missing = TileDataset([str(tmp_path / "missing.png")], input_size=384)
    with pytest.raises((FileNotFoundError, KeyError, ValueError)):
        _ = tds_missing[0]

    real_tile_png = tmp_path / "real_tile_384.png"
    Image.new("RGB", (64, 64), (90, 110, 130)).save(real_tile_png)
    tds = TileDataset(
        [str(real_tile_png)],
        transform=transforms.Compose([transforms.Resize((384, 384)), transforms.ToTensor()]),
        input_size=384,
    )
    img, _ = tds[0]
    assert tuple(img.shape) == (3, 384, 384)

    # 4b. load_tiles_metadata deduplicates and sorts deterministically
    tiles_dir = tmp_path / "tiles"
    (tiles_dir / "slide_B").mkdir(parents=True)
    (tiles_dir / "slide_A").mkdir(parents=True)
    for rel in ["slide_B/z.png", "slide_A/b.png", "slide_A/a.png"]:
        Image.new("RGB", (32, 32), (100, 100, 100)).save(tiles_dir / rel)

    meta_df = load_tiles_metadata(str(tiles_dir))
    paths = meta_df["tile_path"].tolist()
    assert len(paths) == 3
    assert len(set(paths)) == 3
    assert paths == sorted(paths)

    # 4c. create_slide_level_features directory bug fix + aggregation='mean' vs 'stats'
    feat_dim = 16
    feats = np.vstack([
        np.ones((2, feat_dim), dtype=np.float32) * 2.0,
        np.ones((3, feat_dim), dtype=np.float32) * 5.0,
    ])
    feat_meta = pd.DataFrame({
        "slide_id": ["s1", "s1", "s2", "s2", "s2"],
    })

    out_dir = tmp_path / "out_feats"
    out_dir.mkdir()
    ok = create_slide_level_features(feats, feat_meta, str(out_dir))
    assert ok is True
    # Must write INSIDE out_dir, NOT in tmp_path (parent)!
    assert (out_dir / "slide_features.npy").exists()
    assert (out_dir / "slide_features_metadata.csv").exists()
    assert not (tmp_path / "slide_features.npy").exists()

    mean_arr = np.load(out_dir / "slide_features.npy")
    assert mean_arr.shape == (2, feat_dim)
    np.testing.assert_allclose(mean_arr[0], 2.0)
    np.testing.assert_allclose(mean_arr[1], 5.0)

    # Passing explicit .npy file path + aggregation='stats' produces (2, 4 * feat_dim)
    stats_npy = tmp_path / "stats_out" / "slide_features.npy"
    ok_stats = create_slide_level_features(feats, feat_meta, str(stats_npy), aggregation="stats")
    assert ok_stats is True
    assert stats_npy.exists()
    assert (tmp_path / "stats_out" / "slide_features_metadata.csv").exists()
    stats_arr = np.load(stats_npy)
    assert stats_arr.shape == (2, 4 * feat_dim)


# ---------------------------------------------------------------------------
# 5. scripts/extract_wsi_features_direct.py tests
# ---------------------------------------------------------------------------

def test_extract_wsi_features_direct_mpp_metadata_and_target_mpp_rescaling(tmp_path):
    from scripts import extract_wsi_features_direct as ewfd

    wsi_dir = tmp_path / "wsi"
    wsi_dir.mkdir()
    svs_path = wsi_dir / "TCGA-TEST-0001.svs"
    svs_path.write_bytes(b"mock-svs")

    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    with h5py.File(cache_dir / "TCGA-TEST-0001.h5", "w") as hf:
        hf.create_dataset("coordinates", data=np.array([[100, 200], [300, 400]], dtype=np.int32))

    recorded_read_sizes = []

    class FakeOpenSlide:
        def __init__(self, path):
            self.level_count = 2
            self.level_dimensions = ((4000, 4000), (1000, 1000))
            self.level_downsamples = (1.0, 4.0)
            self.dimensions = (4000, 4000)
            self.properties = {
                "openslide.mpp-x": "0.25",
                "openslide.objective-power": "40",
            }

        def read_region(self, loc, level, size):
            recorded_read_sizes.append(size)
            # Textured image with high Laplacian variance
            arr = np.zeros((size[1], size[0], 3), dtype=np.uint8)
            arr[::2, ::2] = 200
            return Image.fromarray(arr).convert("RGBA")

        def close(self):
            pass

    class FakeExtractor:
        model_id = "fake-backbone"
        backend = "fake"
        feature_dim = 8

        def preprocess_pil(self, imgs):
            for im in imgs:
                assert im.size == (256, 256)
            return torch.zeros((len(imgs), 3, 256, 256), dtype=torch.float32)

        def __call__(self, x):
            return torch.ones((x.shape[0], self.feature_dim), dtype=torch.float32)

    out_default = tmp_path / "out_default"
    out_rescaled = tmp_path / "out_rescaled"

    with patch.object(ewfd, "OPENSLIDE_AVAILABLE", True), \
         patch.object(ewfd, "openslide", create=True) as mock_os, \
         patch.object(ewfd, "load_foundation_extractor", return_value=FakeExtractor()):
        mock_os.OpenSlide.side_effect = FakeOpenSlide

        # 5a. target_mpp=None preserves exact cached-coords (tile_size, tile_size) read
        recorded_read_sizes.clear()
        ewfd.extract_features_for_slides(
            wsi_dir=wsi_dir,
            out_dir=out_default,
            backbone="fake",
            tile_size=256,
            device_str="cpu",
            coords_cache_dir=cache_dir,
            num_workers=1,
            use_amp=False,
            target_mpp=None,
        )
        assert recorded_read_sizes == [(256, 256), (256, 256)]
        with h5py.File(out_default / "slide_features" / "TCGA-TEST-0001.h5", "r") as hf:
            assert np.isclose(hf.attrs["mpp_x"], 0.25)
            assert np.isclose(hf.attrs["objective_power"], 40.0)
            assert "target_mpp" in hf.attrs
            assert np.isnan(hf.attrs["target_mpp"])

        # 5b. target_mpp=0.5 rescales read_size = int(round(256 * 0.5 / 0.25)) = 512 at Level 0 -> resize to (256, 256)
        recorded_read_sizes.clear()
        ewfd.extract_features_for_slides(
            wsi_dir=wsi_dir,
            out_dir=out_rescaled,
            backbone="fake",
            tile_size=256,
            device_str="cpu",
            coords_cache_dir=cache_dir,
            num_workers=1,
            use_amp=False,
            target_mpp=0.5,
        )
        assert recorded_read_sizes == [(512, 512), (512, 512)]
        with h5py.File(out_rescaled / "slide_features" / "TCGA-TEST-0001.h5", "r") as hf:
            assert np.isclose(hf.attrs["mpp_x"], 0.25)
            assert np.isclose(hf.attrs["objective_power"], 40.0)
            assert np.isclose(hf.attrs["target_mpp"], 0.5)


# ---------------------------------------------------------------------------
# 6. pair_samples.py, download_tcga.py, download_tcia_wsi.py tests
# ---------------------------------------------------------------------------

def test_pair_samples_uuid_fallback_and_sample_type_matching(tmp_path):
    from src.pair_samples import load_wsi_manifest, load_expr_manifest, pair_samples

    logger = logging.getLogger("test_pair")

    # Authentic GDC expression manifest JSON with UUID filename
    expr_json = tmp_path / "expr_manifest.json"
    expr_json.write_text(json.dumps({
        "files": [
            {
                "file_id": "007344ca-2cc3-4837-9b44-824040f7ac16",
                "file_name": "007344ca-2cc3-4837-9b44-824040f7ac16.rna_seq.augmented_star_gene_counts.tsv",
                "file_size": 4200000,
                "md5sum": "abc123",
                "cases": [
                    {
                        "case_id": "case-uuid-1",
                        "samples": [
                            {
                                "submitter_id": "TCGA-AA-3870-01A",
                                "sample_type": "Primary Tumor",
                            }
                        ],
                    }
                ],
            }
        ]
    }))

    expr_df = load_expr_manifest(str(expr_json), logger)
    assert len(expr_df) == 1
    assert expr_df.iloc[0]["standard_barcode"] == "TCGA-AA-3870"

    # WSI manifest containing BOTH Normal (11A) and Primary Tumor (01A) slides for TCGA-AA-3870
    wsi_csv = tmp_path / "wsi_manifest.csv"
    pd.DataFrame([
        {
            "barcode": "TCGA-AA-3870-11A-01-BS1",
            "slide_id": "slide_normal",
            "sample_type_wsi": "Solid Tissue Normal",
        },
        {
            "barcode": "TCGA-AA-3870-01A-01-BS1",
            "slide_id": "slide_tumor",
            "sample_type_wsi": "Primary Tumor",
        },
    ]).to_csv(wsi_csv, index=False)

    wsi_df = load_wsi_manifest(str(wsi_csv), logger)
    assert list(wsi_df["standard_barcode"]) == ["TCGA-AA-3870", "TCGA-AA-3870"]

    paired = pair_samples(wsi_df, expr_df, logger)
    assert len(paired) == 1
    assert paired.iloc[0]["slide_id"] == "slide_tumor"
    assert paired.iloc[0]["sample_type_wsi"] == "Primary Tumor"
    assert paired.iloc[0]["sample_type_rna"] == "Primary Tumor"


def test_download_tcga_gdc_hits_schema_and_default_workflow():
    from src import download_tcga

    logger = logging.getLogger("test_gdc")
    mock_resp = MagicMock()
    mock_resp.json.return_value = {
        "data": {
            "hits": [
                {
                    "file_id": "gdc-uuid-1",
                    "file_name": "007344ca.rna_seq.augmented_star_gene_counts.tsv",
                    "file_size": 12345,
                    "md5sum": "deadbeef",
                    "cases": [
                        {
                            "case_id": "case-1",
                            "samples": [
                                {"sample_type": "Primary Tumor", "submitter_id": "TCGA-AA-3870-01A"}
                            ],
                        }
                    ],
                }
            ],
            "pagination": {"count": 1, "total": 1, "page": 1, "pages": 1},
        },
        "warnings": {},
    }
    mock_resp.raise_for_status = MagicMock()

    with patch("requests.get", return_value=mock_resp):
        files = download_tcga.query_gdc_files("TCGA-COAD", "STAR - Counts", logger)

    assert len(files) == 1
    assert files[0]["file_id"] == "gdc-uuid-1"

    # Verify default CLI --workflow is "STAR - Counts"
    with patch.object(sys, "argv", ["download_tcga.py", "--project", "TCGA-COAD", "--out", "out.json", "--no-download"]), \
         patch.object(download_tcga, "query_gdc_files", return_value=[]) as mock_query:
        download_tcga.main()
        assert mock_query.call_args[0][1] == "STAR - Counts"


def test_download_tcia_excludes_mammography():
    from src.download_tcia_wsi import query_tcia_collection

    logger = logging.getLogger("test_tcia")
    mock_resp = MagicMock()
    mock_resp.json.return_value = [
        {"Modality": "MG", "SeriesInstanceUID": "uid-mg", "SeriesDescription": "Screening"},
        {"Modality": "SM", "SeriesInstanceUID": "uid-sm", "SeriesDescription": "Aperio"},
        {"Modality": "OT", "SeriesInstanceUID": "uid-he", "SeriesDescription": "H&E slide"},
    ]
    mock_resp.raise_for_status = MagicMock()

    with patch("requests.get", return_value=mock_resp):
        series = query_tcia_collection("TCGA-COAD", logger)

    uids = [s["SeriesInstanceUID"] for s in series]
    assert "uid-mg" not in uids
    assert "uid-sm" in uids
    assert "uid-he" in uids


# ---------------------------------------------------------------------------
# 7. visualization/interactive_plots.py tests
# ---------------------------------------------------------------------------

def test_interactive_plotter_and_report_fixes(tmp_path):
    from src.visualization.interactive_plots import InteractivePlotter, create_interactive_report

    plotter = InteractivePlotter(output_dir=str(tmp_path / "plots"))

    # 7a. plot_correlation_matrix: valid opacity (no alpha ValueError) and signed Top Genes ranking
    targets = np.array([
        [0.0, 0.0, 0.0],
        [1.0, 1.0, 1.0],
        [2.0, 2.0, 2.0],
        [3.0, 3.0, 3.0],
        [4.0, 4.0, 4.0],
    ])
    # Gene 0: r = +0.8, Gene 1: r = -0.99 (strongest abs, negative!), Gene 2: r = +0.5
    predictions = np.array([
        [0.1, 4.0, 0.0],
        [0.8, 3.0, 1.5],
        [2.2, 2.0, 1.0],
        [2.9, 1.0, 2.5],
        [4.1, 0.0, 2.0],
    ])
    fig_corr = plotter.plot_correlation_matrix(
        predictions, targets, gene_names=["GENE_POS_HIGH", "GENE_NEG", "GENE_POS_MID"]
    )
    bar_traces = [tr for tr in fig_corr.data if tr.type == "bar"]
    assert len(bar_traces) == 1
    top_bar = bar_traces[0]
    assert list(top_bar.y) == ["GENE_POS_HIGH", "GENE_POS_MID", "GENE_NEG"]
    assert top_bar.x[0] > top_bar.x[1] > 0
    assert top_bar.x[2] < 0

    # 7b. plot_gene_expression_heatmap: valid pandas z-score without keepdims error
    expr_df = pd.DataFrame({
        "S1": [1.0, 5.0, 2.0],
        "S2": [3.0, 5.0, 4.0],
        "S3": [5.0, 5.0, 6.0],
    }, index=["G1", "G_CONST", "G2"])
    fig_hm = plotter.plot_gene_expression_heatmap(expr_df, n_genes=3)
    z_mat = np.asarray(fig_hm.data[0].z, dtype=float)
    assert np.isfinite(z_mat).all()

    # 7c. plot_attention_weights handles torch.Tensor without unimported torch NameError
    attn = [torch.tensor([0.1, 0.4, 0.5], requires_grad=True), np.array([0.2, 0.8])]
    fig_attn = plotter.plot_attention_weights(attn, ["slide_1", "slide_2"], n_slides=2)
    assert len(fig_attn.data) == 2

    # 7d. create_interactive_report flattens nested BenchmarkSuite dict, ignores metadata and errors
    nested_results = {
        "linear_baselines": {
            "ridge": {"median_pearson": 0.24, "median_spearman": 0.22},
            "elastic_net": {"error": "failed"},
        },
        "traditional_mil": {
            "attention_mil": {"median_pearson": 0.31, "median_spearman": 0.29},
        },
        "transformer_models": {
            "m2ost": {"median_pearson": 0.37, "median_spearman": 0.35},
            "cross_modal": {"error": "OOM", "median_pearson": 0.99},
        },
        "ensemble_models": {},
        "benchmark_metadata": {"timestamp": "2026-12-01", "n_models_tested": 3},
    }
    report_path = Path(create_interactive_report(nested_results, output_dir=str(tmp_path / "report")))
    html = report_path.read_text()
    assert "m2ost" in html
    assert "0.37" in html
    assert "Total Models Evaluated:</strong> 3" in html
    assert "cross_modal" not in html
