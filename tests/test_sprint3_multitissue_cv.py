#!/usr/bin/env python3
"""
Deterministic CPU unit and end-to-end tests for scripts/run_sprint3_multitissue_cv.py:
- 5-fold TSS-balanced splits & 80/20 nested inner_train/inner_val splitting
- DINOv2 extraction from exact Phikon coordinates/attrs & atomic resume
- Zero-leakage OOF gene-intersection pooling & Target-Norm isolation
- Concatenated Frozen+FFPE multi-slide bag strict intra-slide slide_ids isolation
- Full CPU end-to-end CV, cross-modality transfer, 2x-view/2-seed ensemble controls,
  and consistent-model 13-arm cross-tissue 6-domain biological validation
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import List

import h5py
import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from scripts.run_full_cohort_training import (  # noqa: E402
    compute_patch_normalization_stats,
    compute_weighted_mean_features_and_targets,
)
from scripts.run_sprint3_multitissue_cv import (  # noqa: E402
    CANONICAL_BIOLOGY_MODELS,
    assemble_oof_predictions,
    build_cached_bag_dataset,
    compute_patch_norm_from_cache,
    compute_weighted_mean_from_cache,
    create_inner_train_val_split,
    create_tss_balanced_kfold_splits,
    extract_dinov2_for_arm,
    main as sprint3_main,
)
from src.hypothesis_test import BIOLOGICAL_HYPOTHESES  # noqa: E402
from src.models.spatial_graph_models import (  # noqa: E402
    EdgeAwareSpatialTransformer,
    KNNGraphBuilder,
    PatchGCNRegressor,
)


def _write_authentic_star_tsv(path: Path, gene_rows: List[tuple]) -> None:
    """Write authentic GENCODE v36 STAR gene-counts TSV including N_* summary rows."""
    lines = [
        "# gene-model: GENCODE v36",
        "gene_id\tgene_name\tgene_type\tunstranded\tstranded_first\tstranded_second\ttpm_unstranded\tfpkm_unstranded\tfpkm_uq_unstranded",
        "N_unmapped\t\t\t1000\t1000\t1000\t\t\t",
        "N_multimapping\t\t\t2000\t2000\t2000\t\t\t",
        "N_noFeature\t\t\t300\t5000\t5000\t\t\t",
        "N_ambiguous\t\t\t1500\t400\t400\t\t\t",
    ]
    for gid, sym, gtype, unst, sf, ss, tpm in gene_rows:
        lines.append(
            f"{gid}\t{sym}\t{gtype}\t{unst}\t{sf}\t{ss}\t{tpm:.4f}\t{tpm * 0.5:.4f}\t{tpm * 0.6:.4f}"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_create_tss_balanced_5fold_splits_and_inner_split() -> None:
    # Mimic 199 LUAD-like TSS sizes including singleton TSSs
    tss_sizes = [35, 19, 15, 14, 14, 12, 11, 10, 9, 8, 8, 7, 6, 6, 5, 4, 4, 3, 3, 2, 1, 1, 1, 1]
    assert sum(tss_sizes) == 199
    rows = []
    idx = 0
    for t_i, count in enumerate(tss_sizes):
        tss = f"{t_i + 1:02d}"
        for _ in range(count):
            rows.append({"patient_barcode": f"TCGA-{tss}-{idx:04d}", "tss_code": tss})
            idx += 1
    df = pd.DataFrame(rows)

    folds_a = create_tss_balanced_kfold_splits(df, n_splits=5, seed=42)
    folds_b = create_tss_balanced_kfold_splits(df, n_splits=5, seed=42)
    folds_c = create_tss_balanced_kfold_splits(df, n_splits=5, seed=99)

    assert folds_a == folds_b
    assert [f["test_patients"] for f in folds_a] != [f["test_patients"] for f in folds_c]
    assert len(folds_a) == 5

    test_sizes = sorted(len(f["test_patients"]) for f in folds_a)
    assert test_sizes == [39, 40, 40, 40, 40]

    all_seen = []
    for f in folds_a:
        tr = set(f["train_patients"])
        te = set(f["test_patients"])
        assert tr.isdisjoint(te)
        assert len(tr) + len(te) == 199
        all_seen.extend(f["test_patients"])

        # Check TSS balance inside every fold (largest TSS=35 -> exact 7 per fold)
        assert sum(1 for p in f["test_patients"] if p.startswith("TCGA-01-")) == 7
        assert sum(1 for p in f["test_patients"] if p.startswith("TCGA-02-")) in (3, 4)

        # Nested 80/20 inner split must strictly partition outer_train
        tr_df = df[df["patient_barcode"].isin(tr)].copy()
        in_tr, in_va = create_inner_train_val_split(tr_df, val_frac=0.20, seed=42 + f["fold"])
        assert set(in_tr).isdisjoint(in_va)
        assert set(in_tr).isdisjoint(te)
        assert set(in_va).isdisjoint(te)
        assert set(in_tr) | set(in_va) == tr
        assert abs(len(in_va) - round(0.20 * len(tr))) <= 1

    assert len(all_seen) == 199
    assert sorted(all_seen) == sorted(df["patient_barcode"].tolist())


def test_extract_dinov2_from_phikon_coords_and_resume(tmp_path: Path) -> None:
    phikon_dir = tmp_path / "features_frozen/phikon/slide_features"
    wsi_dir = tmp_path / "wsi_frozen"
    out_dir = tmp_path / "features_frozen/dinov2/slide_features"
    phikon_dir.mkdir(parents=True)
    wsi_dir.mkdir(parents=True)

    stem = "TCGA-05-4245-01A-01-TS1"
    (wsi_dir / f"{stem}.svs").write_bytes(b"fake_svs")
    coords = np.array([[0, 0], [1024, 0], [0, 1024], [1024, 1024]], dtype=np.int32)
    with h5py.File(phikon_dir / f"{stem}.h5", "w") as hf:
        hf.create_dataset("features", data=np.zeros((4, 768), dtype=np.float32))
        hf.create_dataset("coordinates", data=coords)
        hf.attrs["slide_id"] = stem
        hf.attrs["n_patches"] = 4
        hf.attrs["feature_dim"] = 768
        hf.attrs["backbone"] = "owkin/phikon"
        hf.attrs["mpp_x"] = 0.25
        hf.attrs["objective_power"] = 40.0
        hf.attrs["target_mpp"] = 0.5
        hf.attrs["tile_size"] = 512
        hf.attrs["read_size"] = 1024

    reader_calls = []

    def fake_patch_reader(wsi_path, coords, tile_size=512, num_workers=8, filter_blur=False, read_size=None):
        reader_calls.append({"filter_blur": filter_blur, "read_size": read_size, "tile_size": tile_size})
        imgs = [Image.new("RGB", (tile_size, tile_size), color=(i * 30, 100, 150)) for i, _ in enumerate(coords)]
        return imgs, [[int(x), int(y)] for x, y in coords]

    loader_calls = []

    class FakeDinov2Extractor:
        model_id = "facebook/dinov2-base"
        feature_dim = 768
        backend = "transformers"

        def preprocess_pil(self, batch_imgs: List[Image.Image]) -> torch.Tensor:
            vals = np.stack([np.asarray(im, dtype=np.float32).mean(axis=(0, 1)) for im in batch_imgs])
            return torch.from_numpy(vals)

        def __call__(self, x: torch.Tensor) -> torch.Tensor:
            return x.repeat(1, 768 // 3)

    def fake_loader(backbone: str, device: torch.device):
        loader_calls.append(backbone)
        return FakeDinov2Extractor()

    s1 = extract_dinov2_for_arm(
        phikon_feat_dir=phikon_dir,
        wsi_dir=wsi_dir,
        out_feat_dir=out_dir,
        batch_size=2,
        device_str="cpu",
        use_amp=False,
        extractor_loader=fake_loader,
        patch_reader=fake_patch_reader,
    )
    assert s1["newly_extracted"] == 1
    assert s1["cached"] == 0
    assert loader_calls == ["facebook/dinov2-base"]
    assert reader_calls == [{"filter_blur": False, "read_size": 1024, "tile_size": 512}]

    out_h5 = out_dir / f"{stem}.h5"
    with h5py.File(out_h5, "r") as hf:
        assert hf["features"].shape == (4, 768)
        assert np.isfinite(hf["features"][:]).all()
        assert np.array_equal(hf["coordinates"][:], coords)
        assert int(hf.attrs["read_size"]) == 1024
        assert int(hf.attrs["tile_size"]) == 512
        assert np.isclose(float(hf.attrs["target_mpp"]), 0.5)
        assert np.isclose(float(hf.attrs["mpp_x"]), 0.25)

    # Resume skips valid matching H5 without loading model or reading patches
    s2 = extract_dinov2_for_arm(
        phikon_feat_dir=phikon_dir,
        wsi_dir=wsi_dir,
        out_feat_dir=out_dir,
        batch_size=2,
        device_str="cpu",
        use_amp=False,
        extractor_loader=fake_loader,
        patch_reader=fake_patch_reader,
    )
    assert s2["newly_extracted"] == 0
    assert s2["cached"] == 1
    assert len(loader_calls) == 1

    # Coordinate mismatch inside existing H5 triggers re-extraction
    with h5py.File(out_h5, "r+") as hf:
        hf["coordinates"][0, 0] = 99999
    s3 = extract_dinov2_for_arm(
        phikon_feat_dir=phikon_dir,
        wsi_dir=wsi_dir,
        out_feat_dir=out_dir,
        batch_size=2,
        device_str="cpu",
        use_amp=False,
        extractor_loader=fake_loader,
        patch_reader=fake_patch_reader,
    )
    assert s3["newly_extracted"] == 1
    assert len(loader_calls) == 2


def test_oof_gene_intersection_and_cache_equivalence(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    patients = [f"TCGA-01-{i:04d}" for i in range(15)]

    # Verify cache helpers match canonical functions identically
    records = []
    expr_cols = {}
    for i, p in enumerate(patients):
        h5p = tmp_path / f"{p}.h5"
        feats = rng.normal(loc=i * 0.1, scale=1.0, size=(4, 6)).astype(np.float32)
        coords = np.column_stack([np.arange(4) * 512, np.zeros(4)]).astype(np.int32)
        with h5py.File(h5p, "w") as hf:
            hf.create_dataset("features", data=feats)
            hf.create_dataset("coordinates", data=coords)
        records.append({"patient_barcode": p, "h5_paths": [str(h5p)], "h5_path": str(h5p)})
        expr_cols[p] = rng.normal(size=10).astype(np.float32)

    all_genes = [f"ENSG{i:011d}.1" for i in range(10)]
    expr_df = pd.DataFrame(expr_cols, index=all_genes)

    from scripts.run_sprint3_multitissue_cv import _preload_h5_bag_cache

    h5_cache = _preload_h5_bag_cache(records)
    m1, s1 = compute_patch_normalization_stats(records)
    m2, s2 = compute_patch_norm_from_cache(records, h5_cache)
    assert np.allclose(m1, m2, atol=1e-6)
    assert np.allclose(s1, s2, atol=1e-6)

    x1, y1 = compute_weighted_mean_features_and_targets(records, expr_df)
    x2, y2 = compute_weighted_mean_from_cache(records, expr_df, h5_cache)
    assert np.allclose(x1, x2, atol=1e-6)
    assert np.allclose(y1, y2, atol=1e-6)

    # Verify OOF intersection keeps only genes present across ALL 5 folds' train panels
    common_genes = [f"ENSG{i:011d}.1" for i in range(6)]
    common_names = ["CD8A", "COL1A1", "MKI67", "VEGFA", "TP53", "CD274"]
    fold_payloads = []
    for f_idx in range(5):
        te_pts = patients[f_idx * 3:(f_idx + 1) * 3]
        fold_extra = f"ENSG999999{f_idx:05d}.1"
        g_list = common_genes + [fold_extra]
        g_names = common_names + [f"EXTRA_{f_idx}"]
        g_types = ["protein_coding"] * len(g_list)
        t_mat = rng.normal(size=(3, len(g_list))).astype(np.float32)
        p_mat = t_mat + 0.1
        fold_payloads.append(
            {
                "patients": te_pts,
                "slide_stems": te_pts,
                "genes": g_list,
                "gene_names": g_names,
                "gene_types": g_types,
                "targets": t_mat,
                "preds": {"ridge_cv_tuned": p_mat},
            }
        )

    oof = assemble_oof_predictions(fold_payloads, patients, ["ridge_cv_tuned"])
    assert oof["patients"] == sorted(patients)
    assert oof["genes"] == common_genes
    assert oof["gene_names"] == common_names
    assert oof["targets"].shape == (15, 6)
    assert oof["preds"]["ridge_cv_tuned"].shape == (15, 6)
    assert oof["curated_panel_count"] == 6

    # Verify _fast_evaluate_summary_metrics matches _compute_full_model_metrics (including constant/negative cols)
    from scripts.run_sprint3_multitissue_cv import (
        _compute_full_model_metrics,
        _fast_evaluate_summary_metrics,
    )

    t_check = rng.normal(size=(25, 8)).astype(np.float32)
    p_check = t_check * 0.6 + rng.normal(scale=0.3, size=(25, 8)).astype(np.float32)
    p_check[:, 0] = 2.0  # constant prediction -> r=0.0, rho=0.0
    p_check[:, 1] = -t_check[:, 1]  # negative correlation -> never FDR significant
    fast_m = _fast_evaluate_summary_metrics(p_check, t_check)
    full_m, _ = _compute_full_model_metrics(
        p_check, t_check, [f"G{i}" for i in range(8)], [f"N{i}" for i in range(8)], ["protein_coding"] * 8
    )
    for k in full_m:
        assert fast_m[k] == pytest.approx(full_m[k], abs=1e-6), f"Mismatch on metric {k}"


def test_concat_frozen_ffpe_slide_ids_isolation(tmp_path: Path) -> None:
    torch.manual_seed(0)
    # Two slides with IDENTICAL overlapping coordinates; slide_ids must block all cross-slide edges
    overlap_coords = np.array([[0, 0], [512, 0], [0, 512], [512, 512]], dtype=np.float32)
    f_h5 = tmp_path / "frozen.h5"
    x_h5 = tmp_path / "ffpe.h5"
    rng = np.random.default_rng(17)
    with h5py.File(f_h5, "w") as hf:
        hf.create_dataset("features", data=rng.normal(size=(4, 8)).astype(np.float32))
        hf.create_dataset("coordinates", data=overlap_coords.astype(np.int32))
    with h5py.File(x_h5, "w") as hf:
        hf.create_dataset("features", data=rng.normal(size=(4, 8)).astype(np.float32))
        hf.create_dataset("coordinates", data=overlap_coords.astype(np.int32))

    rec = {
        "patient_barcode": "TCGA-01-0001",
        "h5_paths": [str(f_h5), str(x_h5)],
        "h5_path": str(f_h5),
    }
    expr_df = pd.DataFrame({"TCGA-01-0001": [1.0, 2.0, 3.0]}, index=["G1", "G2", "G3"])

    from scripts.run_sprint3_multitissue_cv import _preload_h5_bag_cache

    h5_cache = _preload_h5_bag_cache([rec])
    ds = build_cached_bag_dataset([rec], expr_df, h5_cache, max_patches=16, feat_mean=None, feat_std=None, is_train=False, seed=42)
    feats_t, _, _, coords_t, slide_ids_t = ds[0]
    assert torch.equal(slide_ids_t, torch.tensor([0, 0, 0, 0, 1, 1, 1, 1], dtype=torch.long))

    edge_index, _, _ = KNNGraphBuilder.build_knn_graph(coords_t / 512.0, k=3, slide_ids=slide_ids_t)
    assert edge_index.size(1) > 0
    src_sids = slide_ids_t[edge_index[0]]
    tgt_sids = slide_ids_t[edge_index[1]]
    assert torch.equal(src_sids, tgt_sids), "Cross-slide kNN edges must be strictly forbidden!"

    # Shifting FFPE coordinates by (+90000, +90000) must leave both PatchGCN and EdgeAware invariant when slide_ids is passed
    coords_shifted = coords_t.clone()
    coords_shifted[slide_ids_t == 1] += 90000.0

    gcn = PatchGCNRegressor(input_dim=8, hidden_dim=16, n_genes=3, n_layers=2, k_neighbors=3, dropout=0.0).eval()
    eat = EdgeAwareSpatialTransformer(input_dim=8, d_model=16, n_heads=4, n_layers=2, n_genes=3, dropout=0.0).eval()
    with torch.no_grad():
        p_gcn_1 = gcn(feats_t, coords=coords_t / 512.0, slide_ids=slide_ids_t)
        p_gcn_2 = gcn(feats_t, coords=coords_shifted / 512.0, slide_ids=slide_ids_t)
        p_eat_1 = eat(feats_t, coords=coords_t, slide_ids=slide_ids_t)
        p_eat_2 = eat(feats_t, coords=coords_shifted, slide_ids=slide_ids_t)

    assert torch.allclose(p_gcn_1, p_gcn_2, atol=1e-5)
    assert torch.allclose(p_eat_1, p_eat_2, atol=1e-5)


def test_end_to_end_cv_transfer_ensembles_and_biology_cpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import scripts.run_sprint3_multitissue_cv as rsm
    from src.models.transformer_models import FoundationModelAdapter
    from src.train_mil import MILRegressor

    def compact_instantiate_deep_model(model_name: str, feature_dim: int, n_genes: int):
        specs = {
            "foundation_lora_adapter": (
                FoundationModelAdapter,
                {"foundation_dim": feature_dim, "n_genes": n_genes, "adapter_rank": 4, "dropout": 0.1},
            ),
            "gated_attention_mil": (
                MILRegressor,
                {"input_dim": feature_dim, "hidden_dim": 16, "output_dim": n_genes, "dropout": 0.1},
            ),
            "patch_gcn_network": (
                PatchGCNRegressor,
                {"input_dim": feature_dim, "hidden_dim": 16, "n_genes": n_genes, "n_layers": 2, "k_neighbors": 3, "dropout": 0.1},
            ),
            "edge_aware_transformer": (
                EdgeAwareSpatialTransformer,
                {"input_dim": feature_dim, "d_model": 16, "n_heads": 2, "n_layers": 2, "n_genes": n_genes, "dropout": 0.1},
            ),
        }
        cls, kwargs = specs[model_name]
        return cls(**kwargs), {"class": cls.__name__, "kwargs": kwargs}

    monkeypatch.setattr(rsm, "instantiate_deep_model", compact_instantiate_deep_model)
    rng = np.random.default_rng(2026)
    data_root = tmp_path / "data_root"
    manifests_dir = tmp_path / "manifests"
    coad_v4_dir = tmp_path / "coad_v4"
    out_dir = tmp_path / "out_sprint3"
    manifests_dir.mkdir(parents=True)
    coad_v4_dir.mkdir(parents=True)

    # Full 23 biological hypothesis genes across Domains A-E + Checkpoint + IGKC + extra protein_coding
    gene_defs = [
        ("ENSG00000153563.1", "CD8A", "protein_coding"),
        ("ENSG00000167286.1", "CD3D", "protein_coding"),
        ("ENSG00000198851.1", "CD3E", "protein_coding"),
        ("ENSG00000081237.1", "PTPRC", "protein_coding"),
        ("ENSG00000129226.1", "CD68", "protein_coding"),
        ("ENSG00000177575.1", "CD163", "protein_coding"),
        ("ENSG00000211592.1", "IGKC", "IG_C_gene"),
        ("ENSG00000148773.1", "MKI67", "protein_coding"),
        ("ENSG00000132646.1", "PCNA", "protein_coding"),
        ("ENSG00000131747.1", "TOP2A", "protein_coding"),
        ("ENSG00000108821.1", "COL1A1", "protein_coding"),
        ("ENSG00000107796.1", "ACTA2", "protein_coding"),
        ("ENSG00000078098.1", "FAP", "protein_coding"),
        ("ENSG00000026025.1", "VIM", "protein_coding"),
        ("ENSG00000112715.1", "VEGFA", "protein_coding"),
        ("ENSG00000174059.1", "CD34", "protein_coding"),
        ("ENSG00000261371.1", "PECAM1", "protein_coding"),
        ("ENSG00000141510.1", "TP53", "protein_coding"),
        ("ENSG00000087088.1", "BAX", "protein_coding"),
        ("ENSG00000171791.1", "BCL2", "protein_coding"),
        ("ENSG00000188389.1", "PDCD1", "protein_coding"),
        ("ENSG00000163599.1", "CTLA4", "protein_coding"),
        ("ENSG00000120217.1", "CD274", "protein_coding"),
        ("ENSG00000900001.1", "EXTRA1", "protein_coding"),
        ("ENSG00000900002.1", "EXTRA2", "protein_coding"),
        ("ENSG00000900003.1", "EXTRA3", "protein_coding"),
    ]
    gids = [g[0] for g in gene_defs]
    gsyms = [g[1] for g in gene_defs]
    gtypes = [g[2] for g in gene_defs]
    n_genes = len(gene_defs)

    backbone_dims = {"resnet50": 12, "dinov2": 8, "phikon": 8}
    tss_pool = ["01", "02", "03", "04", "05"]

    for cohort, csv_name in (("luad", "tcga_luad_paired_200pt.csv"), ("brca", "tcga_brca_paired_200pt.csv")):
        c_dir = data_root / cohort
        expr_dir = c_dir / "expression"
        expr_dir.mkdir(parents=True)
        manifest_rows = []
        for idx in range(20):
            tss = tss_pool[idx % len(tss_pool)]
            pid = f"TCGA-{tss}-{idx:04d}"
            rna_fn = f"{pid}.rna_seq.augmented_star_gene_counts.tsv"
            f_fn = f"{pid}-01A-01-TS1.svs"
            x_fn = f"{pid}-01Z-00-DX1.svs"

            latent = rng.normal(0.0, 1.0, size=8).astype(np.float32)
            # Tile latent cleanly across all 26 genes + add slight per-gene noise on EXTRA genes
            gene_lat = np.resize(latent, n_genes).astype(np.float32)
            gene_lat[-3:] += rng.normal(0.0, 0.25, size=3).astype(np.float32)
            tpms = np.exp(gene_lat * 0.5) * 15.0
            gene_rows = [
                (gid, sym, gtype, 200, 100, 100, float(tpms[j]))
                for j, (gid, sym, gtype) in enumerate(gene_defs)
            ]
            _write_authentic_star_tsv(expr_dir / rna_fn, gene_rows)

            for bb, dim in backbone_dims.items():
                for mod, scale, shift in (("frozen", 1.0, 0.0), ("ffpe", 2.5, 5.0)):
                    stem = Path(f_fn if mod == "frozen" else x_fn).stem
                    h5p = c_dir / f"features_{mod}" / bb / "slide_features" / f"{stem}.h5"
                    h5p.parent.mkdir(parents=True, exist_ok=True)
                    base = np.tile(latent, (4, 1)) if dim == 8 else np.hstack(
                        [np.tile(latent, (4, 1)), rng.normal(0, 0.2, size=(4, dim - 8))]
                    )
                    feats = (base + rng.normal(0, 0.15, size=(4, dim))) * scale + shift
                    coords = np.column_stack([np.arange(4) * 512, np.zeros(4)]).astype(np.int32)
                    with h5py.File(h5p, "w") as hf:
                        hf.create_dataset("features", data=feats.astype(np.float32))
                        hf.create_dataset("coordinates", data=coords)
                        hf.attrs["mpp_x"] = 0.5
                        hf.attrs["objective_power"] = 20.0
                        hf.attrs["tile_size"] = 512
                        hf.attrs["read_size"] = 512

            manifest_rows.append(
                {
                    "patient_barcode": pid,
                    "tss_code": tss,
                    "sample_type": "Primary Tumor",
                    "rna_filename": rna_fn,
                    "frozen_wsi_filename": f_fn,
                    "ffpe_wsi_filename": x_fn,
                }
            )
        pd.DataFrame(manifest_rows).to_csv(manifests_dir / csv_name, index=False)

    # Authentic mock COAD v4 test_predictions.npz containing all 4 canonical models
    coad_pts = [f"TCGA-AA-{i:04d}" for i in range(18)]
    y_coad = rng.normal(loc=4.0, scale=1.0, size=(18, n_genes)).astype(np.float32)
    coad_npz = {
        "patients": np.asarray(coad_pts),
        "slide_stems": np.asarray(coad_pts),
        "genes": np.asarray(gids),
        "gene_names": np.asarray(gsyms),
        "gene_types": np.asarray(gtypes),
        "targets": y_coad,
    }
    for m_name in CANONICAL_BIOLOGY_MODELS:
        coad_npz[f"{m_name}_preds"] = (y_coad + rng.normal(scale=0.35, size=y_coad.shape)).astype(np.float32)
    np.savez_compressed(coad_v4_dir / "test_predictions.npz", **coad_npz)

    common_args = [
        "--data-root", str(data_root),
        "--manifests-dir", str(manifests_dir),
        "--coad-v4-dir", str(coad_v4_dir),
        "--out-dir", str(out_dir),
        "--device", "cpu",
        "--n-genes", "25",
        "--max-patches", "8",
        "--epochs", "1",
        "--cosine-t-max", "1",
        "--patience", "2",
        "--batch-size", "4",
        "--n-boot", "15",
        "--n-perm", "15",
        "--smoke-test",
    ]

    # Run stages sequentially: cv -> transfer_and_ensembles -> biology
    assert sprint3_main(["--stage", "cv", "--no-resume", *common_args]) == 0
    assert sprint3_main(["--stage", "transfer_and_ensembles", "--no-resume", *common_args]) == 0
    assert sprint3_main(["--stage", "biology", *common_args]) == 0

    expected_files = (
        "multitissue_cv_master_summary.json",
        "multitissue_cv_fold_table.csv",
        "multitissue_cv_summary_table.csv",
        "multitissue_oof_backbone_swap_table.csv",
        "multitissue_transfer_table.csv",
        "multitissue_ensemble_controls_table.csv",
        "consistent_cross_tissue_biology_table.csv",
    )
    for fname in expected_files:
        assert (out_dir / fname).is_file(), f"Missing output file: {fname}"

    df_fold = pd.read_csv(out_dir / "multitissue_cv_fold_table.csv")
    # 2 cohorts x 5 folds x 2 modalities x 3 backbones x 6 models = 360
    assert len(df_fold) == 360
    assert set(df_fold["model"].unique()) == {
        "ridge_cv_tuned",
        "elastic_net_tuned",
        "gated_attention_mil",
        "foundation_lora_adapter",
        "patch_gcn_network",
        "edge_aware_transformer",
    }
    for col in ("median_pearson_r", "median_spearman_rho", "mean_r2", "pct_r2_gt_0", "median_mse", "median_ols_slope"):
        assert np.isfinite(df_fold[col]).all()

    df_sum = pd.read_csv(out_dir / "multitissue_cv_summary_table.csv")
    assert len(df_sum) == 2 * 2 * 3 * 6
    assert (df_sum["oof_n_patients"] == 20).all()
    assert (df_sum["oof_n_genes"] >= 23).all()
    assert (df_sum["oof_n_genes"] <= 25).all()
    assert (df_sum["oof_ci95_low"] <= df_sum["oof_median_pearson_r"] + 1e-9).all()
    assert (df_sum["oof_median_pearson_r"] <= df_sum["oof_ci95_high"] + 1e-9).all()

    df_swap = pd.read_csv(out_dir / "multitissue_oof_backbone_swap_table.csv")
    assert {"phikon_vs_dinov2", "phikon_vs_resnet50", "dinov2_vs_resnet50"}.issubset(set(df_swap["comparison_label"]))
    assert {"edge_aware_transformer_vs_ridge_cv_tuned", "patch_gcn_network_vs_ridge_cv_tuned"}.issubset(
        set(df_swap["comparison_label"])
    )
    assert (df_swap["bh_q_value"] >= 0.0).all() and (df_swap["bh_q_value"] <= 1.0).all()

    df_tr = pd.read_csv(out_dir / "multitissue_transfer_table.csv")
    assert len(df_tr) == 2 * 3 * 2 * 2 * 6  # 2 cohorts x 3 bbs x 2 dirs x 2 regimes x 6 models = 144
    assert set(df_tr["direction"]) == {"frozen_to_ffpe", "ffpe_to_frozen"}
    assert set(df_tr["regime"]) == {"zeroshot", "target_norm"}

    df_ens = pd.read_csv(out_dir / "multitissue_ensemble_controls_table.csv")
    assert len(df_ens) == 2 * 3 * 8 * 6  # 2 cohorts x 3 bbs x 8 controls x 6 models = 288
    assert set(df_ens["control_arm"]) == {
        "frozen_s42",
        "ffpe_s42",
        "frozen_s123",
        "ffpe_s123",
        "frozen_2seed_s42_s123",
        "ffpe_2seed_s42_s123",
        "pred_avg_frozen_ffpe",
        "concat_frozen_ffpe_bag",
    }

    # Verify same-modality s42 vs s123 differ for stochastic deep models (true 2-seed ensemble)
    sub_deep = df_ens[(df_ens["cohort"] == "luad") & (df_ens["backbone"] == "phikon") & (df_ens["model"] == "gated_attention_mil")]
    r_s42 = float(sub_deep[sub_deep["control_arm"] == "frozen_s42"].iloc[0]["oof_median_pearson_r"])
    r_s123 = float(sub_deep[sub_deep["control_arm"] == "frozen_s123"].iloc[0]["oof_median_pearson_r"])
    assert r_s42 != pytest.approx(r_s123, abs=1e-7)

    # Consistent-model cross-tissue biology: all 13 arms x 4 canonical models x 6 domains = 312 rows
    df_bio = pd.read_csv(out_dir / "consistent_cross_tissue_biology_table.csv")
    assert len(df_bio) == 13 * 4 * 6
    assert set(df_bio["model"].unique()) == set(CANONICAL_BIOLOGY_MODELS)
    assert set(df_bio["domain_key"].unique()) == set(BIOLOGICAL_HYPOTHESES.keys())
    assert "coad_v4_20x" in set(df_bio["arm"].unique())
    for arm, grp in df_bio.groupby("arm"):
        assert set(grp["model"].unique()) == set(CANONICAL_BIOLOGY_MODELS), f"Model mismatch in arm {arm}"
    assert (df_bio["composite_q_value"] >= df_bio["composite_p_value"] - 1e-12).all()
    assert (df_bio["composite_ci95_low"] <= df_bio["composite_pearson_r"] + 1e-9).all()
    assert (df_bio["composite_pearson_r"] <= df_bio["composite_ci95_high"] + 1e-9).all()

    master = json.loads((out_dir / "multitissue_cv_master_summary.json").read_text())
    assert {"config", "cv", "transfer_and_ensembles", "biology"}.issubset(master.keys())

    # Verify resume on cv stage succeeds cleanly from cache
    assert sprint3_main(["--stage", "cv", *common_args]) == 0


def test_cross_modality_target_norm_zero_test_leakage(tmp_path: Path) -> None:
    """Verify Target-Norm cross-modality transfer never reads test statistics across patients."""
    from scripts.run_sprint3_multitissue_cv import _eval_cross_modality_transfer_fold, _preload_h5_bag_cache
    from src.models.linear_baselines import LinearBaseline

    rng = np.random.default_rng(1234)
    src_tr_recs, tgt_tr_recs, tgt_te_recs = [], [], []
    expr_cols = {}
    genes = [f"ENSG{i:011d}.1" for i in range(4)]

    for split_list, prefix, n, scale, shift in (
        (src_tr_recs, "SRCTR", 6, 1.0, 0.0),
        (tgt_tr_recs, "TGTTR", 6, 3.0, 10.0),
        (tgt_te_recs, "TGTTE", 3, 3.0, 10.0),
    ):
        for i in range(n):
            pid = f"{prefix}-{i}"
            h5p = tmp_path / f"{pid}.h5"
            feats = (rng.normal(size=(4, 8)) * scale + shift).astype(np.float32)
            coords = np.column_stack([np.arange(4) * 512, np.zeros(4)]).astype(np.int32)
            with h5py.File(h5p, "w") as hf:
                hf.create_dataset("features", data=feats)
                hf.create_dataset("coordinates", data=coords)
            split_list.append({"patient_barcode": pid, "h5_paths": [str(h5p)], "h5_path": str(h5p)})
            expr_cols[pid] = rng.normal(size=4).astype(np.float32)

    expr_df = pd.DataFrame(expr_cols, index=genes)
    h5_cache = _preload_h5_bag_cache(src_tr_recs + tgt_tr_recs + tgt_te_recs)

    src_mean, src_std = compute_patch_norm_from_cache(src_tr_recs, h5_cache)
    tgt_mean, tgt_std = compute_patch_norm_from_cache(tgt_tr_recs, h5_cache)
    np.savez(tmp_path / "src_stats.npz", feat_mean=src_mean, feat_std=src_std)
    np.savez(tmp_path / "tgt_stats.npz", feat_mean=tgt_mean, feat_std=tgt_std)

    x_src, y_src = compute_weighted_mean_from_cache(src_tr_recs, expr_df, h5_cache)
    x_tgt, y_tgt = compute_weighted_mean_from_cache(tgt_tr_recs, expr_df, h5_cache)
    src_lin = LinearBaseline(model_type="ridge_cv", normalize_features=True).fit(x_src, y_src)
    tgt_lin = LinearBaseline(model_type="ridge_cv", normalize_features=True).fit(x_tgt, y_tgt)
    src_lin.save(str(tmp_path / "src_ridge_cv_tuned.joblib"))
    tgt_lin.save(str(tmp_path / "tgt_ridge_cv_tuned.joblib"))

    from scripts.run_full_cohort_training import instantiate_deep_model

    mil, cfg = instantiate_deep_model("gated_attention_mil", 8, 4)
    torch.save(
        {"model_config": cfg, "model_state_dict": mil.state_dict()},
        tmp_path / "src_gated_attention_mil.pt",
    )

    out_1, _ = _eval_cross_modality_transfer_fold(
        src_ckpt_prefix=tmp_path / "src",
        tgt_ckpt_prefix=tmp_path / "tgt",
        src_stats_npz=tmp_path / "src_stats.npz",
        tgt_stats_npz=tmp_path / "tgt_stats.npz",
        tgt_test_recs=tgt_te_recs,
        fold_expr_df=expr_df,
        tgt_h5_cache=h5_cache,
        models_to_run=("ridge_cv_tuned", "gated_attention_mil"),
        max_patches=4,
        batch_size=2,
        seed=42,
        device=torch.device("cpu"),
    )

    # Massively perturb test patient 1 & 2 features -> patient 0 target_norm prediction MUST remain invariant
    h5_cache_pert = dict(h5_cache)
    for idx in (1, 2):
        key = tgt_te_recs[idx]["h5_path"]
        f_old, c_old = h5_cache_pert[key]
        h5_cache_pert[key] = (f_old + 5000.0, c_old)

    out_2, _ = _eval_cross_modality_transfer_fold(
        src_ckpt_prefix=tmp_path / "src",
        tgt_ckpt_prefix=tmp_path / "tgt",
        src_stats_npz=tmp_path / "src_stats.npz",
        tgt_stats_npz=tmp_path / "tgt_stats.npz",
        tgt_test_recs=tgt_te_recs,
        fold_expr_df=expr_df,
        tgt_h5_cache=h5_cache_pert,
        models_to_run=("ridge_cv_tuned", "gated_attention_mil"),
        max_patches=4,
        batch_size=2,
        seed=42,
        device=torch.device("cpu"),
    )

    for m_name in ("ridge_cv_tuned", "gated_attention_mil"):
        assert np.allclose(out_1["target_norm"][m_name][0], out_2["target_norm"][m_name][0], atol=1e-6)
        assert not np.allclose(out_1["target_norm"][m_name][1], out_2["target_norm"][m_name][1])
