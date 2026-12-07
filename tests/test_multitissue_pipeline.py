#!/usr/bin/env python3
"""
Deterministic unit tests for scripts/run_multitissue_pipeline.py:
TSS-stratified splitting, workspace symlinking, single-pass dual-backbone feature
extraction, early-stopping scheduler, zero-leakage cross-modality scaling, paired
ensembles, and Wilcoxon testing.
"""

import json
import sys
from pathlib import Path
from typing import Dict, List

import h5py
import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

import scripts.run_multitissue_pipeline as rmp  # noqa: E402
from scripts.run_full_cohort_training import (  # noqa: E402
    SlideFeatureDataset,
    collate_bag,
)
from scripts.run_multitissue_pipeline import (  # noqa: E402
    _predict_linear_cross_modality,
    _safe_wilcoxon,
    create_tss_stratified_splits,
    extract_dual_backbone_features,
    prepare_multitissue_workspace,
    run_paired_multitissue_benchmark,
    train_deep_model_early_stopping,
)
from src.train_mil import MILRegressor  # noqa: E402


def test_create_tss_stratified_splits_exact_counts_and_balance() -> None:
    tss_sizes = [20, 18, 16, 15, 12, 12, 10, 10, 10, 8, 8, 8, 7, 7, 6, 6, 5, 5, 4, 4, 3, 2, 2, 1, 1]
    assert sum(tss_sizes) == 200
    rows = []
    idx = 0
    for t_i, count in enumerate(tss_sizes):
        tss = f"{t_i + 1:02d}"
        for _ in range(count):
            rows.append({"patient_barcode": f"TCGA-{tss}-{idx:04d}", "tss_code": tss})
            idx += 1
    df = pd.DataFrame(rows)

    splits_1 = create_tss_stratified_splits(df, seed=42)
    splits_2 = create_tss_stratified_splits(df, seed=42)
    splits_other = create_tss_stratified_splits(df, seed=99)

    assert splits_1 == splits_2
    assert splits_1["test"] != splits_other["test"]
    assert (len(splits_1["train"]), len(splits_1["val"]), len(splits_1["test"])) == (140, 30, 30)

    tr_set, va_set, te_set = set(splits_1["train"]), set(splits_1["val"]), set(splits_1["test"])
    assert len(tr_set & va_set) == 0
    assert len(tr_set & te_set) == 0
    assert len(va_set & te_set) == 0
    assert len(tr_set | va_set | te_set) == 200

    # Largest TSS (20 patients) should contribute ~14 train / ~3 val / ~3 test
    assert sum(1 for p in splits_1["train"] if p.startswith("TCGA-01-")) == 14
    assert sum(1 for p in splits_1["val"] if p.startswith("TCGA-01-")) == 3
    assert sum(1 for p in splits_1["test"] if p.startswith("TCGA-01-")) == 3


def test_prepare_multitissue_workspace_and_missing_failfast(tmp_path: Path) -> None:
    manifests_dir = tmp_path / "manifests"
    manifests_dir.mkdir()
    raw_root = tmp_path / "raw"
    ws_root = tmp_path / "ws"
    res_splits = tmp_path / "splits"

    rows = []
    for i in range(10):
        pid = f"TCGA-05-{i:04d}"
        rna_uuid, f_uuid, x_uuid = f"rna-{i}", f"frz-{i}", f"ffp-{i}"
        rna_fn = f"{pid}.rna_seq.augmented_star_gene_counts.tsv"
        f_fn = f"{pid}-01A-01-TS1.svs"
        x_fn = f"{pid}-01Z-00-DX1.svs"

        (raw_root / "tcga_luad_raw" / rna_uuid).mkdir(parents=True)
        (raw_root / "tcga_luad_raw" / rna_uuid / rna_fn).write_text("dummy", encoding="utf-8")
        (raw_root / "tcga_luad_raw" / f_uuid).mkdir(parents=True)
        (raw_root / "tcga_luad_raw" / f_uuid / f_fn).write_text("dummy", encoding="utf-8")
        (raw_root / "tcga_luad_ffpe_raw" / x_uuid).mkdir(parents=True)
        (raw_root / "tcga_luad_ffpe_raw" / x_uuid / x_fn).write_text("dummy", encoding="utf-8")

        rows.append(
            {
                "patient_barcode": pid,
                "tss_code": "05",
                "sample_type": "Primary Tumor",
                "rna_uuid": rna_uuid,
                "rna_filename": rna_fn,
                "frozen_wsi_uuid": f_uuid,
                "frozen_wsi_filename": f_fn,
                "ffpe_wsi_uuid": x_uuid,
                "ffpe_wsi_filename": x_fn,
            }
        )
    paired_csv = manifests_dir / "tcga_luad_paired_200pt.csv"
    pd.DataFrame(rows).to_csv(paired_csv, index=False)

    out1 = prepare_multitissue_workspace(
        manifests_dir, raw_root, ws_root, res_splits, seed=42, cohorts=("luad",)
    )
    out2 = prepare_multitissue_workspace(
        manifests_dir, raw_root, ws_root, res_splits, seed=42, cohorts=("luad",)
    )
    assert out1["luad"]["counts"] == {"train": 7, "val": 2, "test": 1}
    assert out1 == out2
    assert (ws_root / "luad/wsi_frozen/TCGA-05-0000-01A-01-TS1.svs").is_symlink()
    assert (ws_root / "splits/luad/train_patients.json").is_file()
    assert (res_splits / "luad/test_patients.json").is_file()

    # Delete one raw FFPE slide -> must fail fast
    (raw_root / "tcga_luad_ffpe_raw/ffp-0/TCGA-05-0000-01Z-00-DX1.svs").unlink()
    with pytest.raises(FileNotFoundError, match="Missing verified raw file"):
        prepare_multitissue_workspace(
            manifests_dir, raw_root, ws_root, res_splits, seed=42, cohorts=("luad",)
        )


def test_extract_dual_backbone_features_single_pass_and_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    wsi_dir = tmp_path / "wsi"
    wsi_dir.mkdir()
    slide_path = wsi_dir / "TCGA-05-4245-01A-01-TS1.svs"
    slide_path.write_bytes(b"fake_svs")
    out_root = tmp_path / "features"

    open_calls = []

    class FakeSlide:
        dimensions = (4096, 4096)
        level_count = 2
        level_dimensions = ((4096, 4096), (512, 512))
        level_downsamples = (1.0, 8.0)
        properties = {
            "openslide.mpp-x": "0.25",
            "openslide.objective-power": "40",
        }

        def read_region(self, loc, level, size):
            return Image.new("RGB", size, color=(200, 120, 160))

        def close(self):
            pass

    def fake_opener(path: str):
        open_calls.append(path)
        return FakeSlide()

    observed_read_sizes = []

    def fake_patch_reader(wsi_path, coords, tile_size=512, num_workers=8, filter_blur=False, read_size=None):
        observed_read_sizes.append(read_size)
        imgs = [Image.new("RGB", (tile_size, tile_size), color=(i * 20 % 255, 80, 150)) for i, _ in enumerate(coords)]
        # Drop index 1 to verify both backbones drop the exact same coordinate
        kept_imgs = [img for i, img in enumerate(imgs) if i != 1]
        kept_xy = [[int(x), int(y)] for i, (x, y) in enumerate(coords) if i != 1]
        return kept_imgs, kept_xy

    class FakeExtractor:
        def __init__(self, name: str, dim: int):
            self.model_id = f"fake/{name}"
            self.feature_dim = dim
            self.backend = "fake"

        def preprocess_pil(self, batch_imgs: List[Image.Image]) -> torch.Tensor:
            # Deterministic RGB signature so output depends on input image
            arr = np.stack([np.asarray(im, dtype=np.float32).mean(axis=(0, 1)) for im in batch_imgs])
            return torch.from_numpy(arr)

        def __call__(self, x: torch.Tensor) -> torch.Tensor:
            reps = (self.feature_dim + x.shape[1] - 1) // x.shape[1]
            return x.repeat(1, reps)[:, :self.feature_dim]

    monkeypatch.setattr(
        rmp,
        "extract_valid_tile_coords",
        lambda slide, tile_size, step: [(0, 0), (1024, 0), (0, 1024), (1024, 1024)],
    )

    def fake_loader(backbone: str, device: torch.device):
        return FakeExtractor(backbone, 16 if backbone == "resnet50" else 8)

    s1 = extract_dual_backbone_features(
        wsi_dir=wsi_dir,
        out_root=out_root,
        backbones=("resnet50", "phikon"),
        tile_size=512,
        step=512,
        max_patches_per_slide=10,
        batch_size=2,
        target_mpp=0.5,
        device_str="cpu",
        use_amp=False,
        extractor_loader=fake_loader,
        slide_opener=fake_opener,
        patch_reader=fake_patch_reader,
    )
    assert s1["newly_extracted"] == 1
    assert s1["cached"] == 0
    assert len(open_calls) == 1
    # 40x (mpp=0.25) -> target_mpp=0.5 => read_size = 1024
    assert observed_read_sizes == [1024]

    rn_h5 = out_root / "resnet50/slide_features/TCGA-05-4245-01A-01-TS1.h5"
    ph_h5 = out_root / "phikon/slide_features/TCGA-05-4245-01A-01-TS1.h5"
    with h5py.File(rn_h5, "r") as f1, h5py.File(ph_h5, "r") as f2:
        assert f1["features"].shape == (3, 16)
        assert f2["features"].shape == (3, 8)
        assert np.array_equal(f1["coordinates"][:], f2["coordinates"][:])
        assert int(f1.attrs["read_size"]) == 1024
        assert np.isclose(float(f1.attrs["target_mpp"]), 0.5)

    # Second run skips cached dual-backbone slide without re-opening WSI
    s2 = extract_dual_backbone_features(
        wsi_dir=wsi_dir,
        out_root=out_root,
        backbones=("resnet50", "phikon"),
        tile_size=512,
        step=512,
        target_mpp=0.5,
        device_str="cpu",
        use_amp=False,
        extractor_loader=fake_loader,
        slide_opener=fake_opener,
        patch_reader=fake_patch_reader,
    )
    assert s2["newly_extracted"] == 0
    assert s2["cached"] == 1
    assert len(open_calls) == 1

    # Corrupt Phikon H5 + missing openslide.mpp-x -> triggers re-extraction using read_size=tile_size (512)
    ph_h5.write_bytes(b"corrupt")
    FakeSlide.properties = {}
    s3 = extract_dual_backbone_features(
        wsi_dir=wsi_dir,
        out_root=out_root,
        backbones=("resnet50", "phikon"),
        tile_size=512,
        step=512,
        target_mpp=0.5,
        device_str="cpu",
        use_amp=False,
        extractor_loader=fake_loader,
        slide_opener=fake_opener,
        patch_reader=fake_patch_reader,
    )
    assert s3["newly_extracted"] == 1
    assert s3["cached"] == 0
    assert observed_read_sizes[-1] == 512
    assert len(open_calls) == 2


def test_train_deep_model_early_stopping_and_cosine_tmax(tmp_path: Path) -> None:
    rng = np.random.default_rng(11)
    patients = [f"P{i:02d}" for i in range(12)]
    h5_dir = tmp_path / "h5"
    h5_dir.mkdir()
    records = []
    for p in patients:
        p_h5 = h5_dir / f"{p}.h5"
        with h5py.File(p_h5, "w") as hf:
            hf.create_dataset("features", data=rng.normal(0.0, 1.0, size=(6, 8)).astype(np.float32))
            hf.create_dataset("coordinates", data=np.zeros((6, 2), dtype=np.int32))
        records.append({"patient_barcode": p, "h5_paths": [str(p_h5)], "h5_path": str(p_h5)})

    expr_df = pd.DataFrame(
        rng.normal(2.0, 0.5, size=(6, len(patients))).astype(np.float32),
        index=[f"G{j}" for j in range(6)],
        columns=patients,
    )
    tr_ds = SlideFeatureDataset(records[:8], expr_df, max_patches=6, is_train=True, seed=1)
    # Zero-variance / uncorrelated tiny val target guarantees patience triggers early stop cleanly
    val_ds = SlideFeatureDataset(records[8:], expr_df * 0.0, max_patches=6, is_train=False, seed=1)
    tr_loader = DataLoader(tr_ds, batch_size=4, shuffle=False, collate_fn=collate_bag)
    val_loader = DataLoader(val_ds, batch_size=4, shuffle=False, collate_fn=collate_bag)

    m1 = MILRegressor(input_dim=8, hidden_dim=16, output_dim=6, dropout=0.1)
    _, hist1 = train_deep_model_early_stopping(
        m1, tr_loader, val_loader, torch.device("cpu"),
        epochs=20, cosine_t_max=100, patience=3, lr=1e-3, model_name="TestSlowCos",
    )
    m2 = MILRegressor(input_dim=8, hidden_dim=16, output_dim=6, dropout=0.1)
    _, hist2 = train_deep_model_early_stopping(
        m2, tr_loader, val_loader, torch.device("cpu"),
        epochs=10, cosine_t_max=10, patience=3, lr=1e-3, model_name="TestFastCos",
    )

    assert hist1["early_stopped"] is True
    assert hist1["stopped_epoch"] == hist1["best_epoch"] + 3
    assert hist1["stopped_epoch"] < 20
    # T_max=100 decays slower than T_max=10 by epoch 3
    assert hist1["history"][2]["lr"] > hist2["history"][2]["lr"]


def _write_synthetic_star_tsv(path: Path, genes: List[tuple], vals: np.ndarray) -> None:
    lines = ["# header", "gene_id\tgene_name\tgene_type\ttpm_unstranded"]
    lines.append("N_unmapped\t\t\t0")
    for (gid, gname, gtype), v in zip(genes, vals):
        lines.append(f"{gid}\t{gname}\t{gtype}\t{max(0.0, float(v)):.4f}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_zero_leakage_multitissue_benchmark_target_norm_and_ensemble(tmp_path: Path) -> None:
    manifests_dir = tmp_path / "manifests"
    ws_root = tmp_path / "ws"
    out_dir = tmp_path / "results"
    manifests_dir.mkdir()

    # Build 16 patients: 10 train, 3 val, 3 test with realistic protein_coding + panel genes
    gene_specs = [
        ("ENSG00000153563.1", "CD8A", "protein_coding"),
        ("ENSG00000167286.1", "CD3D", "protein_coding"),
        ("ENSG00000108821.1", "COL1A1", "protein_coding"),
        ("ENSG00000107796.1", "ACTA2", "protein_coding"),
        ("ENSG00000148773.1", "MKI67", "protein_coding"),
        ("ENSG00000112715.1", "VEGFA", "protein_coding"),
        ("ENSG00000141510.1", "TP53", "protein_coding"),
        ("ENSG00000120217.1", "CD274", "protein_coding"),
        ("ENSG00000211592.1", "IGKC", "IG_C_gene"),
        ("ENSG00000999999.1", "EXTRA1", "protein_coding"),
    ]
    n_patients = 16
    rng = np.random.default_rng(2026)

    cohort_ws = ws_root / "luad"
    expr_dir = cohort_ws / "expression"
    expr_dir.mkdir(parents=True)
    paired_rows = []
    pids = []

    for i in range(n_patients):
        tss = f"{(i % 4) + 1:02d}"
        pid = f"TCGA-{tss}-{i:04d}"
        pids.append(pid)
        rna_fn = f"{pid}.tsv"
        f_fn = f"{pid}-01A-TS1.svs"
        x_fn = f"{pid}-01Z-DX1.svs"

        latent = rng.normal(0.0, 1.0, size=10).astype(np.float32)
        tpm_vals = np.exp(latent) * 5.0
        _write_synthetic_star_tsv(expr_dir / rna_fn, gene_specs, tpm_vals)

        for bb, dim in (("resnet50", 12), ("phikon", 8)):
            for mod, scale, shift in (("frozen", 1.0, 0.0), ("ffpe", 3.5, 12.0)):
                stem = Path(f_fn if mod == "frozen" else x_fn).stem
                h5p = cohort_ws / f"features_{mod}" / bb / "slide_features" / f"{stem}.h5"
                h5p.parent.mkdir(parents=True, exist_ok=True)
                # Construct correlated signal so both linear and deep models learn signal
                base = np.tile(latent[:dim], (6, 1)) if dim <= 10 else np.hstack(
                    [np.tile(latent, (6, 1)), rng.normal(0, 0.2, size=(6, dim - 10))]
                )
                feats = (base[:, :dim] + rng.normal(0, 0.15, size=(6, dim))) * scale + shift
                coords = np.column_stack([np.arange(6) * 512, np.zeros(6)]).astype(np.int32)
                with h5py.File(h5p, "w") as hf:
                    hf.create_dataset("features", data=feats.astype(np.float32))
                    hf.create_dataset("coordinates", data=coords)
                    hf.attrs["mpp_x"] = 0.5
                    hf.attrs["objective_power"] = 20.0

        paired_rows.append(
            {
                "patient_barcode": pid,
                "tss_code": tss,
                "sample_type": "Primary Tumor",
                "rna_filename": rna_fn,
                "frozen_wsi_filename": f_fn,
                "ffpe_wsi_filename": x_fn,
            }
        )

    pd.DataFrame(paired_rows).to_csv(manifests_dir / "tcga_luad_paired_200pt.csv", index=False)
    split_dir = ws_root / "splits/luad"
    split_dir.mkdir(parents=True)
    (split_dir / "train_patients.json").write_text(json.dumps(pids[:10]), encoding="utf-8")
    (split_dir / "val_patients.json").write_text(json.dumps(pids[10:13]), encoding="utf-8")
    (split_dir / "test_patients.json").write_text(json.dumps(pids[13:]), encoding="utf-8")

    summary = run_paired_multitissue_benchmark(
        manifests_dir=manifests_dir,
        workspace_root=ws_root,
        out_dir=out_dir,
        cohorts=("luad",),
        modalities=("frozen", "ffpe"),
        backbones=("resnet50", "phikon"),
        deep_models=("gated_attention_mil", "foundation_lora_adapter"),
        n_genes=10,
        max_patches=6,
        epochs=2,
        cosine_t_max=10,
        patience=5,
        batch_size=4,
        seed=42,
        device_str="cpu",
    )

    luad = summary["cohorts"]["luad"]
    assert luad["split_counts"] == {"train": 10, "val": 3, "test": 3}
    assert "phikon" in luad["by_backbone"]
    assert "resnet50" in luad["by_backbone"]
    assert "frozen_vs_ffpe" in luad["by_backbone"]["phikon"]["paired_comparisons"]
    assert "paired_frozen_ffpe_ensemble" in luad["by_backbone"]["phikon"]
    assert "frozen_to_ffpe" in luad["by_backbone"]["phikon"]["cross_modality"]
    assert "zeroshot" in luad["by_backbone"]["phikon"]["cross_modality"]["frozen_to_ffpe"]
    assert "target_norm" in luad["by_backbone"]["phikon"]["cross_modality"]["frozen_to_ffpe"]
    assert "phikon_vs_resnet50" in luad
    assert (out_dir / "multitissue_benchmark_summary.json").is_file()

    # Verify zero test-set leakage in target_norm: scaling uses ONLY target training split, never test samples
    scaler_fit_only_train = StandardScaler().fit(rng.normal(12.0, 3.5, size=(10, 8)))
    from src.models.linear_baselines import LinearBaseline

    lin = LinearBaseline(model_type="ridge_cv", normalize_features=True)
    lin.fit(rng.normal(0.0, 1.0, size=(10, 8)), rng.normal(0.0, 1.0, size=(10, 4)))
    saved_mean = lin.scaler.mean_.copy()
    x_test_1 = rng.normal(12.0, 3.5, size=(3, 8))
    x_test_perturbed = x_test_1.copy()
    x_test_perturbed[1:] = 9999.0  # perturb test rows 1 and 2 massively
    pred_a = _predict_linear_cross_modality(lin, x_test_1, scaler_fit_only_train, use_target_norm=True)
    pred_b = _predict_linear_cross_modality(lin, x_test_perturbed, scaler_fit_only_train, use_target_norm=True)
    # Row 0 must be identical (zero cross-test leakage) and source_model scaler must remain untouched
    assert np.allclose(pred_a[0], pred_b[0])
    assert np.allclose(lin.scaler.mean_, saved_mean)
    w = _safe_wilcoxon(np.array([0.4, 0.5, 0.6]), np.array([0.2, 0.3, 0.4]))
    assert w["pct_a_gt_b"] == 100.0
