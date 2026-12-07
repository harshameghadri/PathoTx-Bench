#!/usr/bin/env python3
"""
Deterministic unit tests for PathoTx-Bench multi-tissue GDC manifest builder
(using authentic GDC data.hits payload schemas) and epoch-budget ablation runner.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from scripts.build_gdc_multitissue_manifests import (
    MANIFEST_COLUMNS,
    extract_gdc_file_records,
    fetch_all_gdc_hits,
    select_matched_cohort_records,
    write_gdc_manifest,
)
from scripts.run_epoch_ablation import (
    compute_fast_pearson_summary,
    train_deep_model_with_history,
)
from src.train_mil import MILRegressor


def _make_authentic_gdc_hit(
    file_id: str,
    file_name: str,
    strategy: str,
    patient_barcode: str,
    sample_barcode: str,
    sample_type: str = "Primary Tumor",
    file_size: int = 1234567,
    md5sum: str = "0123456789abcdef0123456789abcdef",
) -> dict:
    """Build an authentic GDC /files data.hits object matching live API schema."""
    return {
        "id": file_id,
        "file_id": file_id,
        "file_name": file_name,
        "file_size": file_size,
        "md5sum": md5sum,
        "state": "released",
        "experimental_strategy": strategy,
        "cases": [
            {
                "submitter_id": patient_barcode,
                "samples": [
                    {
                        "submitter_id": sample_barcode,
                        "sample_type": sample_type,
                    }
                ],
            }
        ],
    }


class TestGDCMultitissueManifests:
    def test_fetch_all_gdc_hits_paginates_completely(self):
        pages = {
            0: {
                "data": {
                    "pagination": {"total": 3},
                    "hits": [{"file_id": "id1"}, {"file_id": "id2"}],
                }
            },
            2: {
                "data": {
                    "pagination": {"total": 3},
                    "hits": [{"file_id": "id3"}],
                }
            },
        }
        hits = fetch_all_gdc_hits(
            "TCGA-BRCA",
            "Slide Image",
            "Diagnostic Slide",
            page_size=2,
            query_fn=lambda payload: pages[payload["from"]],
        )
        assert [h["file_id"] for h in hits] == ["id1", "id2", "id3"]

    def test_extract_gdc_file_records_filters_non_primary_and_mismatches(self):
        hits = [
            _make_authentic_gdc_hit(
                "rna-1",
                "aaaa-1111.rna_seq.augmented_star_gene_counts.tsv",
                "RNA-Seq",
                "TCGA-AA-1001",
                "TCGA-AA-1001-01A",
                "Primary Tumor",
            ),
            _make_authentic_gdc_hit(
                "rna-norm",
                "bbbb-2222.rna_seq.augmented_star_gene_counts.tsv",
                "RNA-Seq",
                "TCGA-AA-1002",
                "TCGA-AA-1002-11A",
                "Solid Tissue Normal",
            ),
            _make_authentic_gdc_hit(
                "wsi-ok",
                "TCGA-AA-1001-01A-01-BS1.cccc.svs",
                "Tissue Slide",
                "TCGA-AA-1001",
                "TCGA-AA-1001-01A",
                "Primary Tumor",
            ),
            # Mismatched filename sample barcode (11A normal slide tagged with 01A case sample)
            _make_authentic_gdc_hit(
                "wsi-bad-tag",
                "TCGA-AA-1001-11A-01-TS1.dddd.svs",
                "Tissue Slide",
                "TCGA-AA-1001",
                "TCGA-AA-1001-01A",
                "Primary Tumor",
            ),
        ]

        rna_recs = extract_gdc_file_records(
            hits, "RNA-Seq", ".rna_seq.augmented_star_gene_counts.tsv", "Primary Tumor"
        )
        assert len(rna_recs) == 1
        assert rna_recs[0]["file_id"] == "rna-1"
        assert rna_recs[0]["patient_barcode"] == "TCGA-AA-1001"

        wsi_recs = extract_gdc_file_records(hits, "Tissue Slide", ".svs", "Primary Tumor")
        assert len(wsi_recs) == 1
        assert wsi_recs[0]["file_id"] == "wsi-ok"

    def test_select_matched_cohort_requires_all_three_modalities_and_writes_manifest(self, tmp_path):
        rna_recs = []
        frozen_recs = []
        ffpe_recs = []
        for idx in range(6):
            tss = "A1" if idx < 4 else "B2"
            pt = f"TCGA-{tss}-000{idx}"
            rna_recs.extend(
                extract_gdc_file_records(
                    [_make_authentic_gdc_hit(f"r-{idx}", f"r{idx}.rna_seq.augmented_star_gene_counts.tsv", "RNA-Seq", pt, f"{pt}-01A")],
                    "RNA-Seq",
                    ".rna_seq.augmented_star_gene_counts.tsv",
                )
            )
            frozen_recs.extend(
                extract_gdc_file_records(
                    [_make_authentic_gdc_hit(f"f-{idx}", f"{pt}-01A-01-TS1.svs", "Tissue Slide", pt, f"{pt}-01A")],
                    "Tissue Slide",
                    ".svs",
                )
            )
            if idx != 5:  # Patient 5 lacks FFPE DX slide and must be excluded
                ffpe_recs.extend(
                    extract_gdc_file_records(
                        [_make_authentic_gdc_hit(f"d-{idx}", f"{pt}-01Z-00-DX1.svs", "Diagnostic Slide", pt, f"{pt}-01Z")],
                        "Diagnostic Slide",
                        ".svs",
                    )
                )

        sel1 = select_matched_cohort_records(rna_recs, frozen_recs, ffpe_recs, n_patients=4, seed=42)
        sel2 = select_matched_cohort_records(rna_recs, frozen_recs, ffpe_recs, n_patients=4, seed=42)

        assert sel1 == sel2
        assert len(sel1) == 4
        assert all(r["patient_barcode"] != "TCGA-B2-0005" for r in sel1)
        assert len({r["patient_barcode"] for r in sel1}) == 4

        manifest_path = tmp_path / "test_manifest.txt"
        rows = [
            {
                "id": r["ffpe_wsi_uuid"],
                "filename": r["ffpe_wsi_filename"],
                "md5": r["ffpe_wsi_md5"],
                "size": r["ffpe_wsi_size"],
                "state": r["ffpe_wsi_state"],
            }
            for r in sel1
        ]
        write_gdc_manifest(rows, manifest_path)
        df_m = pd.read_csv(manifest_path, sep="\t")
        assert list(df_m.columns) == MANIFEST_COLUMNS
        assert len(df_m) == 4
        assert df_m["id"].nunique() == 4


class TestEpochAblationRunner:
    def test_train_deep_model_with_history_logs_all_epochs_and_restores_best(self):
        rng = np.random.default_rng(7)
        n_train, n_val, n_patches, dim, n_genes = 10, 5, 16, 24, 12
        X_tr = rng.normal(size=(n_train, n_patches, dim)).astype(np.float32)
        Y_tr = (X_tr.mean(axis=1)[:, :n_genes] * 0.8 + rng.normal(scale=0.1, size=(n_train, n_genes))).astype(np.float32)
        X_va = rng.normal(size=(n_val, n_patches, dim)).astype(np.float32)
        Y_va = (X_va.mean(axis=1)[:, :n_genes] * 0.8 + rng.normal(scale=0.1, size=(n_val, n_genes))).astype(np.float32)

        def _collate(batch):
            feats = [b[0] for b in batch]
            targets = torch.stack([b[1] for b in batch])
            patients = [f"P{i}" for i in range(len(batch))]
            coords = [torch.zeros((n_patches, 2), dtype=torch.float32) for _ in batch]
            sids = [torch.zeros(n_patches, dtype=torch.int64) for _ in batch]
            return feats, targets, patients, coords, sids

        tr_loader = DataLoader(TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(Y_tr)), batch_size=5, collate_fn=_collate)
        va_loader = DataLoader(TensorDataset(torch.from_numpy(X_va), torch.from_numpy(Y_va)), batch_size=5, collate_fn=_collate)

        torch.manual_seed(42)
        model = MILRegressor(input_dim=dim, hidden_dim=32, output_dim=n_genes, dropout=0.1)
        trained, meta, history, final_state = train_deep_model_with_history(
            model,
            tr_loader,
            va_loader,
            torch.device("cpu"),
            epochs=4,
            lr=1e-3,
            model_name="gated_attention_mil",
        )

        assert len(history) == 4
        assert [row["epoch"] for row in history] == [1, 2, 3, 4]
        assert 1 <= meta["best_epoch"] <= 4
        assert np.isfinite(meta["best_val_median_r"])
        assert np.isfinite(meta["final_val_loss"])
        assert sum(1 for r in history if r["is_best"]) >= 1
        assert set(final_state.keys()) == set(trained.state_dict().keys())

        # Verify restored model reproduces best_val_median_r
        trained.eval()
        with torch.no_grad():
            preds, _ = trained([torch.from_numpy(x) for x in X_va])
        med_r, mean_r = compute_fast_pearson_summary(preds.numpy(), Y_va)
        assert med_r == pytest.approx(meta["best_val_median_r"], abs=1e-5)
        assert np.isfinite(mean_r)
