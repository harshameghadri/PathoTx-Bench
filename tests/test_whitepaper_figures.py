#!/usr/bin/env python3
"""
Tests for PathoTx-Bench white paper figure generation script, all 8 uniform
300-DPI PNGs under paper/figures/, and 8 LZW TIFFs under paper/plos_one/figures/.
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd
from PIL import Image
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import scripts.generate_whitepaper_figures as gwf


EXPECTED_EIGHT_FIGURES = (
    "fig1_visual_abstract.png",
    "fig2_coad_architecture_and_sites.png",
    "fig3_epoch_ablation_and_cms.png",
    "fig4_biological_domains_and_hallmarks.png",
    "fig5_gene_specific_attribution.png",
    "fig6_multitissue_frozen_vs_ffpe.png",
    "fig7_phikon_vs_resnet50_and_biology.png",
    "s1_global_spatial_attention.png",
)

EXPECTED_PLOS_TIFFS = (
    "Fig1.tif",
    "Fig2.tif",
    "Fig3.tif",
    "Fig4.tif",
    "Fig5.tif",
    "Fig6.tif",
    "Fig7.tif",
    "S1_Fig.tif",
)

LEGACY_SUPERSEDED_FIGURES = (
    "fig1_architecture_benchmark.png",
    "fig2_epoch_ablation_and_cms.png",
    "fig2_phikon_vs_resnet50.png",
    "fig3_biological_domains_and_hallmarks.png",
    "fig4_spatial_attention_composite.png",
    "fig4_gene_specific_attribution.png",
    "fig5_multitissue_frozen_vs_ffpe.png",
    "fig6_phikon_vs_resnet50_and_biology.png",
)


def _forbidden_brand_and_path_patterns() -> tuple[re.Pattern[str], ...]:
    """Build forbidden-string regexes dynamically without embedding raw literals."""
    return (
        re.compile("histo" + "-gem", re.IGNORECASE),
        re.compile("project " + "hawk" + "vision", re.IGNORECASE),
        re.compile("khur" + "dula", re.IGNORECASE),
        re.compile("plat" + "form", re.IGNORECASE),
        re.compile("full_cohort_benchmark_" + "tpm_corrected"),
        re.compile("sri" + "harsha", re.IGNORECASE),
        re.compile("gmail" + r"\.com", re.IGNORECASE),
        re.compile("Investment_" + "Analysis"),
        re.compile("Google" + "Drive"),
        re.compile("/" + "Users/"),
        re.compile("/" + "home/" + "harsha"),
        re.compile("/" + "storage/" + "harsha"),
        re.compile("/" + "mnt/" + "scratch"),
        re.compile("your" + "username"),
    )


class TestFigureScriptHygieneAndAPI:
    def test_zero_forbidden_strings_in_script_and_test(self):
        patterns = _forbidden_brand_and_path_patterns()
        for rel in ("scripts/generate_whitepaper_figures.py", "tests/test_whitepaper_figures.py"):
            text = (REPO_ROOT / rel).read_text(encoding="utf-8")
            for pat in patterns:
                assert not pat.search(text), f"{rel} matched forbidden pattern {pat.pattern!r}"

        script_text = (REPO_ROOT / "scripts/generate_whitepaper_figures.py").read_text(encoding="utf-8")
        assert "PathoTx-Bench" in script_text
        assert "Sri Harsha Meghadri" in script_text

    def test_backward_compatible_symbols_preserved(self):
        assert "ridge_cv_tuned" in gwf.MODEL_LABELS
        assert "elastic_net_tuned" in gwf.MODEL_LABELS
        assert gwf.resolve_cohort_dir().name in {"full_cohort_v2", "full_cohort_v3"}
        assert gwf.resolve_phikon_dir().name in {"phikon_vs_resnet50_benchmark", "phikon_vs_resnet50_benchmark_v2"}
        assert callable(gwf.build_fig4_spatial_attention_composite)
        assert callable(gwf.select_gene_attribution_paths)

    def test_select_gene_attribution_paths_prefers_matching_archetype_slide(self, tmp_path: Path):
        att_dir = tmp_path / "attention_heatmaps"
        att_dir.mkdir(parents=True)
        recs = []
        for pid, rat in (
            ("TCGA-AZ-4615", "High CD8A (Immune-Infiltrated / TIL-Rich)"),
            ("TCGA-AZ-6607", "High COL1A1 (Desmoplastic Fibrotic Stroma)"),
            ("TCGA-A6-6648", "High MKI67 (Proliferative Invasive Front)"),
        ):
            for gene in ("CD8A", "COL1A1", "MKI67"):
                fname = f"{pid}__edge_aware_transformer__gene_{gene}_attribution.png"
                (att_dir / fname).write_bytes(b"png")
                recs.append(
                    {
                        "patient_barcode": pid,
                        "selection_rationale": rat,
                        "model_name": "edge_aware_transformer",
                        "target_gene": gene,
                        "png_filename": fname,
                    }
                )

        selected = gwf.select_gene_attribution_paths(
            att_dir, recs, chosen_model="edge_aware_transformer"
        )
        assert [p.name for p in selected] == [
            "TCGA-AZ-4615__edge_aware_transformer__gene_CD8A_attribution.png",
            "TCGA-AZ-6607__edge_aware_transformer__gene_COL1A1_attribution.png",
            "TCGA-A6-6648__edge_aware_transformer__gene_MKI67_attribution.png",
        ]

        # Minimal fixtures lacking selection_rationale still fall back cleanly
        fallback_recs = [{"target_gene": "CD8A", "png_filename": recs[0]["png_filename"]}]
        fallback = gwf.select_gene_attribution_paths(
            att_dir, fallback_recs, chosen_model="edge_aware_transformer", genes=("CD8A",)
        )
        assert [p.name for p in fallback] == [recs[0]["png_filename"]]


class TestSixDomainBHFDR:
    def test_compute_bh_fdr_q_values_exact_and_edge_cases(self):
        empty_q = gwf.compute_bh_fdr_q_values([])
        assert len(empty_q) == 0

        pvals = np.array([1e-5, 1e-3, 0.02, 0.04, 0.20, 0.80])
        qvals = gwf.compute_bh_fdr_q_values(pvals)
        expected = np.array([6e-5, 3e-3, 0.04, 0.06, 0.24, 0.80])
        np.testing.assert_allclose(qvals, expected, rtol=1e-12)

    def test_attach_domain_composite_q_values_coad_and_luad_frozen_resnet(self):
        coad_hyp = json.loads(
            (REPO_ROOT / "results/full_cohort_v3/hypothesis_validation/hypothesis_summary.json").read_text(
                encoding="utf-8"
            )
        )
        coad_domains = gwf.attach_domain_composite_q_values(coad_hyp["domain_validation_summary"])
        assert set(coad_domains.keys()) == {"A", "B", "C", "D", "E", "Checkpoint"}
        # 6-domain BH-FDR across C (min p), Checkpoint, A, D, B, E (max p)
        assert coad_domains["C"]["composite_q_value"] == pytest.approx(
            coad_domains["C"]["overall_p_value"] * 6.0, rel=1e-6
        )
        assert coad_domains["E"]["composite_q_value"] == pytest.approx(
            coad_domains["E"]["overall_p_value"], rel=1e-6
        )
        assert all(coad_domains[k]["overall_significant_fdr"] for k in coad_domains)

        # In LUAD frozen ResNet-50, raw p=0.0184 (Domain C) and p=0.0260 (Checkpoint)
        # become non-significant (q > 0.05) once 6-domain BH-FDR is applied
        mt = json.loads((REPO_ROOT / "results/multitissue_v1/multitissue_benchmark_summary.json").read_text(encoding="utf-8"))
        luad_rn_frozen = gwf.attach_domain_composite_q_values(
            mt["cohorts"]["luad"]["by_backbone"]["resnet50"]["by_modality"]["frozen"]["hypothesis_validation"]
        )
        assert luad_rn_frozen["B"]["overall_significant_fdr"] is True
        assert luad_rn_frozen["C"]["composite_q_value"] > 0.05
        assert luad_rn_frozen["C"]["overall_significant_fdr"] is False
        assert luad_rn_frozen["Checkpoint"]["composite_q_value"] > 0.05
        assert luad_rn_frozen["Checkpoint"]["overall_significant_fdr"] is False


class TestEndToEndGenerationAndOutputs:
    def test_end_to_end_generation_without_legacy_v1_or_test_npz(self, tmp_path: Path, monkeypatch):
        """Run all non-WSI builders in an isolated tmp workspace lacking legacy v1 or test_predictions.npz."""
        cohort_tmp = tmp_path / "full_cohort_v3"
        hyp_tmp = cohort_tmp / "hypothesis_validation"
        cms_tmp = cohort_tmp / "cms_stratification"
        ab_tmp = tmp_path / "epoch_ablation_v3"
        ph_tmp = tmp_path / "phikon_vs_resnet50_benchmark_v2"
        mt_tmp = tmp_path / "multitissue_v1"
        fig_tmp = tmp_path / "figures"
        plos_tmp = tmp_path / "plos_one" / "figures"
        man_tmp = tmp_path / "manifests"
        for d in (cohort_tmp, hyp_tmp, cms_tmp, ab_tmp, ph_tmp, mt_tmp, fig_tmp, plos_tmp, man_tmp):
            d.mkdir(parents=True, exist_ok=True)

        # Copy only the tracked JSON/CSV files (deliberately omitting test_predictions.npz and attention_heatmaps)
        real_coad = REPO_ROOT / "results/full_cohort_v3"
        (cohort_tmp / "final_benchmark_report.json").write_text(
            (real_coad / "final_benchmark_report.json").read_text(encoding="utf-8"), encoding="utf-8"
        )
        (hyp_tmp / "hypothesis_summary.json").write_text(
            (real_coad / "hypothesis_validation/hypothesis_summary.json").read_text(encoding="utf-8"),
            encoding="utf-8",
        )
        (hyp_tmp / "hallmark_enrichment.csv").write_text(
            (real_coad / "hypothesis_validation/hallmark_enrichment.csv").read_text(encoding="utf-8"),
            encoding="utf-8",
        )
        (cms_tmp / "coad_cms_stratification_summary.json").write_text(
            (real_coad / "cms_stratification/coad_cms_stratification_summary.json").read_text(encoding="utf-8"),
            encoding="utf-8",
        )
        real_ab = REPO_ROOT / "results/epoch_ablation_v3"
        (ab_tmp / "epoch_ablation_summary.json").write_text(
            (real_ab / "epoch_ablation_summary.json").read_text(encoding="utf-8"), encoding="utf-8"
        )
        (ab_tmp / "epoch_curves.csv").write_text(
            (real_ab / "epoch_curves.csv").read_text(encoding="utf-8"), encoding="utf-8"
        )
        (ph_tmp / "comparison_report.json").write_text(
            (REPO_ROOT / "results/phikon_vs_resnet50_benchmark_v2/comparison_report.json").read_text(encoding="utf-8"),
            encoding="utf-8",
        )
        (mt_tmp / "multitissue_benchmark_summary.json").write_text(
            (REPO_ROOT / "results/multitissue_v1/multitissue_benchmark_summary.json").read_text(encoding="utf-8"),
            encoding="utf-8",
        )
        (man_tmp / "multitissue_manifest_summary.json").write_text(
            (REPO_ROOT / "manifests/multitissue_manifest_summary.json").read_text(encoding="utf-8"),
            encoding="utf-8",
        )

        # Put stale superseded figures to confirm cleanup
        for stale in ("fig1_architecture_benchmark.png", "fig2_phikon_vs_resnet50.png", "fig4_spatial_attention_composite.png"):
            (fig_tmp / stale).write_bytes(b"stale")

        monkeypatch.setattr(gwf, "ROOT", tmp_path)
        monkeypatch.setattr(gwf, "FIG_DIR", fig_tmp)
        monkeypatch.setattr(gwf, "PLOS_FIG_DIR", plos_tmp)
        monkeypatch.setattr(gwf, "resolve_cohort_dir", lambda: cohort_tmp)
        monkeypatch.setattr(gwf, "resolve_phikon_dir", lambda: ph_tmp)
        monkeypatch.setattr(gwf, "resolve_ablation_dir", lambda: ab_tmp)
        monkeypatch.setattr(gwf, "resolve_multitissue_dir", lambda: mt_tmp)

        gwf.main()

        for stale in ("fig1_architecture_benchmark.png", "fig2_phikon_vs_resnet50.png", "fig4_spatial_attention_composite.png"):
            assert not (fig_tmp / stale).exists()

        non_wsi_pairs = (
            ("fig1_visual_abstract.png", "Fig1.tif"),
            ("fig2_coad_architecture_and_sites.png", "Fig2.tif"),
            ("fig3_epoch_ablation_and_cms.png", "Fig3.tif"),
            ("fig4_biological_domains_and_hallmarks.png", "Fig4.tif"),
            ("fig6_multitissue_frozen_vs_ffpe.png", "Fig6.tif"),
            ("fig7_phikon_vs_resnet50_and_biology.png", "Fig7.tif"),
        )
        for png_name, tif_name in non_wsi_pairs:
            out_p = fig_tmp / png_name
            out_t = plos_tmp / tif_name
            assert out_p.is_file(), f"Missing generated figure {png_name}"
            assert out_t.is_file(), f"Missing generated TIFF {tif_name}"
            with Image.open(out_p) as im:
                im.verify()
            with Image.open(out_p) as im:
                assert im.size[0] == 2250, f"{png_name} width {im.size[0]} != 2250"
                assert im.size[1] <= 2625, f"{png_name} height {im.size[1]} > 2625"
            with Image.open(out_t) as tim:
                assert tim.size[0] == 2250
                assert tim.size[1] <= 2625
                assert tim.mode == "RGB"
                assert tim.info.get("compression") == "tiff_lzw"

    def test_all_eight_tracked_figures_and_tiffs_exist_uniform_300dpi(self):
        fig_dir = REPO_ROOT / "paper" / "figures"
        plos_dir = REPO_ROOT / "paper" / "plos_one" / "figures"
        for stale in LEGACY_SUPERSEDED_FIGURES:
            assert not (fig_dir / stale).exists(), f"Superseded figure must stay deleted: {stale}"

        for png_name, tif_name in zip(EXPECTED_EIGHT_FIGURES, EXPECTED_PLOS_TIFFS):
            fpath = fig_dir / png_name
            tpath = plos_dir / tif_name
            assert fpath.is_file(), f"Expected figure missing: {fpath}"
            assert tpath.is_file(), f"Expected PLOS TIFF missing: {tpath}"

            with Image.open(fpath) as im:
                im.verify()
            with Image.open(fpath) as im:
                w, h = im.size
                assert w == 2250, f"{png_name} width {w} != 2250"
                assert 600 <= h <= 2625, f"{png_name} height {h} out of [600, 2625]"
                dpi = im.info.get("dpi", (0, 0))
                assert dpi[0] == pytest.approx(300.0, abs=0.5)
                assert dpi[1] == pytest.approx(300.0, abs=0.5)

            with Image.open(tpath) as tim:
                tw, th = tim.size
                assert (tw, th) == (w, h), f"{tif_name} size {(tw, th)} != {(w, h)}"
                assert tim.mode == "RGB", f"{tif_name} mode {tim.mode} != RGB"
                assert tim.info.get("compression") == "tiff_lzw"
                tdpi = tim.info.get("dpi", (0, 0))
                assert tdpi[0] == pytest.approx(300.0, abs=0.5)
                assert tdpi[1] == pytest.approx(300.0, abs=0.5)
            assert tpath.stat().st_size < 10 * 1024 * 1024, (
                f"{tif_name} size {tpath.stat().st_size} exceeds 10 MB PLOS ONE limit"
            )
