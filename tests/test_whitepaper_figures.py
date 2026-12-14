#!/usr/bin/env python3
"""
Tests for PathoTx-Bench Sprint 4 dense composite figure generation script:
5 Main Figures + 6 Supplementary Figures (300-DPI PNG + Vector PDF under paper/figures/).
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import sys

import numpy as np
from PIL import Image
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import scripts.generate_whitepaper_figures as gwf


EXPECTED_MAIN_FIGURES = (
    "fig1_pipeline_and_cohort_audit.png",
    "fig2_coad_benchmark_generalization.png",
    "fig3_cms_subtypes_and_biology.png",
    "fig4_spatial_attribution_and_crops.png",
    "fig5_dinov2_multitissue_cv_and_transfer.png",
)

EXPECTED_SUPP_FIGURES = (
    "figS1_loss_calibration_and_forensics.png",
    "figS2_epoch_ablation_all6_models.png",
    "figS3_coad_gene_concordance_and_scatters.png",
    "figS4_global_attention_gallery.png",
    "figS5_gene_attribution_full_gallery.png",
    "figS6_cms_audit_and_multitissue_distributions.png",
)

EXPECTED_ALL_FIGURES = EXPECTED_MAIN_FIGURES + EXPECTED_SUPP_FIGURES

LEGACY_SUPERSEDED_FIGURES = (
    "fig1_visual_abstract.png",
    "fig2_coad_architecture_and_sites.png",
    "fig3_epoch_ablation_and_cms.png",
    "fig4_biological_domains_and_hallmarks.png",
    "fig5_gene_specific_attribution.png",
    "fig6_multitissue_frozen_vs_ffpe.png",
    "fig7_phikon_vs_resnet50_and_biology.png",
    "s1_global_spatial_attention.png",
    "fig1_architecture_benchmark.png",
    "fig2_epoch_ablation_and_cms.png",
    "fig2_phikon_vs_resnet50.png",
    "fig3_biological_domains_and_hallmarks.png",
    "fig4_spatial_attention_composite.png",
    "fig4_gene_specific_attribution.png",
    "fig5_multitissue_frozen_vs_ffpe.png",
    "fig6_phikon_vs_resnet50_and_biology.png",
)

LEGACY_PLOS_TIFFS = (
    "Fig1.tif",
    "Fig2.tif",
    "Fig3.tif",
    "Fig4.tif",
    "Fig5.tif",
    "Fig6.tif",
    "Fig7.tif",
    "S1_Fig.tif",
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
    def test_zero_forbidden_strings_and_zero_kpi_jargon(self):
        patterns = _forbidden_brand_and_path_patterns()
        for rel in ("scripts/generate_whitepaper_figures.py", "tests/test_whitepaper_figures.py"):
            text = (REPO_ROOT / rel).read_text(encoding="utf-8")
            for pat in patterns:
                assert not pat.search(text), f"{rel} matched forbidden pattern {pat.pattern!r}"

        script_text = (REPO_ROOT / "scripts/generate_whitepaper_figures.py").read_text(encoding="utf-8")
        assert "PathoTx-Bench" in script_text
        assert "Sri Harsha Meghadri" in script_text
        assert not re.search(r"\bKPI\b", script_text), "Corporate KPI jargon must not appear in figure script"
        assert "TwoSlopeNorm" in script_text, "Diverging heatmaps must enforce TwoSlopeNorm(vcenter=0)"

    def test_backward_compatible_symbols_preserved(self):
        assert "ridge_cv_tuned" in gwf.MODEL_LABELS
        assert "elastic_net_tuned" in gwf.MODEL_LABELS
        assert gwf.resolve_cohort_dir().name in {"full_cohort_v2", "full_cohort_v3", "full_cohort_v4_20x"}
        assert gwf.resolve_phikon_dir().name in {"phikon_vs_resnet50_benchmark", "phikon_vs_resnet50_benchmark_v2", "sprint3_coad_parity"}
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


class TestSixDomainBHFDR:
    def test_compute_bh_fdr_q_values_exact_and_edge_cases(self):
        empty_q = gwf.compute_bh_fdr_q_values([])
        assert len(empty_q) == 0

        pvals = np.array([1e-5, 1e-3, 0.02, 0.04, 0.20, 0.80])
        qvals = gwf.compute_bh_fdr_q_values(pvals)
        expected = np.array([6e-5, 3e-3, 0.04, 0.06, 0.24, 0.80])
        np.testing.assert_allclose(qvals, expected, rtol=1e-12)

    def test_attach_domain_composite_q_values_coad(self):
        coad_hyp = json.loads(
            (REPO_ROOT / "results/full_cohort_v4_20x/hypothesis_validation/hypothesis_summary.json").read_text(
                encoding="utf-8"
            )
        )
        coad_domains = gwf.attach_domain_composite_q_values(coad_hyp["domain_validation_summary"])
        assert set(coad_domains.keys()) == {"A", "B", "C", "D", "E", "Checkpoint"}
        assert all(coad_domains[k]["overall_significant_fdr"] for k in coad_domains)


class TestEndToEndGenerationAndOutputs:
    def test_end_to_end_generation_without_svs_or_npz(self, tmp_path: Path, monkeypatch):
        """Run all non-WSI builders in an isolated tmp workspace lacking .svs or .npz."""
        cohort_tmp = tmp_path / "full_cohort_v4_20x"
        hyp_tmp = cohort_tmp / "hypothesis_validation"
        cms_tmp = cohort_tmp / "cms_stratification"
        s2_tmp = tmp_path / "sprint2_controls"
        ab_tmp = s2_tmp / "epoch_ablation_fixed_tmax"
        ph_tmp = tmp_path / "sprint3_coad_parity"
        mt_tmp = tmp_path / "sprint3_multitissue_cv"
        fig_tmp = tmp_path / "figures"
        plos_tmp = tmp_path / "plos_one" / "figures"
        for d in (cohort_tmp, hyp_tmp, cms_tmp, s2_tmp, ab_tmp, ph_tmp, mt_tmp, fig_tmp, plos_tmp):
            d.mkdir(parents=True, exist_ok=True)

        real_coad = REPO_ROOT / "results/full_cohort_v4_20x"
        for src, dst in (
            (real_coad / "final_benchmark_report.json", cohort_tmp / "final_benchmark_report.json"),
            (real_coad / "hypothesis_validation/hypothesis_summary.json", hyp_tmp / "hypothesis_summary.json"),
            (real_coad / "cms_stratification/coad_cms_stratification_summary.json", cms_tmp / "coad_cms_stratification_summary.json"),
            (REPO_ROOT / "results/sprint2_controls/transcriptomics_forensics.json", s2_tmp / "transcriptomics_forensics.json"),
            (REPO_ROOT / "results/sprint2_controls/loss_controls_table.csv", s2_tmp / "loss_controls_table.csv"),
            (REPO_ROOT / "results/sprint2_controls/multiseed_table.csv", s2_tmp / "multiseed_table.csv"),
            (REPO_ROOT / "results/sprint2_controls/deep_group_kfold.csv", s2_tmp / "deep_group_kfold.csv"),
            (REPO_ROOT / "results/sprint2_controls/patient_bootstrap_table.csv", s2_tmp / "patient_bootstrap_table.csv"),
            (REPO_ROOT / "results/sprint2_controls/camera_vif_enrichment_edge_aware_transformer.csv", s2_tmp / "camera_vif_enrichment_edge_aware_transformer.csv"),
            (REPO_ROOT / "results/sprint2_controls/camera_vif_enrichment_ridge_cv_tuned.csv", s2_tmp / "camera_vif_enrichment_ridge_cv_tuned.csv"),
            (REPO_ROOT / "results/sprint2_controls/epoch_ablation_fixed_tmax/epoch_ablation_summary.json", ab_tmp / "epoch_ablation_summary.json"),
            (REPO_ROOT / "results/sprint2_controls/epoch_ablation_fixed_tmax/epoch_curves.csv", ab_tmp / "epoch_curves.csv"),
            (REPO_ROOT / "results/sprint3_coad_parity/coad120_parity_table.csv", ph_tmp / "coad120_parity_table.csv"),
            (REPO_ROOT / "results/sprint3_coad_parity/coad120_group_kfold.csv", ph_tmp / "coad120_group_kfold.csv"),
            (REPO_ROOT / "results/sprint3_multitissue_cv/multitissue_cv_summary_table.csv", mt_tmp / "multitissue_cv_summary_table.csv"),
            (REPO_ROOT / "results/sprint3_multitissue_cv/multitissue_ensemble_controls_table.csv", mt_tmp / "multitissue_ensemble_controls_table.csv"),
            (REPO_ROOT / "results/sprint3_multitissue_cv/multitissue_transfer_table.csv", mt_tmp / "multitissue_transfer_table.csv"),
            (REPO_ROOT / "results/sprint3_multitissue_cv/multitissue_oof_backbone_swap_table.csv", mt_tmp / "multitissue_oof_backbone_swap_table.csv"),
            (REPO_ROOT / "results/sprint3_multitissue_cv/consistent_cross_tissue_biology_table.csv", mt_tmp / "consistent_cross_tissue_biology_table.csv"),
        ):
            dst.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")

        (fig_tmp / "fig1_visual_abstract.png").write_bytes(b"stale")
        (plos_tmp / "Fig1.tif").write_bytes(b"stale")

        monkeypatch.setattr(gwf, "ROOT", tmp_path)
        monkeypatch.setattr(gwf, "FIG_DIR", fig_tmp)
        monkeypatch.setattr(gwf, "PLOS_FIG_DIR", plos_tmp)
        monkeypatch.setattr(gwf, "resolve_cohort_dir", lambda: cohort_tmp)
        monkeypatch.setattr(gwf, "resolve_sprint2_controls_dir", lambda: s2_tmp)
        monkeypatch.setattr(gwf, "resolve_phikon_dir", lambda: ph_tmp)
        monkeypatch.setattr(gwf, "resolve_ablation_dir", lambda: ab_tmp)
        monkeypatch.setattr(gwf, "resolve_multitissue_dir", lambda: mt_tmp)

        gwf.main()

        assert not (fig_tmp / "fig1_visual_abstract.png").exists()
        assert not (plos_tmp / "Fig1.tif").exists()

        non_wsi_expected = (
            "fig1_pipeline_and_cohort_audit.png",
            "fig2_coad_benchmark_generalization.png",
            "fig3_cms_subtypes_and_biology.png",
            "fig5_dinov2_multitissue_cv_and_transfer.png",
            "figS1_loss_calibration_and_forensics.png",
            "figS2_epoch_ablation_all6_models.png",
            "figS3_coad_gene_concordance_and_scatters.png",
            "figS6_cms_audit_and_multitissue_distributions.png",
        )
        for png_name in non_wsi_expected:
            out_p = fig_tmp / png_name
            out_pdf = out_p.with_suffix(".pdf")
            assert out_p.is_file(), f"Missing generated PNG {png_name}"
            assert out_pdf.is_file(), f"Missing generated PDF {out_pdf.name}"
            with Image.open(out_p) as im:
                im.verify()
            with Image.open(out_p) as im:
                assert im.size[0] == 2250, f"{png_name} width {im.size[0]} != 2250"
                assert im.size[1] <= 2625, f"{png_name} height {im.size[1]} > 2625"
                assert im.mode == "RGB"

    def test_all_11_figures_and_pdfs_exist_uniform_300dpi(self):
        fig_dir = REPO_ROOT / "paper" / "figures"
        plos_dir = REPO_ROOT / "paper" / "plos_one" / "figures"
        for stale in LEGACY_SUPERSEDED_FIGURES:
            assert not (fig_dir / stale).exists(), f"Superseded figure must stay deleted: {stale}"
        for stale_tif in LEGACY_PLOS_TIFFS:
            assert not (plos_dir / stale_tif).exists(), f"Stale TIFF must stay deleted: {stale_tif}"

        for png_name in EXPECTED_ALL_FIGURES:
            fpath = fig_dir / png_name
            ppath = fpath.with_suffix(".pdf")
            assert fpath.is_file(), f"Expected figure missing: {fpath}"
            assert ppath.is_file(), f"Expected vector PDF missing: {ppath}"
            with Image.open(fpath) as im:
                im.verify()
            with Image.open(fpath) as im:
                w, h = im.size
                assert w == 2250, f"{png_name} width {w} != 2250"
                assert 600 <= h <= 2625, f"{png_name} height {h} out of [600, 2625]"
                dpi = im.info.get("dpi", (0, 0))
                assert dpi[0] == pytest.approx(300.0, abs=0.5)
                assert dpi[1] == pytest.approx(300.0, abs=0.5)
                assert im.mode == "RGB"

    def test_public_release_docs_and_tex_have_zero_placeholders_or_broken_figure_refs(self):
        docs = (
            "README.md",
            "paper/MANUSCRIPT.md",
            "paper/SUBMISSION_CHECKLIST.md",
            "paper/biorxiv/manuscript_biorxiv.tex",
            "paper/plos_one/manuscript_plos_one.tex",
            "paper/plos_one/s1_appendix.tex",
        )
        placeholders = ("[Department", "[corresponding-email", "0000-0000-0000-0000")
        stale_figs = ("fig1_visual_abstract.png", "s1_global_spatial_attention.png", "Fig7.tif")
        for rel in docs:
            txt = (REPO_ROOT / rel).read_text(encoding="utf-8")
            for ph in placeholders:
                assert ph not in txt, f"{rel} still contains placeholder {ph!r}"
            for sf in stale_figs:
                assert sf not in txt, f"{rel} still references deleted legacy figure {sf!r}"

        biorxiv_tex = (REPO_ROOT / "paper/biorxiv/manuscript_biorxiv.tex").read_text(encoding="utf-8")
        for unwanted_hdr in (
            "bioRxiv / BMC Bioinformatics PREPRINT",
            "Meghadri (v2.0 Preprint)",
            "\\lhead",
            "\\rhead",
        ):
            assert unwanted_hdr not in biorxiv_tex, (
                f"paper/biorxiv/manuscript_biorxiv.tex still contains unwanted header {unwanted_hdr!r}"
            )

        for pdf_rel in (
            "paper/biorxiv/PathoTx_Bench_bioRxiv_Preprint.pdf",
            "paper/plos_one/PathoTx_Bench_PLOS_ONE_Manuscript.pdf",
            "paper/plos_one/S1_Appendix.pdf",
        ):
            pdf_p = REPO_ROOT / pdf_rel
            assert pdf_p.is_file(), f"Compiled submission PDF missing: {pdf_rel}"
            assert pdf_p.stat().st_size > 100_000
            assert pdf_p.read_bytes()[:5] == b"%PDF-"
