#!/usr/bin/env python3
"""
Generate publication-grade 300-DPI uniform-dimension figures (PNG + PLOS ONE LZW TIFF)
for the PathoTx-Bench white paper directly from verified tracked JSON and CSV artifacts.

Author: Sri Harsha Meghadri
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

try:
    import openslide
except ImportError:  # pragma: no cover - optional when rendering without raw .svs
    openslide = None  # type: ignore[assignment]


ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from run_cohort_biology_and_heatmaps import compute_adaptive_heatmap_surface  # noqa: E402


DEFAULT_FIG_DIR = ROOT / "paper" / "figures"
DEFAULT_PLOS_FIG_DIR = ROOT / "paper" / "plos_one" / "figures"
FIG_DIR = DEFAULT_FIG_DIR
PLOS_FIG_DIR = DEFAULT_PLOS_FIG_DIR

TARGET_FIGURES = (
    "fig1_visual_abstract.png",
    "fig2_coad_architecture_and_sites.png",
    "fig3_epoch_ablation_and_cms.png",
    "fig4_biological_domains_and_hallmarks.png",
    "fig5_gene_specific_attribution.png",
    "fig6_multitissue_frozen_vs_ffpe.png",
    "fig7_phikon_vs_resnet50_and_biology.png",
    "s1_global_spatial_attention.png",
)

PLOS_TIFF_FIGURES = (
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

DOMAIN_ORDER = ("C", "Checkpoint", "A", "D", "B", "E")
DOMAIN_SHORT_LABELS = {
    "A": "A. Immune Infiltration",
    "B": "B. Tumor Proliferation",
    "C": "C. Desmoplastic Stroma",
    "D": "D. Angiogenesis / Vasculature",
    "E": "E. Apoptosis / Cell Death",
    "Checkpoint": "Immune Checkpoints",
}


def resolve_cohort_dir() -> Path:
    """Resolve primary full-cohort benchmark directory (preferring full_cohort_v3)."""
    v3 = ROOT / "results" / "full_cohort_v3"
    if (v3 / "final_benchmark_report.json").exists():
        return v3
    return ROOT / "results" / "full_cohort_v2"


def resolve_phikon_dir() -> Path:
    """Resolve Phikon vs. ResNet-50 benchmark directory (preferring v2)."""
    v2 = ROOT / "results" / "phikon_vs_resnet50_benchmark_v2"
    if (v2 / "comparison_report.json").exists():
        return v2
    return ROOT / "results" / "phikon_vs_resnet50_benchmark"


def resolve_ablation_dir() -> Path:
    """Resolve epoch-budget ablation results directory."""
    return ROOT / "results" / "epoch_ablation_v3"


def resolve_multitissue_dir() -> Path:
    """Resolve multi-tissue Frozen vs. FFPE results directory."""
    return ROOT / "results" / "multitissue_v1"


COHORT_DIR = resolve_cohort_dir()
PHIKON_DIR = resolve_phikon_dir()
ABLATION_DIR = resolve_ablation_dir()
MULTITISSUE_DIR = resolve_multitissue_dir()

MODEL_LABELS = {
    "edge_aware_transformer": "Edge-Aware Spatial Transformer",
    "m2ost_transformer": "M2OST Spatial Transformer",
    "cross_modal_transformer": "Cross-Modal PathGen Transformer",
    "patch_gcn_network": "Patch-GCN Microenvironment Graph",
    "gated_attention_mil": "Gated Attention MIL (Ilse et al.)",
    "foundation_lora_adapter": "LoRA Foundation Adapter (3D Attn)",
    "ridge_cv_tuned": "Tuned RidgeCV (25-Alpha Grid)",
    "elastic_net_tuned": "Tuned ElasticNet (Val Grid)",
    "elastic_net_regression": "ElasticNet (Huber Linear)",
    "random_forest": "Random Forest (100 trees)",
    "ridge_strong_regression": "Strong Ridge (alpha=10.0)",
    "ridge_regression": "Ridge Regression (alpha=1.0)",
    "mean_predictor": "Mean Predictor Baseline",
}

SHORT_MODEL_LABELS = {
    "edge_aware_transformer": "Edge-Aware",
    "cross_modal_transformer": "Cross-Modal",
    "m2ost_transformer": "M2OST",
    "patch_gcn_network": "Patch-GCN",
    "gated_attention_mil": "Gated MIL",
    "foundation_lora_adapter": "LoRA Adapter",
    "lora_foundation_adapter": "LoRA Adapter",
    "ridge_cv_tuned": "RidgeCV",
    "elastic_net_tuned": "ElasticNet (Val)",
    "elastic_net_regression": "ElasticNet",
    "elastic_net": "ElasticNet",
    "random_forest": "Random Forest",
    "ridge_strong_regression": "Ridge (a=10)",
    "ridge_regression": "Ridge (a=1)",
    "ridge_alpha10": "Ridge (a=10)",
    "mean_predictor": "Mean Baseline",
}

DEEP_KEYS = {
    "edge_aware_transformer",
    "m2ost_transformer",
    "cross_modal_transformer",
    "patch_gcn_network",
    "gated_attention_mil",
    "foundation_lora_adapter",
}


def configure_style() -> None:
    """Configure uniform PLOS ONE / bioRxiv 300-DPI matplotlib styling."""
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 7.5,
        "axes.titlesize": 9.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.0,
        "axes.linewidth": 0.8,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.dpi": 300,
    })


def _resolve_plos_dir() -> Path:
    """Resolve PLOS TIFF output directory safely even if FIG_DIR is monkeypatched."""
    if PLOS_FIG_DIR != DEFAULT_PLOS_FIG_DIR:
        return PLOS_FIG_DIR
    if FIG_DIR != DEFAULT_FIG_DIR:
        return FIG_DIR.parent / "plos_one" / "figures"
    return PLOS_FIG_DIR


def _save_figure(fig: plt.Figure, png_name: str, tif_name: str) -> None:
    """Save exact 300-DPI fixed-size PNG and RGB LZW-compressed TIFF without bbox_inches='tight'."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plos_dir = _resolve_plos_dir()
    plos_dir.mkdir(parents=True, exist_ok=True)

    png_path = FIG_DIR / png_name
    tif_path = plos_dir / tif_name
    fig.savefig(png_path, dpi=300)
    plt.close(fig)

    with Image.open(png_path) as im:
        rgb_im = im.convert("RGB")
        rgb_im.save(tif_path, format="TIFF", compression="tiff_lzw", dpi=(300, 300))


def _panel_tag(ax: plt.Axes, tag: str, x: float = -0.14, y: float = 1.04) -> None:
    """Render a consistent 11 pt bold panel tag (A, B, C, D)."""
    ax.text(
        x,
        y,
        tag,
        transform=ax.transAxes,
        fontsize=11.0,
        fontweight="bold",
        va="bottom",
        ha="left",
        color="#111111",
    )


def compute_bh_fdr_q_values(p_values: Sequence[float]) -> np.ndarray:
    """Compute Benjamini-Hochberg FDR adjusted q-values cleanly."""
    p_arr = np.asarray(p_values, dtype=float)
    n = len(p_arr)
    if n == 0:
        return np.array([], dtype=float)
    clean = np.where(np.isfinite(p_arr), np.clip(p_arr, 0.0, 1.0), 1.0)
    order = np.argsort(clean)
    sorted_p = clean[order]
    q_vals = np.zeros(n, dtype=float)
    cummin = 1.0
    for idx in range(n - 1, -1, -1):
        rank = idx + 1
        q = min(cummin, sorted_p[idx] * n / rank)
        cummin = q
        q_vals[order[idx]] = min(1.0, max(0.0, q))
    return q_vals


def attach_domain_composite_q_values(
    domains_dict: Mapping[str, Mapping[str, Any]],
    alpha: float = 0.05,
) -> Dict[str, Dict[str, Any]]:
    """Compute 6-domain BH-FDR composite_q_value across biological domains."""
    if not isinstance(domains_dict, Mapping) or not domains_dict:
        return {}
    ordered_keys = [k for k in ("A", "B", "C", "D", "E", "Checkpoint") if k in domains_dict]
    for k in domains_dict:
        if k not in ordered_keys:
            ordered_keys.append(k)

    out = {k: dict(domains_dict[k]) for k in ordered_keys}
    pvals = [
        float(out[k].get("composite_p_value", out[k].get("overall_p_value", 1.0)))
        for k in ordered_keys
    ]
    qvals = compute_bh_fdr_q_values(pvals)
    for k, qv in zip(ordered_keys, qvals):
        q_float = float(qv)
        out[k]["composite_q_value"] = q_float
        med_r = float(out[k].get("median_pearson", out[k].get("composite_pearson_r", 0.0)))
        out[k]["overall_significant_fdr"] = bool(q_float < alpha and med_r > 0.0)
    return out


def _sig_stars(val: float) -> str:
    if not np.isfinite(val):
        return "ns"
    if val < 1e-3:
        return "***"
    if val < 1e-2:
        return "**"
    if val < 0.05:
        return "*"
    return "ns"


def _draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    facecolor: str,
    edgecolor: str,
    lw: float = 0.9,
    rounding: float = 0.8,
    zorder: int = 2,
) -> FancyBboxPatch:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.35,rounding_size={rounding}",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=lw,
        zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def _draw_arrow(
    ax: plt.Axes,
    start: Tuple[float, float],
    end: Tuple[float, float],
    color: str = "#495057",
    lw: float = 1.1,
) -> None:
    arr = FancyArrowPatch(
        start,
        end,
        arrowstyle="-|>,head_length=4.0,head_width=2.6",
        color=color,
        linewidth=lw,
        zorder=4,
    )
    ax.add_patch(arr)


def build_fig1_visual_abstract(
    cohort_dir: Path = COHORT_DIR,
    multitissue_dir: Path = MULTITISSUE_DIR,
) -> None:
    """
    Figure 1 (7.5 x 5.2 in): Programmatic 3-panel Visual Abstract / Graphical Overview
    summarizing cohort hygiene (A), leakage-free architecture (B), and key outcomes (C).
    """
    cohort_rep = json.loads((cohort_dir / "final_benchmark_report.json").read_text(encoding="utf-8"))
    mt = json.loads((multitissue_dir / "multitissue_benchmark_summary.json").read_text(encoding="utf-8"))
    coad_hyp = json.loads((cohort_dir / "hypothesis_validation" / "hypothesis_summary.json").read_text(encoding="utf-8"))

    coad_ea = float(cohort_rep["deep_architectures"]["edge_aware_transformer"]["median_pearson_r"])
    coad_ea_fdr = int(cohort_rep["deep_architectures"]["edge_aware_transformer"]["significant_genes_fdr05"])
    coad_rc = float(cohort_rep["linear_baselines"]["ridge_cv_tuned"]["median_pearson_r"])
    coad_rc_fdr = int(cohort_rep["linear_baselines"]["ridge_cv_tuned"]["significant_genes_fdr05"])
    luad_ens = float(mt["cohorts"]["luad"]["by_backbone"]["phikon"]["paired_frozen_ffpe_ensemble"]["edge_aware_transformer"]["median_pearson_r"])
    brca_ens = float(mt["cohorts"]["brca"]["by_backbone"]["phikon"]["paired_frozen_ffpe_ensemble"]["edge_aware_transformer"]["median_pearson_r"])
    stroma_r = float(coad_hyp["domain_validation_summary"]["C"]["composite_pearson_r"])

    fig = plt.figure(figsize=(7.5, 5.2))
    ax = fig.add_axes([0.012, 0.015, 0.976, 0.97])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 70)
    ax.axis("off")

    # Top Title Banner
    _draw_box(ax, 1.0, 62.6, 98.0, 6.2, facecolor="#F1F5F9", edgecolor="#CBD5E1", lw=0.9, rounding=1.0)
    ax.text(
        50.0,
        66.9,
        "PathoTx-Bench: Leakage-Free Pan-Cancer WSI-to-Transcriptomics Benchmark",
        ha="center",
        va="center",
        fontsize=9.6,
        fontweight="bold",
        color="#0F172A",
    )
    ax.text(
        50.0,
        64.1,
        "857 Unique Patients  |  1,657 Matched WSI Bags (1,774 QC Extracted)  |  1,000 Protein-Coding Target Genes / Cohort",
        ha="center",
        va="center",
        fontsize=7.3,
        color="#334155",
    )

    # Outer 3 Column Containers
    col_specs = [
        (1.2, 31.2, "#F8FAFC", "#0072B2", "A", "Cohort & Hygiene Audit"),
        (34.4, 31.2, "#F8FAFC", "#009E73", "B", "pathotx + Nextflow DSL2"),
        (67.6, 31.2, "#F8FAFC", "#D55E00", "C", "Key Benchmark Outcomes"),
    ]
    for cx, cw, bg, accent, tag, hdr in col_specs:
        _draw_box(ax, cx, 1.8, cw, 58.6, facecolor=bg, edgecolor="#CBD5E1", lw=0.9, rounding=1.0)
        _draw_box(ax, cx + 0.5, 54.6, cw - 1.0, 5.2, facecolor=accent, edgecolor=accent, lw=0.5, rounding=0.7)
        ax.text(cx + 1.4, 57.2, tag, ha="left", va="center", fontsize=11.0, fontweight="bold", color="white")
        ax.text(cx + 4.4, 57.2, hdr, ha="left", va="center", fontsize=7.9, fontweight="bold", color="white")

    # Inter-column pipeline arrows
    _draw_arrow(ax, (32.7, 32.0), (34.1, 32.0), color="#334155", lw=1.3)
    _draw_arrow(ax, (65.9, 32.0), (67.3, 32.0), color="#334155", lw=1.3)

    # ---------------- Panel A Cards ----------------
    _draw_box(ax, 2.6, 38.0, 28.4, 14.2, facecolor="#FFFFFF", edgecolor="#93C5FD", lw=0.85)
    ax.text(16.8, 50.6, "Multi-Cancer TCGA Corpus", ha="center", va="top", fontsize=7.5, fontweight="bold", color="#005587")
    ax.text(
        3.5,
        47.5,
        "• COAD: N=458 pts, 859 bags (25 TSS)\n"
        "• LUAD: N=199 paired Froz/FFPE (28 TSS)\n"
        "• BRCA: N=200 paired Froz/FFPE (25 TSS)\n"
        "• 2048D ResNet-50 & 768D Phikon",
        ha="left",
        va="top",
        fontsize=6.3,
        linespacing=1.35,
        color="#1E293B",
    )

    _draw_arrow(ax, (16.8, 37.5), (16.8, 34.8), color="#0072B2", lw=1.1)

    _draw_box(ax, 2.6, 20.6, 28.4, 13.6, facecolor="#FFF7ED", edgecolor="#FDBA74", lw=0.85)
    ax.text(16.8, 32.8, "Tissue-State Mismatch Audit", ha="center", va="top", fontsize=7.5, fontweight="bold", color="#9A3412")
    ax.text(
        3.5,
        29.8,
        "• 18.1% (219/1,209) raw COAD pairs\n"
        "  mismatched Normal vs. Tumor\n"
        "• Enforce WSI == RNA sample_type\n"
        "• Test split: Primary Tumor only",
        ha="left",
        va="top",
        fontsize=6.3,
        linespacing=1.32,
        color="#1E293B",
    )

    _draw_arrow(ax, (16.8, 20.1), (16.8, 17.4), color="#0072B2", lw=1.1)

    _draw_box(ax, 2.6, 3.6, 28.4, 13.2, facecolor="#F0FDF4", edgecolor="#86EFAC", lw=0.85)
    ax.text(16.8, 15.4, "GENCODE v36 Biotype Filter", ha="center", va="top", fontsize=7.5, fontweight="bold", color="#166534")
    ax.text(
        3.5,
        12.5,
        "• Drops 39.4% (394/1,000) non-coding,\n"
        "  pseudogene & Ig V/J noise entries\n"
        "• Keeps 19,963 protein_coding (+IGKC)\n"
        "• Restores 17/19 core bio markers",
        ha="left",
        va="top",
        fontsize=6.3,
        linespacing=1.32,
        color="#1E293B",
    )

    # ---------------- Panel B Cards ----------------
    _draw_box(ax, 35.8, 38.0, 28.4, 14.2, facecolor="#FFFFFF", edgecolor="#6EE7B7", lw=0.85)
    ax.text(50.0, 50.6, "Patient- & Site-Disjoint Splits", ha="center", va="top", fontsize=7.5, fontweight="bold", color="#065F46")
    ax.text(
        36.7,
        47.5,
        "• 70/15/15% split by TCGA-XX-XXXX ID\n"
        "• Multi-slide bags stay in one split\n"
        "• 5-fold GroupKFold across 25 sites\n"
        "• Opaque samplesheet.csv contract",
        ha="left",
        va="top",
        fontsize=6.3,
        linespacing=1.35,
        color="#1E293B",
    )

    _draw_arrow(ax, (50.0, 37.5), (50.0, 34.8), color="#009E73", lw=1.1)

    _draw_box(ax, 35.8, 20.6, 28.4, 13.6, facecolor="#FFFFFF", edgecolor="#6EE7B7", lw=0.85)
    ax.text(50.0, 32.8, "MPP Tiling & 5 QC Presets", ha="center", va="top", fontsize=7.5, fontweight="bold", color="#065F46")
    ax.text(
        36.7,
        29.8,
        "• 0.50 um/px physical MPP (512 px)\n"
        "• 5 presets: standard_he, aerated,\n"
        "  mucinous, biopsy_small, pigment\n"
        "• HSV pen-ink + Laplacian blur QC",
        ha="left",
        va="top",
        fontsize=6.3,
        linespacing=1.32,
        color="#1E293B",
    )

    _draw_arrow(ax, (50.0, 20.1), (50.0, 17.4), color="#009E73", lw=1.1)

    _draw_box(ax, 35.8, 3.6, 28.4, 13.2, facecolor="#FFFFFF", edgecolor="#6EE7B7", lw=0.85)
    ax.text(50.0, 15.4, "Train-Only Norm & 13 Models", ha="center", va="top", fontsize=7.5, fontweight="bold", color="#065F46")
    ax.text(
        36.7,
        12.5,
        "• Train-only float64 patch (mu, sigma)\n"
        "• 80,000 px multi-slide graph isolation\n"
        "• RidgeCV GCV, ElasticNet, RF vs.\n"
        "  Edge-Aware, Patch-GCN, M2OST, MIL",
        ha="left",
        va="top",
        fontsize=6.3,
        linespacing=1.32,
        color="#1E293B",
    )

    # ---------------- Panel C Cards ----------------
    _draw_box(ax, 69.0, 34.0, 28.4, 18.2, facecolor="#FFFFFF", edgecolor="#FDBA74", lw=0.85)
    ax.text(83.2, 50.9, "Test Median Pearson r", ha="center", va="top", fontsize=7.5, fontweight="bold", color="#9A3412")

    # Embedded horizontal summary bar chart inside Panel C top box
    inset_ax = fig.add_axes([0.768, 0.495, 0.188, 0.192])
    bar_labels = ["BRCA 50/50", "LUAD 50/50", "RidgeCV", "Edge-Aware"]
    bar_vals = [brca_ens, luad_ens, coad_rc, coad_ea]
    bar_cols = ["#56B4E9", "#009E73", "#E69F00", "#0072B2"]
    y_in = np.arange(len(bar_labels))
    inset_ax.barh(y_in, bar_vals, color=bar_cols, height=0.60, alpha=0.95)
    inset_ax.axvline(0.25, color="#B22222", linestyle="--", linewidth=0.9)
    for idx_b, val_b in enumerate(bar_vals):
        inset_ax.text(val_b + 0.012, idx_b, f"{val_b:.4f}", va="center", ha="left", fontsize=6.1, fontweight="bold", color="#111111")
    inset_ax.set_yticks(y_in)
    inset_ax.set_yticklabels(bar_labels, fontsize=6.0)
    inset_ax.set_xlim(0.0, 0.51)
    inset_ax.set_xticks([0.0, 0.25, 0.4])
    inset_ax.tick_params(axis="x", labelsize=5.9, length=2.0)
    inset_ax.tick_params(axis="y", length=0)
    inset_ax.spines["top"].set_visible(False)
    inset_ax.spines["right"].set_visible(False)
    inset_ax.set_facecolor("white")

    _draw_box(ax, 69.0, 18.2, 28.4, 14.2, facecolor="#FFFFFF", edgecolor="#FDBA74", lw=0.85)
    ax.text(83.2, 31.0, "Temporal & Modality Calibration", ha="center", va="top", fontsize=7.4, fontweight="bold", color="#9A3412")
    ax.text(
        69.9,
        28.1,
        f"• COAD: {coad_ea_fdr} vs {coad_rc_fdr}/1,000 FDR genes\n"
        "• Early stopping required (unstopped\n"
        "  200-ep models collapse < RidgeCV)\n"
        "• Phikon > ResNet-50 on Frozen; buffers\n"
        "  Frozen->FFPE zero-shot domain shift",
        ha="left",
        va="top",
        fontsize=6.2,
        linespacing=1.28,
        color="#1E293B",
    )

    _draw_box(ax, 69.0, 3.6, 28.4, 13.2, facecolor="#FFFFFF", edgecolor="#FDBA74", lw=0.85)
    ax.text(83.2, 15.4, "Biological & Spatial Grounding", ha="center", va="top", fontsize=7.4, fontweight="bold", color="#9A3412")
    ax.text(
        69.9,
        12.5,
        f"• CMS1-CMS4: CMS1>CMS4 p=0.0019\n"
        f"• Stroma domain: r={stroma_r:.4f} (q=7.6e-12)\n"
        "• 6/6 COAD domains BH-FDR sig.\n"
        "• Input x Grad focus up to 67.69x",
        ha="left",
        va="top",
        fontsize=6.2,
        linespacing=1.32,
        color="#1E293B",
    )

    _save_figure(fig, "fig1_visual_abstract.png", "Fig1.tif")


def build_fig2_coad_architecture_and_sites(cohort_dir: Path = COHORT_DIR) -> None:
    """
    Figure 2 (7.5 x 4.6 in): TCGA-COAD 13-model leaderboard (Panel A) and 25-site
    hospital (TSS) generalization + 5-fold GroupKFold audit (Panel B).
    """
    cohort_rep = json.loads((cohort_dir / "final_benchmark_report.json").read_text(encoding="utf-8"))

    n_patients = int(cohort_rep.get("n_patients_cohort", 0))
    split_counts = cohort_rep.get("split_counts", {})
    n_train = int(split_counts.get("train", 0))
    n_val = int(split_counts.get("val", 0))
    n_test = int(split_counts.get("test", 0))
    n_slides = int(cohort_rep.get("n_slides_matched", 0))
    n_genes = int(cohort_rep.get("n_genes_evaluated", 1000))

    rows = []
    for section in ("deep_architectures", "linear_baselines"):
        for k, m in cohort_rep.get(section, {}).items():
            rows.append({
                "key": k,
                "label": SHORT_MODEL_LABELS.get(k, MODEL_LABELS.get(k, k)),
                "is_deep": k in DEEP_KEYS,
                "med_r": float(m["median_pearson_r"]),
                "med_rho": float(m["median_spearman_rho"]),
                "fdr": int(m["significant_genes_fdr05"]),
            })
    df_cur = pd.DataFrame(rows).sort_values("med_r", ascending=True).reset_index(drop=True)

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.5, 4.6), gridspec_kw={"width_ratios": [1.14, 1.0]}
    )

    # Panel A: 13-Model Cohort Leaderboard
    y_pos = np.arange(len(df_cur))
    colors = [
        "#0072B2" if r.is_deep else ("#ADB5BD" if r.key == "mean_predictor" else "#009E73")
        for _, r in df_cur.iterrows()
    ]
    ax1.barh(y_pos, df_cur["med_r"], color=colors, height=0.66, alpha=0.92)
    ax1.scatter(df_cur["med_rho"], y_pos, color="#D55E00", marker="D", s=16, zorder=5)
    ax1.axvline(0.25, color="#B22222", linestyle="--", linewidth=1.0)

    ridge_cv_row = df_cur[df_cur["key"] == "ridge_cv_tuned"]
    ridge_cv_r = float(ridge_cv_row.iloc[0]["med_r"]) if not ridge_cv_row.empty else None
    if ridge_cv_r is not None:
        ax1.axvline(ridge_cv_r, color="#009E73", linestyle=":", linewidth=1.0, alpha=0.9)

    top_deep_key = (
        df_cur[df_cur["is_deep"]].sort_values("med_r").iloc[-1]["key"]
        if df_cur["is_deep"].any()
        else None
    )
    max_x = max(float(df_cur["med_r"].max()), float(df_cur["med_rho"].max()), 0.30)

    for idx, r in df_cur.iterrows():
        x_val = max(r["med_r"], r["med_rho"])
        is_highlight = r["key"] in {top_deep_key, "ridge_cv_tuned"}
        ax1.text(
            x_val + 0.008,
            idx,
            f"{r['med_r']:.3f} | {r['med_rho']:.3f} ({r['fdr']})",
            va="center",
            ha="left",
            fontsize=6.4,
            color="#1A1A1A",
            fontweight="bold" if is_highlight else "normal",
            bbox=dict(facecolor="white", alpha=0.82, edgecolor="none", pad=0.5),
            zorder=6,
        )

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(df_cur["label"], fontsize=7.2)
    ax1.set_xlabel(f"Test Correlation (N={n_test}, {n_genes:,} Genes)", fontsize=8.0)
    ax1.set_xlim(-0.015, max(0.57, max_x + 0.19))
    ax1.set_ylim(-0.65, len(df_cur) - 0.3)
    _panel_tag(ax1, "A", x=-0.28, y=1.03)
    ax1.set_title(
        f"COAD 13-Model Benchmark (N={n_patients})",
        loc="left",
        fontsize=8.5,
        pad=6,
    )
    ax1.grid(axis="x", linestyle=":", alpha=0.45)

    legend_handles_a = [
        Patch(facecolor="#0072B2", label="Deep MIL / Spatial"),
        Patch(facecolor="#009E73", label="Linear / Ensemble"),
        plt.Line2D([0], [0], marker="D", color="w", markerfacecolor="#D55E00", markersize=4.8, label="Median rho"),
        plt.Line2D([0], [0], color="#B22222", linestyle="--", linewidth=1.0, label="KPI (r = 0.25)"),
    ]
    if ridge_cv_r is not None:
        legend_handles_a.append(
            plt.Line2D([0], [0], color="#009E73", linestyle=":", linewidth=1.0, label=f"RidgeCV ({ridge_cv_r:.3f})")
        )
    ax1.legend(
        handles=legend_handles_a,
        loc="upper center",
        bbox_to_anchor=(0.45, -0.15),
        ncol=2,
        frameon=True,
        framealpha=0.95,
        fontsize=6.5,
        columnspacing=0.9,
        handletextpad=0.5,
    )

    # Panel B: 25-Site Hospital (TSS) Generalization
    tss_audit = cohort_rep.get("tss_hospital_audit", {})
    n_unique_tss = int(tss_audit.get("n_unique_tss_cohort", 0))
    within_tss = tss_audit.get("within_tss_test", {})
    by_tss = within_tss.get("by_tss", {})
    gkf = tss_audit.get("site_disjoint_group_kfold", {})
    gkf_mean = float(gkf.get("group_kfold_mean_median_r", 0.0))
    gkf_std = float(gkf.get("group_kfold_std_median_r", 0.0))
    gkf_folds = gkf.get("folds", [])

    tss_items = sorted(by_tss.items(), key=lambda kv: (-int(kv[1].get("n_patients", 0)), kv[0]))
    site_codes = [kv[0] for kv in tss_items]
    site_ns = [int(kv[1]["n_patients"]) for kv in tss_items]
    ea_vals = [float(kv[1]["models"]["edge_aware_transformer"]) for kv in tss_items]
    rc_vals = [float(kv[1]["models"]["ridge_cv_tuned"]) for kv in tss_items]
    ea_wins = sum(1 for e, r in zip(ea_vals, rc_vals) if e > r)

    x_b = np.arange(len(site_codes))
    w_b = 0.38
    ax2.axhspan(
        gkf_mean - gkf_std,
        gkf_mean + gkf_std,
        color="#E69F00",
        alpha=0.18,
        label=f"5-Fold Site-Disjoint GroupKFold ({gkf_mean:.3f}+/-{gkf_std:.3f})",
    )
    ax2.axhline(gkf_mean, color="#CC79A7", linestyle="--", linewidth=1.1)
    ax2.bar(x_b - w_b / 2, ea_vals, width=w_b, color="#0072B2", alpha=0.92, label="Edge-Aware Spatial Transformer")
    ax2.bar(x_b + w_b / 2, rc_vals, width=w_b, color="#009E73", alpha=0.88, label="Tuned RidgeCV (25-Alpha GCV)")

    for i, (ev, rv) in enumerate(zip(ea_vals, rc_vals)):
        ax2.text(
            i - w_b / 2 - 0.02,
            ev + 0.012,
            f"{ev:.2f}",
            ha="center",
            va="bottom",
            fontsize=5.3,
            fontweight="bold",
            color="#005587",
            bbox=dict(facecolor="white", alpha=0.82, edgecolor="none", pad=0.4),
            zorder=6,
        )
        ax2.text(
            i + w_b / 2 + 0.02,
            rv + 0.008,
            f"{rv:.2f}",
            ha="center",
            va="bottom",
            fontsize=5.3,
            color="#006B4E",
            bbox=dict(facecolor="white", alpha=0.82, edgecolor="none", pad=0.4),
            zorder=6,
        )

    fold_rs = [float(f["median_r"]) for f in gkf_folds]
    fold_range = f"{min(fold_rs):.3f}-{max(fold_rs):.3f}" if fold_rs else "N/A"
    min_n_tss = int(within_tss.get("min_patients_per_tss", 5))
    ax2.text(
        0.03,
        0.96,
        (
            f"Within-TSS (n>={min_n_tss}): Edge-Aware wins {ea_wins}/{len(site_codes)}\n"
            f"Site-disjoint GroupKFold ({n_unique_tss} TSS): {gkf_mean:.4f}+/-{gkf_std:.4f}\n"
            f"Unseen-hospital fold range: {fold_range}"
        ),
        transform=ax2.transAxes,
        va="top",
        ha="left",
        fontsize=6.4,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#F8F9FA", edgecolor="#CED4DA", lw=0.7),
    )

    ax2.set_xticks(x_b)
    ax2.set_xticklabels([f"{c}\n(n={n})" for c, n in zip(site_codes, site_ns)], fontsize=7.1)
    ax2.set_ylabel("Within-Site Test Median Pearson r", fontsize=8.0)
    ax2.set_ylim(0.0, max([0.62] + ea_vals + rc_vals) + 0.14)
    _panel_tag(ax2, "B", x=-0.13, y=1.03)
    ax2.set_title(
        f"{n_unique_tss}-Site TSS & GroupKFold Audit",
        loc="left",
        fontsize=8.5,
        pad=6,
    )
    ax2.grid(axis="y", linestyle=":", alpha=0.45)
    ax2.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.15),
        ncol=1,
        frameon=True,
        framealpha=0.95,
        fontsize=6.5,
    )

    fig.subplots_adjust(left=0.175, right=0.985, top=0.89, bottom=0.25, wspace=0.33)
    _save_figure(fig, "fig2_coad_architecture_and_sites.png", "Fig2.tif")


def build_fig3_epoch_ablation_and_cms(
    ablation_dir: Path = ABLATION_DIR,
    cohort_dir: Path = COHORT_DIR,
) -> None:
    """
    Figure 3 (7.5 x 5.8 in): 45/100/200-epoch overfitting ablation (Panels A, C) and
    TCGA-COAD CMS1-CMS4 PanCanAtlas stratification + CMS1 vs CMS4 contrasts (Panels B, D).
    """
    curves_df = pd.read_csv(ablation_dir / "epoch_curves.csv")
    ab_summary = json.loads((ablation_dir / "epoch_ablation_summary.json").read_text(encoding="utf-8"))
    cohort_rep = json.loads((cohort_dir / "final_benchmark_report.json").read_text(encoding="utf-8"))
    cms_summary = json.loads(
        (cohort_dir / "cms_stratification" / "coad_cms_stratification_summary.json").read_text(encoding="utf-8")
    )

    ridge_cv_r = float(cohort_rep["linear_baselines"]["ridge_cv_tuned"]["median_pearson_r"])
    runs = ab_summary["runs"]

    fig = plt.figure(figsize=(7.5, 5.8))
    outer = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.0], width_ratios=[1.05, 1.0])

    # Panel A (Top-Left): 200-Epoch Train Loss Collapse vs Val Median r Early Peak
    ax_a1 = fig.add_subplot(outer[0, 0])
    ax_a1_loss = ax_a1.twinx()
    ax_a1_loss.spines["top"].set_visible(False)
    ax_a1_loss.spines["right"].set_linewidth(0.8)

    ep200_df = curves_df[curves_df["epoch_budget"] == 200].copy()
    curve_specs = [
        ("edge_aware_transformer", "Edge-Aware", "#0072B2"),
        ("patch_gcn_network", "Patch-GCN", "#009E73"),
        ("gated_attention_mil", "Gated MIL", "#D55E00"),
        ("foundation_lora_adapter", "LoRA", "#CC79A7"),
    ]
    peak_epochs = []
    line_handles = []
    for mkey, lbl, clr in curve_specs:
        sub = ep200_df[ep200_df["model"] == mkey].sort_values("epoch")
        if sub.empty:
            continue
        idx_best = sub["val_median_r"].idxmax()
        pk_ep = int(sub.loc[idx_best, "epoch"])
        pk_val = float(sub.loc[idx_best, "val_median_r"])
        peak_epochs.append(pk_ep)

        ln, = ax_a1.plot(
            sub["epoch"],
            sub["val_median_r"],
            color=clr,
            linewidth=1.4,
            label=f"{lbl} (ep{pk_ep}:{pk_val:.3f})",
        )
        line_handles.append(ln)
        ax_a1.scatter([pk_ep], [pk_val], color=clr, marker="*", s=45, edgecolor="#111111", linewidth=0.5, zorder=6)
        ax_a1_loss.plot(
            sub["epoch"],
            sub["train_loss"],
            color=clr,
            linestyle="--",
            linewidth=0.9,
            alpha=0.60,
        )

    ax_a1.axhline(ridge_cv_r, color="#555555", linestyle=":", linewidth=1.0)
    ep_lo, ep_hi = (min(peak_epochs), max(peak_epochs)) if peak_epochs else (9, 48)
    ax_a1.axvspan(ep_lo, ep_hi, color="#F0E442", alpha=0.22)
    ax_a1.text(
        ep_lo,
        0.384,
        f"Peak val window (ep {ep_lo}-{ep_hi})",
        fontsize=6.2,
        color="#444444",
        va="top",
        ha="left",
    )

    ax_a1.set_xlabel("Training Epoch (200-Ep Budget)", fontsize=7.8)
    ax_a1.set_ylabel("Val Median r (Solid)", fontsize=7.8)
    ax_a1_loss.set_ylabel("Train Loss (Dashed)", fontsize=7.5, color="#444444")
    ax_a1_loss.tick_params(axis="y", labelsize=6.8)
    ax_a1.set_ylim(0.135, 0.392)
    ax_a1_loss.set_ylim(0.0, 1.85)
    _panel_tag(ax_a1, "A", x=-0.16, y=1.04)
    ax_a1.set_title("Epoch Overfitting vs. Early Val Peak", loc="left", fontsize=8.4, pad=5)
    ax_a1.grid(True, linestyle=":", alpha=0.40)

    h_loss = plt.Line2D([0], [0], color="#333333", linestyle="--", linewidth=0.9, label="Train Loss")
    h_rc = plt.Line2D([0], [0], color="#555555", linestyle=":", linewidth=1.0, label=f"RidgeCV ({ridge_cv_r:.3f})")
    ax_a1.legend(
        handles=line_handles + [h_loss, h_rc],
        loc="upper right",
        fontsize=5.4,
        frameon=True,
        framealpha=0.94,
        ncol=1,
        handlelength=1.4,
    )

    # Panel B (Top-Right): TCGA-COAD CMS1-CMS4 Within-Subtype Accuracy
    ax_b1 = fig.add_subplot(outer[0, 1])
    cms_counts = cms_summary["cohort_cms_counts"]
    n_cohort_cms = int(cms_summary["n_cohort_patients"])
    msi_tbl = cms_summary["cms_vs_msi_status"]
    pancan_tbl = cms_summary["cms_vs_pancan_subtype"]
    per_cms = cms_summary["per_model_test_metrics_by_cms"]

    cms1_non_na = sum(v for k, v in msi_tbl["CMS1"].items() if k != "NA")
    cms1_msi_pct = (msi_tbl["CMS1"]["MSI-H"] / cms1_non_na * 100.0) if cms1_non_na else 0.0
    cms2_non_na = sum(v for k, v in pancan_tbl["CMS2"].items() if k != "NA")
    cms2_cin_pct = (pancan_tbl["CMS2"]["COAD_CIN"] / cms2_non_na * 100.0) if cms2_non_na else 0.0

    cms_classes = ["CMS1", "CMS2", "CMS3", "CMS4"]
    ea_cms_r = [float(per_cms["edge_aware_transformer"][c]["median_gene_pearson_r"]) for c in cms_classes]
    rc_cms_r = [float(per_cms["ridge_cv_tuned"][c]["median_gene_pearson_r"]) for c in cms_classes]
    cms_test_n = [int(per_cms["edge_aware_transformer"][c]["n_test_patients"]) for c in cms_classes]

    x_b1 = np.arange(len(cms_classes))
    w_b1 = 0.36
    ax_b1.bar(x_b1 - w_b1 / 2, ea_cms_r, width=w_b1, color="#0072B2", label="Edge-Aware")
    ax_b1.bar(x_b1 + w_b1 / 2, rc_cms_r, width=w_b1, color="#009E73", label="RidgeCV")
    ax_b1.axhline(0.25, color="#B22222", linestyle="--", linewidth=0.9, alpha=0.85, label="KPI (0.25)")

    for i, (ev, rv) in enumerate(zip(ea_cms_r, rc_cms_r)):
        ax_b1.text(i - w_b1 / 2, ev + 0.008, f"{ev:.2f}", ha="center", va="bottom", fontsize=6.4, fontweight="bold", color="#005587")
        ax_b1.text(i + w_b1 / 2, rv + 0.008, f"{rv:.2f}", ha="center", va="bottom", fontsize=6.4, color="#006B4E")

    tick_labels_b1 = []
    for c, tn in zip(cms_classes, cms_test_n):
        cnt = int(cms_counts[c])
        extra = ""
        if c == "CMS1":
            extra = f"\n{cms1_msi_pct:.0f}% MSI-H"
        elif c == "CMS2":
            extra = f"\n{cms2_cin_pct:.0f}% CIN"
        elif c == "CMS3":
            extra = "\nMetab."
        elif c == "CMS4":
            extra = "\nMesench."
        tick_labels_b1.append(f"{c} (n={tn})\nN={cnt}{extra}")

    unclass_n = int(cms_counts.get("Unclassified", 0))
    ax_b1.set_xticks(x_b1)
    ax_b1.set_xticklabels(tick_labels_b1, fontsize=6.6)
    ax_b1.set_ylabel("Within-CMS Test Median r", fontsize=7.8)
    ax_b1.set_ylim(0.0, max(ea_cms_r + rc_cms_r) + 0.11)
    _panel_tag(ax_b1, "B", x=-0.16, y=1.04)
    ax_b1.set_title(f"CMS1-CMS4 Subtypes (N={n_cohort_cms}, Uncl.={unclass_n})", loc="left", fontsize=8.0, pad=5)
    ax_b1.grid(axis="y", linestyle=":", alpha=0.45)
    ax_b1.legend(loc="upper right", fontsize=6.3, frameon=True, framealpha=0.92)

    # Panel C (Bottom-Left): Early-Stopped Best Ckpt vs Final Epoch Across 45 / 100 / 200 Budgets
    ax_a2 = fig.add_subplot(outer[1, 0])
    ab_models = [
        "edge_aware_transformer",
        "m2ost_transformer",
        "patch_gcn_network",
        "cross_modal_transformer",
        "gated_attention_mil",
        "foundation_lora_adapter",
    ]
    x_a2 = np.arange(len(ab_models))
    w_a2 = 0.20
    best_200 = [float(runs[f"{m}_ep200"]["best_ckpt_test_median_r"]) for m in ab_models]
    fin_45 = [float(runs[f"{m}_ep45"]["final_epoch_test_median_r"]) for m in ab_models]
    fin_100 = [float(runs[f"{m}_ep100"]["final_epoch_test_median_r"]) for m in ab_models]
    fin_200 = [float(runs[f"{m}_ep200"]["final_epoch_test_median_r"]) for m in ab_models]

    ax_a2.bar(x_a2 - 1.5 * w_a2, best_200, width=w_a2, color="#0072B2", label="Early-Stop Best")
    ax_a2.bar(x_a2 - 0.5 * w_a2, fin_45, width=w_a2, color="#56B4E9", label="Final (45ep)")
    ax_a2.bar(x_a2 + 0.5 * w_a2, fin_100, width=w_a2, color="#E69F00", label="Final (100ep)")
    ax_a2.bar(x_a2 + 1.5 * w_a2, fin_200, width=w_a2, color="#D55E00", label="Final (200ep)")
    ax_a2.axhline(ridge_cv_r, color="#009E73", linestyle="--", linewidth=1.1, label=f"RidgeCV ({ridge_cv_r:.3f})")

    for i in range(len(ab_models)):
        v_best = best_200[i]
        v_200 = fin_200[i]
        ax_a2.text(
            i - 1.5 * w_a2,
            v_best + 0.005,
            f"{v_best:.2f}",
            ha="center",
            va="bottom",
            fontsize=6.1,
            fontweight="bold",
            color="#004C78",
            bbox=dict(facecolor="white", alpha=0.82, edgecolor="none", pad=0.35),
            zorder=6,
        )
        ax_a2.text(
            i + 1.5 * w_a2,
            v_200 + 0.005,
            f"{v_200:.2f}",
            ha="center",
            va="bottom",
            fontsize=6.1,
            fontweight="bold",
            color="#A33B00" if v_200 < ridge_cv_r else "#0B6E4F",
            bbox=dict(facecolor="white", alpha=0.82, edgecolor="none", pad=0.35),
            zorder=6,
        )

    ax_a2.set_xticks(x_a2)
    ax_a2.set_xticklabels(["Edge-\nAware", "M2OST", "Patch-\nGCN", "Cross-\nModal", "Gated\nMIL", "LoRA"], fontsize=6.8)
    ax_a2.set_ylabel("Test Median Pearson r", fontsize=7.8)
    ax_a2.set_ylim(0.24, max(best_200 + fin_100) + 0.068)
    _panel_tag(ax_a2, "C", x=-0.16, y=1.04)
    ax_a2.set_title("Early-Stopped vs. Unstopped Final Test r", loc="left", fontsize=8.4, pad=5)
    ax_a2.grid(axis="y", linestyle=":", alpha=0.45)
    ax_a2.legend(loc="upper right", fontsize=5.9, frameon=True, framealpha=0.92, ncol=2, columnspacing=0.6)

    # Panel D (Bottom-Right): Held-Out CMS1 vs CMS4 Signature Contrasts
    ax_b2 = fig.add_subplot(outer[1, 1])
    contrasts = cms_summary["cms1_vs_cms4_signatures_test"]
    sources = [
        ("observed_targets", "Observed\nRNA"),
        ("edge_aware_transformer", "Edge-\nAware"),
        ("ridge_cv_tuned", "Tuned\nRidgeCV"),
    ]
    x_positions = np.array([0.0, 1.0, 2.0, 3.3, 4.3, 5.3])
    w_b2 = 0.35

    cms1_vals = []
    cms4_vals = []
    p_vals = []
    for cname in ("immune_cms1_gt_cms4", "stroma_cms4_gt_cms1"):
        for skey, _ in sources:
            entry = contrasts[skey][cname]
            if cname == "immune_cms1_gt_cms4":
                cms1_vals.append(float(entry["median_a"]))
                cms4_vals.append(float(entry["median_b"]))
            else:
                cms4_vals.append(float(entry["median_a"]))
                cms1_vals.append(float(entry["median_b"]))
            p_vals.append(float(entry["p_value_greater"]))

    ax_b2.bar(x_positions - w_b2 / 2, cms1_vals, width=w_b2, color="#0072B2", alpha=0.92, label=f"CMS1 (n={contrasts['observed_targets']['immune_cms1_gt_cms4']['n_a']})")
    ax_b2.bar(x_positions + w_b2 / 2, cms4_vals, width=w_b2, color="#D55E00", alpha=0.90, label=f"CMS4 (n={contrasts['observed_targets']['immune_cms1_gt_cms4']['n_b']})")
    ax_b2.axhline(0.0, color="#333333", linewidth=0.8)
    ax_b2.axvline(2.65, color="#CED4DA", linestyle="--", linewidth=1.0)

    for xp, c1, c4, pv in zip(x_positions, cms1_vals, cms4_vals, p_vals):
        top_y = max(c1, c4, 0.0) + 0.06
        sig_tag = _sig_stars(pv)
        p_txt = f"{pv:.3f}\n({sig_tag})" if sig_tag == "ns" else f"{pv:.3f}{sig_tag}"
        ax_b2.plot([xp - w_b2 / 2, xp - w_b2 / 2, xp + w_b2 / 2, xp + w_b2 / 2], [top_y - 0.02, top_y + 0.03, top_y + 0.03, top_y - 0.02], color="#222222", linewidth=0.8)
        ax_b2.text(
            xp,
            top_y + 0.05,
            p_txt,
            ha="center",
            va="bottom",
            fontsize=6.1,
            fontweight="bold" if pv < 0.05 else "normal",
            color="#1A1A1A" if pv < 0.05 else "#555555",
        )

    ax_b2.text(1.0, 1.84, "Immune\n(CMS1 > CMS4)", ha="center", va="top", fontsize=7.1, fontweight="bold", color="#005587")
    ax_b2.text(4.3, 1.84, "Stroma\n(CMS4 > CMS1)", ha="center", va="top", fontsize=7.1, fontweight="bold", color="#A33B00")

    ax_b2.set_xticks(x_positions)
    ax_b2.set_xticklabels([lbl for _, lbl in sources] * 2, fontsize=6.6)
    ax_b2.set_ylabel("Mean Z-Scored Signature", fontsize=7.8)
    ax_b2.set_ylim(-0.32, 1.92)
    _panel_tag(ax_b2, "D", x=-0.16, y=1.04)
    ax_b2.set_title("Held-Out CMS1 vs. CMS4 Contrasts (MWU)", loc="left", fontsize=8.4, pad=5)
    ax_b2.grid(axis="y", linestyle=":", alpha=0.45)
    ax_b2.legend(loc="lower left", fontsize=6.4, frameon=True, framealpha=0.94)

    fig.subplots_adjust(left=0.08, right=0.975, top=0.92, bottom=0.095, hspace=0.44, wspace=0.38)
    _save_figure(fig, "fig3_epoch_ablation_and_cms.png", "Fig3.tif")


def build_fig4_biological_domains_and_hallmarks(cohort_dir: Path = COHORT_DIR) -> None:
    """
    Figure 4 (7.5 x 4.2 in): COAD 6-domain biological composites with 6-domain BH-FDR
    composite_q_value + CD68/MPDU1 note (Panel A) and curated marker subset MWU Z-scores (Panel B).
    """
    hyp_path = cohort_dir / "hypothesis_validation" / "hypothesis_summary.json"
    hyp_summary = json.loads(hyp_path.read_text(encoding="utf-8"))
    primary_model = hyp_summary.get("best_deep_model") or hyp_summary.get("best_model") or "edge_aware_transformer"
    primary_label = SHORT_MODEL_LABELS.get(primary_model, MODEL_LABELS.get(primary_model, primary_model))

    raw_domains = hyp_summary.get("hypotheses") or hyp_summary.get("domain_validation_summary") or {}
    domains_q = attach_domain_composite_q_values(raw_domains)

    hallmark_csv = cohort_dir / "hypothesis_validation" / "hallmark_enrichment.csv"
    if hallmark_csv.exists():
        hdf = pd.read_csv(hallmark_csv)
    else:
        hdf = pd.DataFrame(hyp_summary.get("hallmark_enrichment", []))

    fig, (ax_a, ax_b) = plt.subplots(
        1, 2, figsize=(7.5, 4.2), gridspec_kw={"width_ratios": [1.06, 1.0]}
    )

    # Panel A: 6-Domain Biological Composites
    dom_rows = []
    cd68_r, cd163_r = None, None
    for dk, dv in domains_q.items():
        glist = dv.get("gene_results", [])
        gene_bits = []
        for gr in glist:
            gname = str(gr.get("gene_name", ""))
            gr_r = float(gr.get("pearson_r", 0.0))
            gene_bits.append(f"{gname} {gr_r:.2f}")
            if gname == "CD68":
                cd68_r = gr_r
            elif gname == "CD163":
                cd163_r = gr_r

        dom_rows.append({
            "key": dk,
            "name": DOMAIN_SHORT_LABELS.get(dk, dv.get("hypothesis_description", dk)),
            "comp_r": float(dv.get("composite_pearson_r", 0.0)),
            "comp_rho": float(dv.get("composite_spearman_rho", 0.0)),
            "comp_q": float(dv.get("composite_q_value", 1.0)),
            "n_sig": int(dv.get("n_significant_fdr", 0)),
            "n_genes": int(dv.get("n_genes", len(glist))),
            "gene_summary": ", ".join(gene_bits),
        })

    df_dom = pd.DataFrame(dom_rows).sort_values("comp_r", ascending=True).reset_index(drop=True)
    y_a = np.arange(len(df_dom))
    colors_a = ["#0072B2" if q < 0.05 and r >= 0.30 else "#56B4E9" for r, q in zip(df_dom["comp_r"], df_dom["comp_q"])]

    ax_a.barh(y_a, df_dom["comp_r"], color=colors_a, height=0.58, alpha=0.92, label="Composite r")
    ax_a.scatter(df_dom["comp_rho"], y_a, color="#D55E00", marker="D", s=18, zorder=5, label="Composite rho")
    ax_a.axvline(0.25, color="#B22222", linestyle="--", linewidth=1.0, label="KPI (r = 0.25)")

    for idx, row in df_dom.iterrows():
        x_txt = max(row["comp_r"], row["comp_rho"]) + 0.015
        stars = _sig_stars(row["comp_q"])
        ax_a.text(
            x_txt,
            idx,
            f"r={row['comp_r']:.3f} | q={row['comp_q']:.1e}{stars} ({row['n_sig']}/{row['n_genes']})",
            va="center",
            ha="left",
            fontsize=6.3,
            fontweight="bold" if row["comp_q"] < 1e-3 else "normal",
            color="#1A1A1A",
        )

    short_dom_names = {
        "A. Immune Infiltration": "A. Immune\nInfiltration",
        "B. Tumor Proliferation": "B. Tumor\nProliferation",
        "C. Desmoplastic Stroma": "C. Desmoplastic\nStroma",
        "D. Angiogenesis / Vasculature": "D. Angiogenesis /\nVasculature",
        "E. Apoptosis / Cell Death": "E. Apoptosis /\nCell Death",
        "Immune Checkpoints": "Immune\nCheckpoints",
    }
    ax_a.set_yticks(y_a)
    ax_a.set_yticklabels([short_dom_names.get(n, n) for n in df_dom["name"]], fontsize=7.0)
    ax_a.set_xlim(0.0, max(1.18, float(df_dom["comp_r"].max()) + 0.46))
    ax_a.set_ylim(-0.6, len(df_dom) - 0.35)
    ax_a.set_xlabel(f"Composite Signature r ({primary_label})", fontsize=7.8)
    _panel_tag(ax_a, "A", x=-0.38, y=1.03)
    ax_a.set_title("COAD 6-Domain Composites (BH-FDR)", loc="left", fontsize=8.4, pad=6)
    ax_a.grid(axis="x", linestyle=":", alpha=0.45)

    if cd68_r is not None:
        cd163_txt = f" vs CD163 r={cd163_r:.3f}" if cd163_r is not None else ""
        note_txt = f"CD68/MPDU1 Note: CD68 (r={cd68_r:.3f}, ns) overlaps\nMPDU1 at chr17p13.1 in STAR counts{cd163_txt}."
        ax_a.text(
            0.0,
            -0.31,
            note_txt,
            transform=ax_a.transAxes,
            va="top",
            ha="left",
            fontsize=6.0,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#FFF8E7", edgecolor="#E69F00", lw=0.7),
        )
    ax_a.legend(
        loc="upper center",
        bbox_to_anchor=(0.48, -0.15),
        ncol=3,
        frameon=True,
        framealpha=0.94,
        fontsize=6.0,
        columnspacing=0.6,
        handletextpad=0.4,
    )

    # Panel B: Curated Marker Subsets (One-Sided MWU Z-Score)
    score_col = "mannwhitney_z" if "mannwhitney_z" in hdf.columns else "nes"
    hdf_plot = hdf.sort_values(score_col, ascending=True).reset_index(drop=True)
    y_b = np.arange(len(hdf_plot))
    z_vals = hdf_plot[score_col].astype(float).values
    c_b = ["#009E73" if bool(s) else "#ADB5BD" for s in hdf_plot["significant_fdr"]]

    ax_b.barh(y_b, z_vals, color=c_b, height=0.62, alpha=0.92)
    ax_b.axvline(0.0, color="#222222", linewidth=0.8)

    for idx, row in hdf_plot.iterrows():
        zv = float(row[score_col])
        med_r = float(row["median_r"])
        n_pw = int(row.get("n_genes_present", row.get("n_genes_total", 0)))
        if bool(row["significant_fdr"]):
            lbl = f"Z={zv:.2f} | r={med_r:.2f} | q={float(row['fdr_q']):.1e} (n={n_pw})"
        else:
            lbl = f"Z={zv:.2f} | r={med_r:.2f} | ns (n={n_pw})"
        x_txt = max(zv, 0.0) + 0.14
        ax_b.text(
            x_txt,
            idx,
            lbl,
            va="center",
            ha="left",
            fontsize=5.8,
            color="#1A1A1A" if bool(row["significant_fdr"]) else "#555555",
            fontweight="bold" if bool(row["significant_fdr"]) else "normal",
        )

    short_pathways = []
    pw_map = {
        "Epithelial Mesenchymal Transition": "EMT",
        "Tnfa Signaling Via Nfkb": "TNFa via NFkB",
        "Il6 Jak Stat3 Signaling": "IL6-JAK-STAT3",
        "Inflammatory Response": "Inflammatory Resp.",
        "Interferon Gamma Response": "IFNg Response",
        "G2M Checkpoint": "G2M Checkpoint",
        "G2m Checkpoint": "G2M Checkpoint",
        "E2F Targets": "E2F Targets",
        "E2f Targets": "E2F Targets",
        "Myc Targets V1": "MYC Targets V1",
        "Allograft Rejection": "Allograft Rejection",
        "Angiogenesis": "Angiogenesis",
    }
    for p in hdf_plot["pathway"]:
        clean_p = str(p).replace("HALLMARK_", "").replace("_", " ").title()
        short_pathways.append(pw_map.get(clean_p, clean_p))

    ax_b.set_yticks(y_b)
    ax_b.set_yticklabels(short_pathways, fontsize=6.9)
    ax_b.set_xlim(min(-1.85, float(z_vals.min()) - 0.3), max(13.6, float(z_vals.max()) + 9.4))
    ax_b.set_xlabel("One-Sided MWU Z-Score vs. Panel", fontsize=7.8)
    _panel_tag(ax_b, "B", x=-0.42, y=1.03)
    ax_b.set_title("Curated Marker Subsets (MWU Z)", loc="left", fontsize=8.4, pad=6)
    ax_b.grid(axis="x", linestyle=":", alpha=0.45)
    ax_b.legend(
        handles=[
            Patch(facecolor="#009E73", label="Enriched (q < 0.05)"),
            Patch(facecolor="#ADB5BD", label="Not Sig. (q >= 0.05)"),
        ],
        loc="upper center",
        bbox_to_anchor=(0.48, -0.15),
        ncol=2,
        frameon=True,
        framealpha=0.94,
        fontsize=6.2,
    )

    fig.subplots_adjust(left=0.145, right=0.985, top=0.88, bottom=0.29, wspace=0.58)
    _save_figure(fig, "fig4_biological_domains_and_hallmarks.png", "Fig4.tif")


def select_gene_attribution_paths(
    att_dir: Path,
    gene_recs: list[dict],
    chosen_model: str | None = None,
    genes: tuple[str, ...] = ("CD8A", "COL1A1", "MKI67"),
) -> list[Path]:
    """Select one gene-specific attribution PNG per gene, preferring its matching High archetype slide."""
    gene_paths: list[Path] = []
    for g_sym in genes:
        candidates = [
            r
            for r in gene_recs
            if r.get("target_gene") == g_sym
            and (chosen_model is None or r.get("model_name") == chosen_model)
            and (att_dir / r["png_filename"]).exists()
        ]
        if not candidates and chosen_model is not None:
            candidates = [
                r
                for r in gene_recs
                if r.get("target_gene") == g_sym and (att_dir / r["png_filename"]).exists()
            ]
        preferred = next(
            (r for r in candidates if f"High {g_sym}" in r.get("selection_rationale", "")),
            None,
        )
        match = preferred if preferred is not None else (candidates[0] if candidates else None)
        if match is not None:
            gene_paths.append(att_dir / match["png_filename"])
    return gene_paths


def _select_gene_attribution_records(
    gene_recs: Sequence[Mapping[str, Any]],
    chosen_model: Optional[str] = None,
    genes: Tuple[str, ...] = ("CD8A", "COL1A1", "MKI67"),
) -> List[Mapping[str, Any]]:
    """Select one metadata record per target gene, preferring its matching High archetype slide."""
    selected: List[Mapping[str, Any]] = []
    for g_sym in genes:
        candidates = [
            r
            for r in gene_recs
            if r.get("target_gene") == g_sym
            and (chosen_model is None or r.get("model_name") == chosen_model)
        ]
        if not candidates and chosen_model is not None:
            candidates = [r for r in gene_recs if r.get("target_gene") == g_sym]
        preferred = next(
            (r for r in candidates if f"High {g_sym}" in str(r.get("selection_rationale", ""))),
            None,
        )
        match = preferred if preferred is not None else (candidates[0] if candidates else None)
        if match is not None:
            selected.append(match)
    return selected


def _select_global_attention_records(
    slides_recs: Sequence[Mapping[str, Any]],
    chosen_model: Optional[str] = None,
    att_dir: Optional[Path] = None,
) -> List[Mapping[str, Any]]:
    """Select the 3 COAD archetype slides for global bag attention visualization."""
    filtered = [r for r in slides_recs if (chosen_model is None or r.get("model_name") == chosen_model)]
    if not filtered:
        filtered = list(slides_recs)

    selected: List[Mapping[str, Any]] = []
    used_slides = set()
    for keyword in ("CD8A", "MKI67", "COL1A1"):
        for r in filtered:
            if att_dir is not None and not (att_dir / str(r["png_filename"])).exists():
                continue
            if keyword in str(r.get("selection_rationale", "")) and r["slide_id"] not in used_slides:
                selected.append(r)
                used_slides.add(r["slide_id"])
                break
    for r in filtered:
        if len(selected) >= 3:
            break
        if att_dir is not None and not (att_dir / str(r["png_filename"])).exists():
            continue
        if r["slide_id"] not in used_slides:
            selected.append(r)
            used_slides.add(r["slide_id"])
    return selected[:3]


def _render_native_wsi_grid(
    records: Sequence[Mapping[str, Any]],
    wsi_dir: Path,
    png_name: str,
    tif_name: str,
    cbar_label: str,
    is_gene_specific: bool,
    tile_size: int = 512,
) -> bool:
    """Render a native 3x3 7.5x7.0-in 300-DPI GridSpec directly from .svs thumbnails + saved patch weights."""
    if openslide is None or not wsi_dir.is_dir():
        return False
    svs_lookup = {p.stem: p for p in wsi_dir.glob("*.svs")}
    if not svs_lookup:
        return False
    if any(str(r.get("slide_id", "")) not in svs_lookup or "patch_x" not in r for r in records):
        return False

    fig = plt.figure(figsize=(7.5, 7.0))
    gs = fig.add_gridspec(3, 3, left=0.04, right=0.985, top=0.915, bottom=0.105, hspace=0.25, wspace=0.05)
    cmap = plt.get_cmap("YlOrRd")
    row_tags = ("A", "B", "C")
    col_headers = (
        "Raw H&E Slide",
        "Gene-Specific Input×Grad (YlOrRd)" if is_gene_specific else "Global Bag Attention (YlOrRd)",
        "Blended H&E + Top-3 (#1–#3)",
    )

    for r_idx, rec in enumerate(records[:3]):
        slide_id = str(rec["slide_id"])
        svs_path = svs_lookup[slide_id]
        slide = openslide.OpenSlide(str(svs_path))
        try:
            w0, h0 = slide.dimensions
            thumb = slide.get_thumbnail((1100, 1100)).convert("RGB")
        finally:
            slide.close()

        thumb_np = np.asarray(thumb, dtype=np.uint8)
        thumb_h, thumb_w = thumb_np.shape[:2]
        scale_x = thumb_w / float(w0)
        scale_y = thumb_h / float(h0)

        coords_np = np.column_stack([rec["patch_x"], rec["patch_y"]]).astype(np.float64)
        attn_weights = np.asarray(rec["patch_attn"], dtype=np.float64)
        rec_tile = int(
            rec.get("top_patches", [{}])[0].get("tile_size", tile_size)
            if rec.get("top_patches")
            else tile_size
        )

        norm_attn, valid, _ = compute_adaptive_heatmap_surface(
            thumb_np=thumb_np,
            coords_np=coords_np,
            attn_weights=attn_weights,
            w0=w0,
            h0=h0,
            tile_size=rec_tile,
        )
        heat_rgb = (cmap(norm_attn)[:, :, :3] * 255.0).astype(np.float32)

        heatmap_panel = np.full((thumb_h, thumb_w, 3), np.array([247.0, 248.0, 250.0]), dtype=np.float32)
        heatmap_panel[valid] = heat_rgb[valid]

        alpha_map = np.zeros((thumb_h, thumb_w, 1), dtype=np.float32)
        alpha_map[valid, 0] = (0.15 + 0.70 * norm_attn[valid]).astype(np.float32)
        blended_panel = (
            thumb_np.astype(np.float32) * (1.0 - alpha_map) + heat_rgb * alpha_map
        ).clip(0, 255).astype(np.uint8)

        panels = (thumb_np, heatmap_panel.astype(np.uint8), blended_panel)
        patient = str(rec.get("patient_barcode", slide_id[:12]))
        focus_ratio = float(rec.get("attention_stats", {}).get("focus_ratio", 0.0))
        n_patches = int(rec.get("n_patches", len(coords_np)))
        target_gene = rec.get("target_gene")
        key_genes = rec.get("key_genes", {})

        if target_gene and target_gene in key_genes:
            kv = key_genes[target_gene]
            row_desc = (
                f"{patient} | {target_gene} Input×Grad | Focus {focus_ratio:.2f}x | "
                f"{n_patches:,} patches | {target_gene}: True={kv['true_expr']:.2f}, Slide={kv['slide_only_pred_expr']:.2f}"
            )
        else:
            row_desc = (
                f"{patient} | Global Bag Attention | Focus {focus_ratio:.2f}x | "
                f"{n_patches:,} patches | {rec.get('selection_rationale', '')}"
            )

        axes_row = [fig.add_subplot(gs[r_idx, c_idx]) for c_idx in range(3)]
        for c_idx, ax in enumerate(axes_row):
            ax.imshow(panels[c_idx])
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(True)
                sp.set_linewidth(0.6)
                sp.set_color("#CBD5E1")
            if r_idx == 0:
                ax.set_title(col_headers[c_idx], fontsize=8.5, fontweight="bold", pad=16)

        # Overlay Top-3 regions on panel 2
        for tp in rec.get("top_patches", [])[:3]:
            rx = float(tp["x"]) * scale_x
            ry = float(tp["y"]) * scale_y
            rw = max(6.0, rec_tile * scale_x)
            rh = max(6.0, rec_tile * scale_y)
            rect = mpatches.Rectangle(
                (rx, ry),
                rw,
                rh,
                linewidth=1.1,
                edgecolor="#00F5D4",
                facecolor="none",
                linestyle="--",
            )
            axes_row[2].add_patch(rect)
            axes_row[2].text(
                rx,
                max(8.0, ry - 2.0),
                f"#{tp['rank']}",
                color="#00F5D4",
                fontsize=6.2,
                fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.12", facecolor="#1D1E2C", alpha=0.82, edgecolor="none"),
            )

        # Row tag (11 pt bold) + row subtitle centered cleanly above the row
        pos_l = axes_row[0].get_position()
        pos_r = axes_row[2].get_position()
        row_top = pos_l.y1
        fig.text(0.015, row_top + 0.006, row_tags[r_idx], fontsize=11.0, fontweight="bold", va="bottom", ha="left")
        fig.text(
            0.5 * (pos_l.x0 + pos_r.x1),
            row_top + 0.007,
            row_desc,
            fontsize=7.4,
            fontweight="bold",
            va="bottom",
            ha="center",
            color="#1E293B",
        )

    cax = fig.add_axes([0.23, 0.062, 0.54, 0.016])
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=0.0, vmax=1.0))
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cbar.set_label(cbar_label, fontsize=8.0, labelpad=3)
    cbar.ax.tick_params(labelsize=7.2, width=0.8)

    _save_figure(fig, png_name, tif_name)
    return True


def _stack_triptych_fallback(
    img_paths: Sequence[Path],
    png_name: str,
    tif_name: str,
    target_size: Tuple[int, int] = (2250, 2100),
) -> None:
    """Fallback when raw .svs files are absent: fit triptych PNGs cleanly onto a 2250x2100 300-DPI canvas."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plos_dir = _resolve_plos_dir()
    plos_dir.mkdir(parents=True, exist_ok=True)

    target_w, target_h = target_size
    imgs = [Image.open(p).convert("RGB") for p in img_paths[:3]]
    canvas = Image.new("RGB", (target_w, target_h), (255, 255, 255))
    n_imgs = max(1, len(imgs))
    pad = 18
    slot_h = max(1, (target_h - pad * (n_imgs + 1)) // n_imgs)

    y_cursor = pad
    for im in imgs:
        scale = min((target_w - 2 * pad) / max(1, im.width), slot_h / max(1, im.height))
        new_w = max(1, int(round(im.width * scale)))
        new_h = max(1, int(round(im.height * scale)))
        resized = im.resize((new_w, new_h), Image.Resampling.LANCZOS)
        x_off = (target_w - new_w) // 2
        y_off = y_cursor + (slot_h - new_h) // 2
        canvas.paste(resized, (x_off, y_off))
        y_cursor += slot_h + pad

    png_path = FIG_DIR / png_name
    tif_path = plos_dir / tif_name
    canvas.save(png_path, format="PNG", dpi=(300, 300), optimize=True)
    canvas.save(tif_path, format="TIFF", compression="tiff_lzw", dpi=(300, 300))


def _choose_attention_model(att_meta: Mapping[str, Any]) -> Optional[str]:
    models_gen = att_meta.get("models_generated", [])
    if "edge_aware_transformer" in models_gen:
        return "edge_aware_transformer"
    if att_meta.get("primary_model") in models_gen:
        return str(att_meta["primary_model"])
    return str(models_gen[0]) if models_gen else None


def build_fig5_gene_specific_attribution(
    cohort_dir: Path = COHORT_DIR,
    wsi_dir: Optional[Path] = None,
) -> None:
    """
    Figure 5 (7.5 x 7.0 in): Smooth, gap-free Gene-Specific Input x Grad Spatial Attribution
    rendered natively from data/wsi + attention_metadata.json (fallback to stacked PNGs if .svs absent).
    """
    att_dir = cohort_dir / "attention_heatmaps"
    meta_path = att_dir / "attention_metadata.json"
    if not meta_path.exists():
        return

    att_meta = json.loads(meta_path.read_text(encoding="utf-8"))
    chosen_model = _choose_attention_model(att_meta)
    gene_recs = att_meta.get("gene_specific_attributions", [])
    if not gene_recs:
        return

    wsi_root = wsi_dir if wsi_dir is not None else (ROOT / "data" / "wsi")
    selected_recs = _select_gene_attribution_records(gene_recs, chosen_model=chosen_model)
    if selected_recs and _render_native_wsi_grid(
        records=selected_recs,
        wsi_dir=wsi_root,
        png_name="fig5_gene_specific_attribution.png",
        tif_name="Fig5.tif",
        cbar_label="Normalized Gene-Specific Input×Grad Attribution",
        is_gene_specific=True,
    ):
        return

    gene_paths = select_gene_attribution_paths(att_dir, gene_recs, chosen_model=chosen_model)
    if gene_paths:
        _stack_triptych_fallback(
            gene_paths,
            png_name="fig5_gene_specific_attribution.png",
            tif_name="Fig5.tif",
        )


def build_s1_global_spatial_attention(
    cohort_dir: Path = COHORT_DIR,
    wsi_dir: Optional[Path] = None,
) -> None:
    """
    Supporting Figure S1 (7.5 x 7.0 in): Smooth Global Bag Attention spatial composite
    on the 3 COAD archetype slides.
    """
    att_dir = cohort_dir / "attention_heatmaps"
    meta_path = att_dir / "attention_metadata.json"
    if not meta_path.exists():
        return

    att_meta = json.loads(meta_path.read_text(encoding="utf-8"))
    chosen_model = _choose_attention_model(att_meta)
    slides_recs = att_meta.get("slides", [])
    if not slides_recs:
        return

    wsi_root = wsi_dir if wsi_dir is not None else (ROOT / "data" / "wsi")
    selected_recs = _select_global_attention_records(slides_recs, chosen_model=chosen_model)
    if selected_recs and _render_native_wsi_grid(
        records=selected_recs,
        wsi_dir=wsi_root,
        png_name="s1_global_spatial_attention.png",
        tif_name="S1_Fig.tif",
        cbar_label="Normalized Global Bag Attention Weight",
        is_gene_specific=False,
    ):
        return

    fallback_recs = _select_global_attention_records(slides_recs, chosen_model=chosen_model, att_dir=att_dir)
    fallback_paths = [att_dir / str(r["png_filename"]) for r in fallback_recs if (att_dir / str(r["png_filename"])).exists()]
    if fallback_paths:
        _stack_triptych_fallback(
            fallback_paths,
            png_name="s1_global_spatial_attention.png",
            tif_name="S1_Fig.tif",
        )


def build_fig4_spatial_attention_composite(
    cohort_dir: Path = COHORT_DIR,
    wsi_dir: Optional[Path] = None,
) -> None:
    """Backward-compatible wrapper generating Figure 5 (gene-specific) and S1 Figure (global attention)."""
    build_fig5_gene_specific_attribution(cohort_dir=cohort_dir, wsi_dir=wsi_dir)
    build_s1_global_spatial_attention(cohort_dir=cohort_dir, wsi_dir=wsi_dir)


def build_fig6_multitissue_frozen_vs_ffpe(
    multitissue_dir: Path = MULTITISSUE_DIR,
    manifests_dir: Path | None = None,
) -> None:
    """
    Figure 6 (7.5 x 6.2 in): Multi-tissue TCGA-LUAD (N=199) & TCGA-BRCA (N=200) 2x2 factorial
    (Frozen/FFPE x ResNet-50/Phikon) + 50/50 Paired Ensemble + Cross-Modality Transfer.
    """
    mt = json.loads((multitissue_dir / "multitissue_benchmark_summary.json").read_text(encoding="utf-8"))
    if manifests_dir is None:
        manifests_dir = ROOT / "manifests"
    ms_path = manifests_dir / "multitissue_manifest_summary.json"
    manifest_summary = json.loads(ms_path.read_text(encoding="utf-8")) if ms_path.exists() else {}

    model_order = [
        "edge_aware_transformer",
        "patch_gcn_network",
        "foundation_lora_adapter",
        "gated_attention_mil",
        "ridge_cv_tuned",
        "elastic_net_regression",
    ]
    short_x_labels = ["Edge-\nAware", "Patch-\nGCN", "LoRA", "Gated\nMIL", "RidgeCV", "Elastic\nNet"]
    x_pos = np.arange(len(model_order))

    fig, axes = plt.subplots(2, 2, figsize=(7.5, 6.2))

    # Top Row (Panels A & B): 2x2 Factorial + 50/50 Paired Ensemble
    factorial_specs = [
        (axes[0, 0], "luad", "TCGA-LUAD", "A"),
        (axes[0, 1], "brca", "TCGA-BRCA", "B"),
    ]
    cond_specs = [
        ("resnet50", "frozen", "Frozen (RN50)", "#9ECAE1"),
        ("resnet50", "ffpe", "FFPE (RN50)", "#FDBE85"),
        ("resnet50", "ensemble", "50/50 (RN50)", "#636363"),
        ("phikon", "frozen", "Frozen (Phikon)", "#0072B2"),
        ("phikon", "ffpe", "FFPE (Phikon)", "#D55E00"),
        ("phikon", "ensemble", "50/50 (Phikon)", "#009E73"),
    ]
    w_top = 0.135
    offsets_top = (np.arange(len(cond_specs)) - (len(cond_specs) - 1) / 2.0) * w_top

    for ax, ckey, clabel, panel_let in factorial_specs:
        coh = mt["cohorts"][ckey]
        n_aligned = int(coh["n_aligned_patients"])
        sp = coh["split_counts"]
        m_info = manifest_summary.get(clabel, {})
        n_tss = m_info.get("n_unique_tss", "?")
        n_sel = int(m_info.get("n_selected_patients", n_aligned))
        qc_note = f", {n_sel - n_aligned} blur-excl." if n_sel > n_aligned else ""

        max_y = 0.0
        for idx_c, (bb, kind, clbl, clr) in enumerate(cond_specs):
            bb_data = coh["by_backbone"][bb]
            vals = []
            for m in model_order:
                if kind == "ensemble":
                    vals.append(float(bb_data["paired_frozen_ffpe_ensemble"][m]["median_pearson_r"]))
                else:
                    md = bb_data["by_modality"][kind]
                    all_m = {**md.get("linear_baselines", {}), **md.get("deep_architectures", {})}
                    vals.append(float(all_m[m]["median_pearson_r"]))
            max_y = max(max_y, max(vals))
            ax.bar(x_pos + offsets_top[idx_c], vals, width=w_top, color=clr, alpha=0.94, label=clbl)
            if bb == "phikon" and kind == "ensemble":
                top_idx = int(np.argmax(vals))
                ax.text(
                    x_pos[top_idx] + offsets_top[idx_c] + 0.03,
                    vals[top_idx] + 0.012,
                    f"{vals[top_idx]:.4f}",
                    ha="center",
                    va="bottom",
                    fontsize=6.8,
                    fontweight="bold",
                    color="#006B4E",
                )
            elif bb == "phikon" and kind == "frozen":
                ax.text(
                    x_pos[0] + offsets_top[idx_c] - 0.05,
                    vals[0] + 0.006,
                    f"{vals[0]:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=6.4,
                    color="#005587",
                )

        ax.axhline(0.25, color="#B22222", linestyle="--", linewidth=0.9, alpha=0.8)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(short_x_labels, fontsize=6.8)
        ax.set_ylabel("Test Median Pearson r", fontsize=8.0)
        ax.set_ylim(0.0, max(0.43, max_y + 0.09))
        _panel_tag(ax, panel_let, x=-0.15, y=1.04)
        qc_short = f", {n_sel - n_aligned} excl." if n_sel > n_aligned else ""
        ax.set_title(
            f"{clabel} (N={n_aligned}, {n_tss} TSS{qc_short})",
            loc="left",
            fontsize=8.0,
            pad=5,
        )
        ax.grid(axis="y", linestyle=":", alpha=0.45)

    axes[0, 0].legend(loc="upper right", fontsize=5.8, ncol=2, frameon=True, framealpha=0.93, columnspacing=0.6)
    axes[0, 1].legend(loc="upper right", fontsize=5.8, ncol=2, frameon=True, framealpha=0.93, columnspacing=0.6)

    # Bottom Row (Panels C & D): Cross-Modality Transfer
    transfer_specs = [
        (axes[1, 0], "luad", "TCGA-LUAD", "C"),
        (axes[1, 1], "brca", "TCGA-BRCA", "D"),
    ]
    dir_specs = [
        ("resnet50", "frozen_to_ffpe", "Froz->FFPE (RN50)", "#9ECAE1", "#1F4E78"),
        ("phikon", "frozen_to_ffpe", "Froz->FFPE (Phik)", "#0072B2", "#003B5C"),
        ("resnet50", "ffpe_to_frozen", "FFPE->Froz (RN50)", "#FDBE85", "#994D00"),
        ("phikon", "ffpe_to_frozen", "FFPE->Froz (Phik)", "#D55E00", "#732C00"),
    ]
    w_bot = 0.19
    offsets_bot = (np.arange(len(dir_specs)) - (len(dir_specs) - 1) / 2.0) * w_bot

    for ax, ckey, clabel, panel_let in transfer_specs:
        coh = mt["cohorts"][ckey]
        all_vals = []
        for idx_d, (bb, direction, dlbl, bar_clr, edge_clr) in enumerate(dir_specs):
            cm = coh["by_backbone"][bb]["cross_modality"][direction]
            tn_vals = [float(cm["target_norm"][m]["median_pearson_r"]) for m in model_order]
            zs_vals = [float(cm["zeroshot"][m]["median_pearson_r"]) for m in model_order]
            all_vals.extend(tn_vals + zs_vals)

            ax.bar(
                x_pos + offsets_bot[idx_d],
                tn_vals,
                width=w_bot,
                color=bar_clr,
                alpha=0.90,
                label=f"{dlbl}",
            )
            ax.scatter(
                x_pos + offsets_bot[idx_d],
                zs_vals,
                facecolor="white",
                edgecolor=edge_clr,
                linewidth=1.0,
                s=16,
                zorder=5,
                label="Zero-Shot" if idx_d == 1 else None,
            )

            if ckey == "brca" and bb == "phikon" and direction == "frozen_to_ffpe":
                pg_idx = model_order.index("patch_gcn_network")
                ax.annotate(
                    f"Patch-GCN\nZS={zs_vals[pg_idx]:.3f}\nTN={tn_vals[pg_idx]:.3f}",
                    xy=(x_pos[pg_idx] + offsets_bot[idx_d], zs_vals[pg_idx]),
                    xytext=(x_pos[pg_idx] - 1.15, zs_vals[pg_idx] + 0.03),
                    fontsize=5.9,
                    fontweight="bold",
                    color="#003B5C",
                    arrowprops=dict(arrowstyle="->", color="#003B5C", lw=0.7, shrinkB=3),
                )

        ax.axhline(0.0, color="#222222", linewidth=0.8)
        ax.axhline(0.25, color="#B22222", linestyle="--", linewidth=0.9, alpha=0.7)
        if ckey == "brca":
            ax.text(
                0.0,
                -0.21,
                "RN50 Frozen->FFPE collapses (-0.026 to +0.071);\nPhikon preserves morphology across fixation shifts.",
                transform=ax.transAxes,
                fontsize=5.9,
                va="top",
                ha="left",
                bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFF5F5", edgecolor="#D55E00", lw=0.7),
            )

        ax.set_xticks(x_pos)
        ax.set_xticklabels(short_x_labels, fontsize=6.8)
        ax.set_ylabel("Transfer Median Pearson r", fontsize=8.0)
        ax.set_ylim(min(-0.055, min(all_vals) - 0.025), max(0.39, max(all_vals) + 0.09))
        _panel_tag(ax, panel_let, x=-0.15, y=1.04)
        ax.set_title(
            f"{clabel} Cross-Modality (Target-Norm vs. ZS)",
            loc="left",
            fontsize=8.1,
            pad=5,
        )
        ax.grid(axis="y", linestyle=":", alpha=0.45)

    axes[1, 0].legend(loc="upper right", fontsize=5.6, ncol=2, frameon=True, framealpha=0.93, columnspacing=0.6)
    axes[1, 1].legend(loc="upper right", fontsize=5.6, ncol=2, frameon=True, framealpha=0.93, columnspacing=0.6)

    fig.subplots_adjust(left=0.088, right=0.985, top=0.93, bottom=0.135, hspace=0.42, wspace=0.25)
    _save_figure(fig, "fig6_multitissue_frozen_vs_ffpe.png", "Fig6.tif")


def build_fig7_phikon_vs_resnet50_and_biology(
    phikon_dir: Path = PHIKON_DIR,
    cohort_dir: Path = COHORT_DIR,
    multitissue_dir: Path = MULTITISSUE_DIR,
) -> None:
    """
    Figure 7 (7.5 x 4.4 in): Paired Phikon minus ResNet-50 gene-level Wilcoxon deltas across
    COAD-120pt, LUAD, and BRCA (Panel A), plus cross-tissue 6-domain biological heatmap (Panel B).
    """
    comp_rep = json.loads((phikon_dir / "comparison_report.json").read_text(encoding="utf-8"))
    mt = json.loads((multitissue_dir / "multitissue_benchmark_summary.json").read_text(encoding="utf-8"))
    coad_hyp = json.loads(
        (cohort_dir / "hypothesis_validation" / "hypothesis_summary.json").read_text(encoding="utf-8")
    )

    fig, (ax_a, ax_b) = plt.subplots(
        1, 2, figsize=(7.5, 4.4), gridspec_kw={"width_ratios": [1.0, 1.38]}
    )

    # Panel A: Paired Phikon minus ResNet-50 Wilcoxon Deltas
    n_coad_120 = int(comp_rep.get("cohort", {}).get("n_patients_total", 120))
    coad_deltas = comp_rep["head_to_head_delta_phikon_minus_resnet50"]
    luad_n = int(mt["cohorts"]["luad"]["n_aligned_patients"])
    brca_n = int(mt["cohorts"]["brca"]["n_aligned_patients"])

    cohort_columns = [
        ("coad_120", f"COAD\n120pt"),
        ("luad_frozen", f"LUAD\nFroz"),
        ("luad_ffpe", f"LUAD\nFFPE"),
        ("brca_frozen", f"BRCA\nFroz"),
        ("brca_ffpe", f"BRCA\nFFPE"),
    ]
    model_rows = [
        ("edge_aware_transformer", "Edge-Aware"),
        ("patch_gcn_network", "Patch-GCN"),
        ("foundation_lora_adapter", "LoRA Adapter"),
        ("gated_attention_mil", "Gated MIL"),
        ("ridge_cv_tuned", "RidgeCV"),
        ("elastic_net_regression", "ElasticNet"),
    ]

    delta_mat = np.full((len(model_rows), len(cohort_columns)), np.nan, dtype=float)
    text_mat = [["" for _ in cohort_columns] for _ in model_rows]

    for c_idx, (ckey, _) in enumerate(cohort_columns):
        for r_idx, (mkey, _) in enumerate(model_rows):
            if ckey == "coad_120":
                coad_alias = {
                    "foundation_lora_adapter": "lora_foundation_adapter",
                    "elastic_net_regression": "elastic_net",
                }.get(mkey, mkey)
                rec = coad_deltas.get(coad_alias)
                if rec is None:
                    text_mat[r_idx][c_idx] = "N/A"
                    continue
                d_val = float(rec["delta_median_pearson_r"])
                pct = float(rec["pct_genes_phikon_higher_r"])
                pv = float(rec["wilcoxon_p_value"])
            else:
                tissue, mod = ckey.split("_", 1)
                rec = mt["cohorts"][tissue]["phikon_vs_resnet50"][mod].get(mkey)
                if rec is None:
                    text_mat[r_idx][c_idx] = "N/A"
                    continue
                d_val = float(rec["median_diff"])
                pct = float(rec["pct_a_gt_b"])
                pv = float(rec["p_value"])

            delta_mat[r_idx, c_idx] = d_val
            stars = _sig_stars(pv)
            tag = stars if stars != "ns" else "ns"
            text_mat[r_idx][c_idx] = f"{d_val:+.3f}\n{pct:.0f}%{tag}"

    cmap_a = matplotlib.colormaps["RdBu_r"].with_extremes(bad="#F1F3F5")
    im_a = ax_a.imshow(np.ma.masked_invalid(delta_mat), cmap=cmap_a, vmin=-0.04, vmax=0.11, aspect="auto")

    for r_idx in range(len(model_rows)):
        for c_idx in range(len(cohort_columns)):
            val = delta_mat[r_idx, c_idx]
            txt = text_mat[r_idx][c_idx]
            if np.isnan(val):
                ax_a.text(c_idx, r_idx, txt, ha="center", va="center", fontsize=6.2, color="#6C757D")
            else:
                txt_col = "white" if (val > 0.075 or val < -0.025) else "#111111"
                ax_a.text(
                    c_idx,
                    r_idx,
                    txt,
                    ha="center",
                    va="center",
                    fontsize=6.2,
                    fontweight="bold" if val >= 0.03 else "normal",
                    color=txt_col,
                )

    ax_a.set_xticks(np.arange(len(cohort_columns)))
    ax_a.set_xticklabels([lbl for _, lbl in cohort_columns], fontsize=6.6)
    ax_a.set_yticks(np.arange(len(model_rows)))
    ax_a.set_yticklabels([lbl for _, lbl in model_rows], fontsize=6.9)
    _panel_tag(ax_a, "A", x=-0.34, y=1.04)
    ax_a.set_title("Phikon - RN50 Wilcoxon Deltas", loc="left", fontsize=8.2, pad=6)
    cbar_a = fig.colorbar(im_a, ax=ax_a, fraction=0.045, pad=0.025)
    cbar_a.set_label("Delta r", fontsize=7.2, labelpad=2)
    cbar_a.ax.tick_params(labelsize=6.4)

    ax_a.text(
        0.0,
        -0.19,
        f"SSL Caveat: Phikon (iBOT pan-TCGA >40M tiles) had unlabeled WSI\n"
        f"exposure (0 RNA targets). COAD N={n_coad_120}, LUAD N={luad_n}, BRCA N={brca_n}.",
        transform=ax_a.transAxes,
        va="top",
        ha="left",
        fontsize=5.9,
        color="#444444",
    )

    # Panel B: Cross-Tissue 6-Domain Composite Predictability Heatmap
    coad_hyps = attach_domain_composite_q_values(
        coad_hyp.get("hypotheses") or coad_hyp.get("domain_validation_summary") or {}
    )
    bio_columns: List[Tuple[str, Mapping[str, Mapping[str, Any]]]] = [
        ("COAD\nRN50", coad_hyps),
    ]
    for tissue, t_lbl in (("luad", "LUAD"), ("brca", "BRCA")):
        for mod, m_lbl in (("frozen", "Froz"), ("ffpe", "FFPE")):
            for bb, b_lbl in (("resnet50", "RN50"), ("phikon", "Phik")):
                md = mt["cohorts"][tissue]["by_backbone"][bb]["by_modality"][mod]
                hyps_q = attach_domain_composite_q_values(md.get("hypothesis_validation", {}))
                bio_columns.append((f"{t_lbl}\n{m_lbl}\n{b_lbl}", hyps_q))

    bio_mat = np.full((len(DOMAIN_ORDER), len(bio_columns)), np.nan, dtype=float)
    bio_text = [["" for _ in bio_columns] for _ in DOMAIN_ORDER]

    for c_idx, (_, hdict) in enumerate(bio_columns):
        for r_idx, dkey in enumerate(DOMAIN_ORDER):
            dv = hdict.get(dkey, {})
            comp_r = float(dv.get("composite_pearson_r", np.nan))
            comp_q = float(dv.get("composite_q_value", 1.0))
            med_r = float(dv.get("median_pearson", comp_r))
            bio_mat[r_idx, c_idx] = comp_r
            sig = bool(comp_q < 0.05 and med_r > 0.0)
            stars = _sig_stars(comp_q) if sig else "ns"
            bio_text[r_idx][c_idx] = f"{comp_r:.2f}\n{stars}"

    im_b = ax_b.imshow(bio_mat, cmap="YlGnBu", vmin=-0.10, vmax=0.80, aspect="auto")
    for r_idx in range(len(DOMAIN_ORDER)):
        for c_idx in range(len(bio_columns)):
            val = bio_mat[r_idx, c_idx]
            txt = bio_text[r_idx][c_idx]
            txt_col = "white" if val >= 0.48 else "#111111"
            ax_b.text(
                c_idx,
                r_idx,
                txt,
                ha="center",
                va="center",
                fontsize=6.3,
                fontweight="bold" if "*" in txt else "normal",
                color=txt_col,
            )

    ax_b.set_xticks(np.arange(len(bio_columns)))
    ax_b.set_xticklabels([lbl for lbl, _ in bio_columns], fontsize=6.4)
    wrapped_domains = {
        "A": "A. Immune",
        "B": "B. Prolif.",
        "C": "C. Stroma",
        "D": "D. Angio.",
        "E": "E. Apopt.",
        "Checkpoint": "Checkpt.",
    }
    ax_b.set_yticks(np.arange(len(DOMAIN_ORDER)))
    ax_b.set_yticklabels([wrapped_domains[d] for d in DOMAIN_ORDER], fontsize=6.9)
    _panel_tag(ax_b, "B", x=-0.18, y=1.04)
    ax_b.set_title("9-Arm Cross-Tissue 6-Domain BH-FDR Heatmap", loc="left", fontsize=8.3, pad=6)
    cbar_b = fig.colorbar(im_b, ax=ax_b, fraction=0.036, pad=0.025)
    cbar_b.set_label("Composite Pearson r", fontsize=7.5)
    cbar_b.ax.tick_params(labelsize=6.6)

    ax_b.text(
        0.0,
        -0.19,
        "Stars: 6-domain BH-FDR (*** q<0.001, ** q<0.01, * q<0.05, med r>0).\n"
        "Stroma & Immune generalize; BRCA Angio. & Apoptosis stay null.",
        transform=ax_b.transAxes,
        va="top",
        ha="left",
        fontsize=5.8,
        color="#444444",
    )

    fig.subplots_adjust(left=0.115, right=0.955, top=0.88, bottom=0.25, wspace=0.58)
    _save_figure(fig, "fig7_phikon_vs_resnet50_and_biology.png", "Fig7.tif")


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    _resolve_plos_dir().mkdir(parents=True, exist_ok=True)
    for stale_name in LEGACY_SUPERSEDED_FIGURES:
        stale_p = FIG_DIR / stale_name
        if stale_p.exists():
            stale_p.unlink()

    configure_style()
    cohort_dir = resolve_cohort_dir()
    phikon_dir = resolve_phikon_dir()
    ablation_dir = resolve_ablation_dir()
    multitissue_dir = resolve_multitissue_dir()

    build_fig1_visual_abstract(cohort_dir, multitissue_dir)
    build_fig2_coad_architecture_and_sites(cohort_dir)
    build_fig3_epoch_ablation_and_cms(ablation_dir, cohort_dir)
    build_fig4_biological_domains_and_hallmarks(cohort_dir)
    build_fig5_gene_specific_attribution(cohort_dir)
    build_fig6_multitissue_frozen_vs_ffpe(multitissue_dir)
    build_fig7_phikon_vs_resnet50_and_biology(phikon_dir, cohort_dir, multitissue_dir)
    build_s1_global_spatial_attention(cohort_dir)

    for p in sorted(FIG_DIR.glob("*.png")):
        with Image.open(p) as im:
            print(f"Generated PNG {p.name}: {im.size}, dpi={im.info.get('dpi')}, {p.stat().st_size / 1024:.1f} KB")
    for p in sorted(_resolve_plos_dir().glob("*.tif")):
        with Image.open(p) as im:
            print(f"Generated TIF {p.name}: {im.size}, mode={im.mode}, compression={im.info.get('compression')}, {p.stat().st_size / 1024:.1f} KB")


if __name__ == "__main__":
    main()
