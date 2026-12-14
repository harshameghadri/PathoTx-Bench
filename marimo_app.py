#!/usr/bin/env python3
"""
PathoTx-Bench: Interactive Reactive Web Application for Histopathology-to-Transcriptomics Exploration.

Author: Sri Harsha Meghadri
Fresh-clone safe: reads compact tracked receipts (JSON/CSV) under results/, splits/, and manifests/
and degrades gracefully with informative notices when optional gitignored binaries (.npz, .png, .h5)
are not present locally.

Run in App Mode:
    marimo run marimo_app.py

Run in Notebook Editor Mode:
    marimo edit marimo_app.py
"""

import marimo

__generated_with = "0.24.0"
app = marimo.App(width="full", app_title="PathoTx-Bench: Histopathology-to-Transcriptomics Explorer")


@app.cell
def _():
    import json
    import os
    from pathlib import Path
    import marimo as mo
    import numpy as np
    import pandas as pd
    import plotly.express as px
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    from scipy import stats

    return Path, go, json, make_subplots, mo, np, os, pd, px, stats


@app.cell
def _(Path, json, np, os, pd):
    def _resolve_roots():
        env_val = os.environ.get("PATHOTX_RESULTS_ROOT", "").strip()
        if env_val:
            cand = Path(env_val).expanduser().resolve()
            if (cand / "results").is_dir():
                return cand, cand / "results"
            if (cand / "full_cohort_v4_20x").is_dir() or (cand / "full_cohort_v3").is_dir() or cand.name == "results":
                return cand.parent, cand
            return cand, cand / "results"
        cwd = Path.cwd()
        if (cwd / "results" / "full_cohort_v4_20x").is_dir() or (cwd / "results" / "full_cohort_v3").is_dir() or ((cwd / "results").is_dir() and (cwd / "splits").is_dir()):
            return cwd.resolve(), (cwd / "results").resolve()
        proj = Path(__file__).resolve().parent
        return proj, proj / "results"

    def _safe_json(path_obj):
        if path_obj.is_file():
            try:
                return json.loads(path_obj.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                return {}
        return {}

    def _safe_csv(path_obj):
        if path_obj.is_file():
            try:
                return pd.read_csv(path_obj)
            except (OSError, pd.errors.EmptyDataError, pd.errors.ParserError):
                return pd.DataFrame()
        return pd.DataFrame()

    def _compute_bh_q(p_values):
        arr = np.asarray(p_values, dtype=float)
        n = len(arr)
        if n == 0:
            return np.array([], dtype=float)
        clean = np.where(np.isfinite(arr), np.clip(arr, 0.0, 1.0), 1.0)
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

    def _attach_composite_q(hyp_dict):
        if not isinstance(hyp_dict, dict) or not hyp_dict:
            return {}
        keys = [k for k in ["A", "B", "C", "D", "E", "Checkpoint"] if k in hyp_dict]
        for k in hyp_dict:
            if k not in keys:
                keys.append(k)
        out = {k: dict(hyp_dict[k]) for k in keys}
        has_all_q = all("composite_q_value" in out[k] and out[k]["composite_q_value"] is not None for k in keys)
        if not has_all_q and keys:
            pvals = [
                float(out[k].get("composite_p_value", out[k].get("overall_p_value", 1.0)))
                for k in keys
            ]
            qvals = _compute_bh_q(pvals)
            for k, qv in zip(keys, qvals):
                out[k]["composite_q_value"] = float(qv)
        return out

    PROJECT_ROOT, RESULTS_ROOT = _resolve_roots()
    _is_nextflow_layout = (
        not (RESULTS_ROOT / "full_cohort_v3").is_dir()
        and (RESULTS_ROOT / "preds").is_dir()
        and (
            (RESULTS_ROOT / "report" / "benchmark_report.json").is_file()
            or (RESULTS_ROOT / "audit" / "audit_summary.json").is_file()
        )
    )
    if _is_nextflow_layout:
        COAD_DIR = RESULTS_ROOT / "preds"
        HYP_DIR = RESULTS_ROOT / "biology"
        CMS_DIR = RESULTS_ROOT / "subtypes"
        HEATMAP_DIR = RESULTS_ROOT / "attention_heatmaps"
    else:
        _coad_v4 = RESULTS_ROOT / "full_cohort_v4_20x"
        COAD_DIR = _coad_v4 if (_coad_v4 / "final_benchmark_report.json").is_file() else (RESULTS_ROOT / "full_cohort_v3")
        HYP_DIR = COAD_DIR / "hypothesis_validation"
        CMS_DIR = COAD_DIR / "cms_stratification"
        HEATMAP_DIR = COAD_DIR / "attention_heatmaps"
    EPOCH_DIR = RESULTS_ROOT / "epoch_ablation_v3"
    PHIKON_DIR = RESULTS_ROOT / "phikon_vs_resnet50_benchmark_v2"
    MULTITISSUE_DIR = RESULTS_ROOT / "multitissue_v1"
    _nf_splits = next((RESULTS_ROOT / d for d in ("splits_out", "splits") if (RESULTS_ROOT / d).is_dir()), None)
    SPLITS_DIR = _nf_splits if (_is_nextflow_layout and _nf_splits is not None) else (PROJECT_ROOT / "splits")
    MANIFESTS_DIR = PROJECT_ROOT / "manifests"

    MODEL_DISPLAY_META = {
        "edge_aware_transformer": {"label": "Edge-Aware Spatial Transformer", "family": "Spatial Graph Transformer", "color": "#D90429"},
        "cross_modal_transformer": {"label": "Cross-Modal Transformer", "family": "Cross-Modal Transformer", "color": "#E63946"},
        "m2ost_transformer": {"label": "M2OST Spatial Transformer", "family": "Hierarchical Transformer", "color": "#F4A261"},
        "gated_attention_mil": {"label": "Gated Attention MIL", "family": "Deep MIL", "color": "#9B5DE5"},
        "foundation_lora_adapter": {"label": "LoRA Foundation Adapter", "family": "PEFT Foundation", "color": "#F15BB5"},
        "lora_foundation_adapter": {"label": "LoRA Foundation Adapter", "family": "PEFT Foundation", "color": "#F15BB5"},
        "patch_gcn_network": {"label": "Patch-GCN Network", "family": "Spatial Graph Network", "color": "#F77F00"},
        "ridge_cv_tuned": {"label": "Tuned RidgeCV (25-Alpha GCV)", "family": "Regularized Linear", "color": "#1D3557"},
        "elastic_net_regression": {"label": "ElasticNet (alpha=0.1)", "family": "Regularized Linear", "color": "#2A9D8F"},
        "elastic_net_tuned": {"label": "Tuned ElasticNet (Val Grid)", "family": "Regularized Linear", "color": "#219EBC"},
        "elastic_net": {"label": "ElasticNet (Val Grid)", "family": "Regularized Linear", "color": "#2A9D8F"},
        "random_forest": {"label": "Random Forest Regressor", "family": "Tree Ensemble", "color": "#457B9D"},
        "ridge_strong_regression": {"label": "Strong Ridge (alpha=10.0)", "family": "Regularized Linear", "color": "#495057"},
        "ridge_alpha10": {"label": "Ridge (alpha=10.0)", "family": "Regularized Linear", "color": "#495057"},
        "ridge_regression": {"label": "Ridge (alpha=1.0)", "family": "Regularized Linear", "color": "#6C757D"},
        "mean_predictor": {"label": "Mean Predictor Baseline", "family": "Baseline", "color": "#ADB5BD"},
    }
    DEEP_MODEL_KEYS = {
        "foundation_lora_adapter",
        "lora_foundation_adapter",
        "gated_attention_mil",
        "cross_modal_transformer",
        "m2ost_transformer",
        "edge_aware_transformer",
        "patch_gcn_network",
    }

    if _is_nextflow_layout:
        _nf_rep = _safe_json(RESULTS_ROOT / "report" / "benchmark_report.json")
        _nf_aud = _safe_json(RESULTS_ROOT / "audit" / "audit_summary.json")
        _nf_bio = _safe_json(HYP_DIR / "biology_summary.json")
        _nf_sub = _safe_json(CMS_DIR / "subtype_summary.json")
        _models_raw = _nf_aud.get("model_summaries") or (_nf_rep.get("audit") or {}).get("model_summaries") or {}
        _nf_split_sum = _safe_json(SPLITS_DIR / "split_summary.json")
        _nf_split_counts = _nf_aud.get("split_counts") or _nf_split_sum.get("counts") or _nf_split_sum.get("n_patients") or {}
        BENCHMARK_REPORT = {
            "project": _nf_rep.get("project", "PathoTx-Bench"),
            "split_counts": _nf_split_counts,
            "linear_baselines": {k: v for k, v in _models_raw.items() if k not in DEEP_MODEL_KEYS},
            "deep_architectures": {k: v for k, v in _models_raw.items() if k in DEEP_MODEL_KEYS},
        }
        HYPOTHESIS_SUMMARY = _nf_bio if _nf_bio else _safe_json(HYP_DIR / "hypothesis_summary.json")
        CMS_SUMMARY = _nf_sub if _nf_sub else _safe_json(CMS_DIR / "coad_cms_stratification_summary.json")
        _calls_path = CMS_DIR / "subtype_calls.csv"
    else:
        BENCHMARK_REPORT = _safe_json(COAD_DIR / "final_benchmark_report.json")
        HYPOTHESIS_SUMMARY = _safe_json(HYP_DIR / "hypothesis_summary.json")
        CMS_SUMMARY = _safe_json(CMS_DIR / "coad_cms_stratification_summary.json")
        _calls_rel = CMS_SUMMARY.get("calls_csv", "")
        _calls_path = (PROJECT_ROOT / _calls_rel) if _calls_rel else (CMS_DIR / "coad_patient_molecular_calls.csv")
        if not _calls_path.is_file():
            _calls_path = CMS_DIR / "coad_patient_molecular_calls.csv"

    ATTENTION_METADATA = _safe_json(HEATMAP_DIR / "attention_metadata.json")
    EPOCH_SUMMARY = _safe_json(EPOCH_DIR / "epoch_ablation_summary.json")
    PHIKON_COMPARISON = _safe_json(PHIKON_DIR / "comparison_report.json")
    MULTITISSUE_SUMMARY = _safe_json(MULTITISSUE_DIR / "multitissue_benchmark_summary.json")
    SPLIT_INFO = _safe_json(SPLITS_DIR / "split_info.json")
    MULTITISSUE_MANIFEST = _safe_json(MANIFESTS_DIR / "multitissue_manifest_summary.json")
    CMS_CALLS_DF = _safe_csv(_calls_path)

    EPOCH_CURVES_DF = _safe_csv(EPOCH_DIR / "epoch_curves.csv")
    HALLMARK_DF = _safe_csv(HYP_DIR / "hallmark_enrichment.csv")
    if HALLMARK_DF.empty and HYPOTHESIS_SUMMARY.get("hallmark_enrichment"):
        HALLMARK_DF = pd.DataFrame(HYPOTHESIS_SUMMARY["hallmark_enrichment"])

    EVALUATION_DFS = {}
    MODEL_OPTIONS = {}
    _discovered_keys = []
    for _section in ("linear_baselines", "deep_architectures"):
        for _mk in BENCHMARK_REPORT.get(_section, {}).keys():
            if _mk not in _discovered_keys:
                _discovered_keys.append(_mk)
    if COAD_DIR.is_dir():
        for _csv_path in sorted(COAD_DIR.glob("*_gene_evaluations.csv")):
            _mk = _csv_path.name[: -len("_gene_evaluations.csv")]
            if "__" in _mk:
                continue
            if _mk not in _discovered_keys:
                _discovered_keys.append(_mk)

    for _mk in _discovered_keys:
        _df_eval = _safe_csv(COAD_DIR / f"{_mk}_gene_evaluations.csv")
        if _df_eval.empty or "pearson_r" not in _df_eval.columns:
            continue
        _meta = MODEL_DISPLAY_META.get(
            _mk,
            {
                "label": _mk.replace("_", " ").title(),
                "family": "Deep" if _mk in DEEP_MODEL_KEYS else "Baseline",
                "color": "#264653",
            },
        )
        _display_name = _meta["label"]
        if "significant_fdr" in _df_eval.columns:
            _sig_fdr = int(_df_eval["significant_fdr"].astype(bool).sum())
        elif "spearman_q" in _df_eval.columns:
            _sig_fdr = int((_df_eval["spearman_q"] < 0.05).sum())
        else:
            _sig_fdr = 0

        _report_entry = (
            BENCHMARK_REPORT.get("deep_architectures", {}).get(_mk)
            or BENCHMARK_REPORT.get("linear_baselines", {}).get(_mk)
            or {}
        )
        EVALUATION_DFS[_display_name] = _df_eval
        MODEL_OPTIONS[_display_name] = {
            "key": _mk,
            "family": _meta["family"],
            "is_deep": _mk in DEEP_MODEL_KEYS,
            "color": _meta["color"],
            "median_r": float(_df_eval["pearson_r"].median()),
            "mean_r": float(_df_eval["pearson_r"].mean()),
            "median_rho": float(_df_eval["spearman_rho"].median()) if "spearman_rho" in _df_eval.columns else 0.0,
            "mean_mse": float(_df_eval["mse"].mean()) if "mse" in _df_eval.columns else float(_report_entry.get("mean_mse", 0.0)),
            "sig_fdr": _sig_fdr,
            "n_genes": int(len(_df_eval)),
            "training_seconds": float(_report_entry.get("training_seconds", 0.0)),
        }

    MODEL_OPTIONS = dict(sorted(MODEL_OPTIONS.items(), key=lambda kv: kv[1]["median_r"], reverse=True))

    TEST_PREDS_DATA = {}
    _npz_path = COAD_DIR / "test_predictions.npz"
    if _npz_path.is_file():
        try:
            with np.load(_npz_path, allow_pickle=True) as _npz:
                TEST_PREDS_DATA["patients"] = _npz["patients"].astype(str).tolist() if "patients" in _npz.files else []
                TEST_PREDS_DATA["slide_stems"] = _npz["slide_stems"].astype(str).tolist() if "slide_stems" in _npz.files else []
                TEST_PREDS_DATA["genes"] = _npz["genes"].astype(str).tolist() if "genes" in _npz.files else []
                TEST_PREDS_DATA["gene_names"] = _npz["gene_names"].astype(str).tolist() if "gene_names" in _npz.files else []
                TEST_PREDS_DATA["targets"] = np.asarray(_npz["targets"], dtype=float) if "targets" in _npz.files else np.empty((0, 0))
                TEST_PREDS_DATA["model_preds"] = {
                    _k[: -len("_preds")]: np.asarray(_npz[_k], dtype=float)
                    for _k in _npz.files
                    if _k.endswith("_preds")
                }
        except OSError:
            TEST_PREDS_DATA = {}

    SIGNATURE_GENES = {}
    for _sym, _ginfo in HYPOTHESIS_SUMMARY.get("signature_genes", {}).items():
        _label = f"{_sym} ({_ginfo.get('domain', _ginfo.get('hypothesis', 'Signature'))})"
        SIGNATURE_GENES[_label] = dict(_ginfo)

    attach_composite_q = _attach_composite_q
    safe_csv = _safe_csv

    return (
        ATTENTION_METADATA,
        BENCHMARK_REPORT,
        CMS_CALLS_DF,
        CMS_SUMMARY,
        COAD_DIR,
        DEEP_MODEL_KEYS,
        EPOCH_CURVES_DF,
        EPOCH_SUMMARY,
        EVALUATION_DFS,
        HALLMARK_DF,
        HEATMAP_DIR,
        HYPOTHESIS_SUMMARY,
        MODEL_DISPLAY_META,
        MODEL_OPTIONS,
        MULTITISSUE_MANIFEST,
        MULTITISSUE_SUMMARY,
        PHIKON_COMPARISON,
        PHIKON_DIR,
        PROJECT_ROOT,
        RESULTS_ROOT,
        SIGNATURE_GENES,
        SPLIT_INFO,
        TEST_PREDS_DATA,
        attach_composite_q,
        safe_csv,
    )


@app.cell
def _(mo):
    header_banner = mo.md(
        "# PathoTx-Bench: Histopathology-to-Transcriptomics Explorer\n"
        "*Interactive evaluation suite by **Sri Harsha Meghadri** — predicting bulk gene expression directly from routine H&E whole-slide images across TCGA-COAD, TCGA-LUAD, and TCGA-BRCA.*\n\n"
        "> **How to read this dashboard:** Correlation values (`Pearson r` and `Spearman rho`) measure how well image-based predictions rank and track true RNA expression across held-out patients (`1.0` = perfect tracking, `0.0` = no relationship). **BH-FDR `q < 0.05`** indicates genes whose positive prediction accuracy remains statistically significant after correcting for testing 1,000 genes simultaneously."
    )
    header_banner
    return (header_banner,)


@app.cell
def _(
    BENCHMARK_REPORT,
    HYPOTHESIS_SUMMARY,
    MODEL_OPTIONS,
    MULTITISSUE_SUMMARY,
    SPLIT_INFO,
    attach_composite_q,
    mo,
):
    _non_baseline = [(k, v) for k, v in MODEL_OPTIONS.items() if v["key"] != "mean_predictor"]
    _top_overall = max(_non_baseline, key=lambda kv: kv[1]["median_r"], default=(None, {}))
    _n_genes_eval = _top_overall[1].get("n_genes", BENCHMARK_REPORT.get("n_genes_evaluated", 0))
    _sig_count = _top_overall[1].get("sig_fdr", 0)
    _sig_pct = (100.0 * _sig_count / _n_genes_eval) if _n_genes_eval else 0.0

    _split_counts = BENCHMARK_REPORT.get("split_counts", {})
    _n_cohort = BENCHMARK_REPORT.get("n_patients_cohort", SPLIT_INFO.get("total_patients", 0))
    _n_slides = BENCHMARK_REPORT.get("n_slides_matched", 0)
    if _split_counts:
        _split_caption = f"{_split_counts.get('train', '?')} Train / {_split_counts.get('val', '?')} Val / {_split_counts.get('test', '?')} Test ({_n_slides} bags)"
    else:
        _split_caption = "Patient-Disjoint Cohort"

    _hyps = attach_composite_q(HYPOTHESIS_SUMMARY.get("hypotheses", {}))
    _n_dom = len(_hyps)
    _n_dom_sig = sum(1 for v in _hyps.values() if float(v.get("composite_q_value", 1.0)) < 0.05)

    _mt_cohorts = MULTITISSUE_SUMMARY.get("cohorts", {})
    _luad_n = _mt_cohorts.get("luad", {}).get("n_aligned_patients", "?")
    _brca_n = _mt_cohorts.get("brca", {}).get("n_aligned_patients", "?")

    kpi_banner = mo.hstack(
        [
            mo.stat(
                value=f"{_top_overall[1].get('median_r', 0.0):.4f}" if _top_overall[0] else "N/A",
                label="Top COAD Median Pearson r",
                caption=_top_overall[0] or "No model receipts loaded",
            ),
            mo.stat(
                value=f"{_sig_count:,} / {_n_genes_eval:,}" if _n_genes_eval else "N/A",
                label="FDR-Significant Genes (q < 0.05)",
                caption=f"{_sig_pct:.1f}% of panel (one-sided BH-FDR)",
            ),
            mo.stat(
                value=f"N={_n_cohort}" if _n_cohort else "N/A",
                label="TCGA-COAD Cohort",
                caption=_split_caption,
            ),
            mo.stat(
                value=f"{_n_dom_sig} / {_n_dom}" if _n_dom else "N/A",
                label="Validated Biological Domains",
                caption="6-domain BH-FDR composite q < 0.05",
            ),
            mo.stat(
                value=f"LUAD {_luad_n} | BRCA {_brca_n}",
                label="Multi-Tissue Paired Cohorts",
                caption="Frozen + FFPE x Phikon + ResNet-50",
            ),
        ],
        justify="space-between",
    )
    kpi_banner
    return (kpi_banner,)


@app.cell
def _(mo):
    nav_tabs = mo.ui.tabs(
        {
            "1. COAD Model Zoo & Genes": mo.md(""),
            "2. CMS1-CMS4 & PanCanAtlas": mo.md(""),
            "3. Biological Domains": mo.md(""),
            "4. Epoch Ablation (45/100/200)": mo.md(""),
            "5. Phikon vs ResNet-50": mo.md(""),
            "6. Multi-Tissue (LUAD & BRCA)": mo.md(""),
        },
        value="1. COAD Model Zoo & Genes",
    )
    nav_tabs
    return (nav_tabs,)


@app.cell
def _(ATTENTION_METADATA, EPOCH_SUMMARY, MODEL_OPTIONS, PHIKON_COMPARISON, SIGNATURE_GENES, mo):
    _model_names = list(MODEL_OPTIONS.keys())
    _default_model = next(
        (k for k, v in MODEL_OPTIONS.items() if v["is_deep"]),
        _model_names[0] if _model_names else "No Models Found",
    )
    model_selector = mo.ui.dropdown(
        options=_model_names or ["No Models Found"],
        value=_default_model,
        label="COAD Architecture:",
    )

    _sig_keys = list(SIGNATURE_GENES.keys())
    _default_sig = next((g for g in _sig_keys if g.startswith("CD8A ")), _sig_keys[0] if _sig_keys else "No Signature Genes")
    gene_selector = mo.ui.dropdown(
        options=_sig_keys or ["No Signature Genes"],
        value=_default_sig,
        label="Signature Marker:",
    )

    gene_search_input = mo.ui.text(
        value="",
        placeholder="e.g. CD8A, COL1A1, MKI67, AOC3",
        label="Search 1,000-Gene Table:",
    )

    alpha_slider = mo.ui.slider(
        start=0.01,
        stop=0.10,
        step=0.01,
        value=0.05,
        label="BH-FDR Threshold (alpha):",
    )

    _attn_models = ATTENTION_METADATA.get("models_generated", [])
    _primary_attn = ATTENTION_METADATA.get("primary_model", _attn_models[0] if _attn_models else "No Checkpoints")
    attn_model_selector = mo.ui.dropdown(
        options=_attn_models or ["No Checkpoints"],
        value=_primary_attn if _attn_models else "No Checkpoints",
        label="Attention Checkpoint:",
    )

    unique_slides = {}
    for _rec in ATTENTION_METADATA.get("slides", []):
        _sid = _rec.get("slide_id", "")
        if _sid and _sid not in unique_slides:
            _rat = _rec.get("selection_rationale", "")
            unique_slides[f"{_rec.get('patient_barcode', '')} | {_sid[:22]}... ({_rat})"] = _sid
    _slide_labels = list(unique_slides.keys())
    slide_selector = mo.ui.dropdown(
        options=_slide_labels or ["No WSI Heatmaps"],
        value=_slide_labels[0] if _slide_labels else "No WSI Heatmaps",
        label="Test Diagnostic Slide:",
    )

    _ep_budgets = [str(b) for b in EPOCH_SUMMARY.get("budgets", [45, 100, 200])]
    epoch_budget_selector = mo.ui.dropdown(
        options=_ep_budgets or ["200"],
        value=_ep_budgets[-1] if _ep_budgets else "200",
        label="Epoch Budget Curve:",
    )

    _ph_models = list(PHIKON_COMPARISON.get("backbones", {}).get("phikon", {}).get("models", {}).keys())
    phikon_model_selector = mo.ui.dropdown(
        options=_ph_models or ["gated_attention_mil"],
        value="gated_attention_mil" if "gated_attention_mil" in _ph_models else (_ph_models[0] if _ph_models else "gated_attention_mil"),
        label="Paired Gene Scatter Model:",
    )

    global_controls = mo.vstack([
        mo.hstack([model_selector, gene_selector, gene_search_input, alpha_slider], justify="start", gap=2),
        mo.hstack([slide_selector, attn_model_selector], justify="start", gap=2),
    ])
    return (
        alpha_slider,
        attn_model_selector,
        epoch_budget_selector,
        gene_search_input,
        gene_selector,
        global_controls,
        model_selector,
        phikon_model_selector,
        slide_selector,
        unique_slides,
    )


@app.cell
def _(
    ATTENTION_METADATA,
    BENCHMARK_REPORT,
    EVALUATION_DFS,
    HEATMAP_DIR,
    MODEL_OPTIONS,
    SIGNATURE_GENES,
    TEST_PREDS_DATA,
    alpha_slider,
    attn_model_selector,
    gene_search_input,
    gene_selector,
    global_controls,
    go,
    mo,
    model_selector,
    np,
    pd,
    px,
    slide_selector,
    stats,
    unique_slides,
):
    if not MODEL_OPTIONS:
        volcano_view = mo.callout(
            mo.md("Select a valid model to render the BH-FDR Volcano Plot."),
            kind="warn",
        )
        tab1_coad_view = mo.callout(
            mo.md(
                "No TCGA-COAD evaluation CSV files were found under `results/full_cohort_v3/`. "
                "Verify `PATHOTX_RESULTS_ROOT` or run the cohort benchmark first."
            ),
            kind="warn",
        )
    else:
        _items_t1 = [
            mo.md(
                "## 1. TCGA-COAD (N=458) Model Zoo, Audits & Per-Gene Explorer\n"
                "All models were trained strictly on `320` training patients, tuned/early-stopped on `68` validation patients, "
                "and evaluated once on `70` held-out test patients across `1,000` protein-coding genes (+ `IGKC`). "
                "Every deep spatial/MIL architecture outperforms tuned `RidgeCV` (`0.3186`) and clears the `r = 0.25` benchmark target."
            ),
            global_controls,
        ]

        # 1A. Distribution overlay histogram
        _dist_fig = go.Figure()
        for _m_name, _info in MODEL_OPTIONS.items():
            if _info["key"] == "mean_predictor" or _m_name not in EVALUATION_DFS:
                continue
            _corrs = EVALUATION_DFS[_m_name]["pearson_r"].dropna().values
            _dist_fig.add_trace(
                go.Histogram(
                    x=_corrs,
                    name=f"{_m_name.split(' (')[0]} ({_info['median_r']:.3f})",
                    opacity=0.45,
                    marker_color=_info["color"],
                    autobinx=False,
                    xbins=dict(start=-0.5, end=0.9, size=0.04),
                    histnorm="probability density",
                )
            )
        _dist_fig.add_vline(x=0.25, line_width=2, line_dash="dash", line_color="#D90429", annotation_text="KPI (r = 0.25)")
        _dist_fig.update_layout(
            title="Held-Out Test Pearson Correlation Density Across All Evaluated Models",
            xaxis_title="Gene-wise Pearson r (Test Cohort, n = 70 patients)",
            yaxis_title="Density",
            barmode="overlay",
            template="plotly_white",
            height=420,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        _items_t1.append(_dist_fig)

        # 1B. Leaderboard bar + table
        _lb_df = pd.DataFrame([
            {
                "Model Architecture": k,
                "Family": v["family"],
                "Median r": round(v["median_r"], 4),
                "Mean r": round(v["mean_r"], 4),
                "Median rho": round(v["median_rho"], 4),
                "Mean MSE": round(v["mean_mse"], 4),
                "FDR q<0.05": f"{v['sig_fdr']} / {v['n_genes']:,}",
                "Train (s)": round(v["training_seconds"], 1),
                "Target (>=0.25)": "PASS" if v["median_r"] >= 0.25 else "BELOW",
            }
            for k, v in MODEL_OPTIONS.items()
        ])
        _lb_fig = px.bar(
            _lb_df,
            x="Model Architecture",
            y="Median r",
            color="Family",
            title="TCGA-COAD Model Leaderboard (Test Median Pearson r)",
            template="plotly_white",
            height=400,
        )
        _lb_fig.add_hline(y=0.25, line_dash="dash", line_color="#D90429", annotation_text="Target (r = 0.25)")
        _lb_fig.update_layout(xaxis_tickangle=-25, margin=dict(l=40, r=40, t=55, b=95))
        _items_t1.extend([_lb_fig, mo.ui.table(_lb_df, pagination=False)])

        # 1C. Per-gene explorer (CSV-backed metrics ALWAYS work; NPZ scatter when local binary exists)
        _sel_m_disp = model_selector.value
        _sel_g_label = gene_selector.value
        _m_info = MODEL_OPTIONS.get(_sel_m_disp, next(iter(MODEL_OPTIONS.values())))
        _m_key = _m_info["key"]
        _df_eval = EVALUATION_DFS.get(_sel_m_disp, pd.DataFrame())

        _g_info = SIGNATURE_GENES.get(_sel_g_label, {})
        _g_sym = _g_info.get("gene", "CD8A")
        _g_id = _g_info.get("gene_id", "")

        _items_t1.append(mo.md(f"### Per-Gene Inspector: `{_g_sym}` under `{_sel_m_disp}`"))
        if not _df_eval.empty and "gene_name" in _df_eval.columns:
            _row_match = _df_eval[_df_eval["gene_name"].astype(str).str.upper() == str(_g_sym).upper()]
            if not _row_match.empty:
                _gr = _row_match.iloc[0]
                _items_t1.append(
                    mo.hstack(
                        [
                            mo.stat(value=f"{float(_gr['pearson_r']):.4f}", label="Pearson r", caption=f"p = {float(_gr.get('pearson_p', 1.0)):.2e}"),
                            mo.stat(value=f"{float(_gr.get('spearman_rho', 0.0)):.4f}", label="Spearman rho", caption=f"q = {float(_gr.get('spearman_q', 1.0)):.2e}"),
                            mo.stat(value=f"{float(_gr.get('mse', 0.0)):.4f}", label="Test MSE", caption="Lower is better"),
                            mo.stat(value=f"{float(_gr.get('mae', 0.0)):.4f}", label="Test MAE", caption=_g_info.get("correlate", "Marker gene")),
                        ],
                        justify="start",
                    )
                )

        if TEST_PREDS_DATA.get("model_preds") and _m_key in TEST_PREDS_DATA["model_preds"]:
            _g_names_npz = TEST_PREDS_DATA.get("gene_names", [])
            _genes_npz = TEST_PREDS_DATA.get("genes", [])
            _patients_npz = TEST_PREDS_DATA.get("patients", [])
            _g_idx = next((i for i, s in enumerate(_g_names_npz) if str(s).upper() == str(_g_sym).upper()), None)
            if _g_idx is None and _g_id:
                _g_idx = next((i for i, gid in enumerate(_genes_npz) if str(gid).upper() == str(_g_id).upper()), None)
            if _g_idx is not None:
                _y_true = TEST_PREDS_DATA["targets"][:, _g_idx]
                _y_pred = TEST_PREDS_DATA["model_preds"][_m_key][:, _g_idx]
                _mask = np.isfinite(_y_true) & np.isfinite(_y_pred)
                _yt = _y_true[_mask]
                _yp = _y_pred[_mask]
                _pts = [_patients_npz[i] if i < len(_patients_npz) else f"Pt_{i}" for i, ok in enumerate(_mask) if ok]
                if len(_yt) >= 3 and np.std(_yt) > 1e-8 and np.std(_yp) > 1e-8:
                    _sl, _ic, _, _, _ = stats.linregress(_yt, _yp)
                    _rv, _ = stats.pearsonr(_yt, _yp, alternative="greater")
                else:
                    _sl, _ic, _rv = 0.0, float(np.mean(_yp)) if len(_yp) else 0.0, 0.0
                _xl = np.linspace(float(_yt.min()), float(_yt.max()), 40)
                _sc_fig = go.Figure()
                _sc_fig.add_trace(
                    go.Scatter(
                        x=_yt,
                        y=_yp,
                        mode="markers",
                        marker=dict(size=9, color=_m_info["color"], opacity=0.85, line=dict(width=1, color="white")),
                        text=[f"{pid}<br>True: {a:.2f}<br>Pred: {b:.2f}" for pid, a, b in zip(_pts, _yt, _yp)],
                        hoverinfo="text",
                        name=f"Test Patients (n={len(_yt)})",
                    )
                )
                _sc_fig.add_trace(go.Scatter(x=_xl, y=_sl * _xl + _ic, mode="lines", line=dict(color="#1D3557", width=2), name=f"Linear Fit (r={_rv:.3f})"))
                _sc_fig.update_layout(
                    title=f"Patient-Level Ground Truth vs Prediction: {_g_sym} ({_sel_m_disp})",
                    xaxis_title="Observed log2(TPM + 1)",
                    yaxis_title="Predicted log2(TPM + 1)",
                    template="plotly_white",
                    height=390,
                )
                _items_t1.append(_sc_fig)
        else:
            _items_t1.append(
                mo.callout(
                    mo.md(
                        "**Fresh-clone mode:** Per-patient scatter arrays (`results/full_cohort_v3/test_predictions.npz`) are excluded from git to keep the repository lightweight. "
                        "Summary correlation, FDR, and error metrics above are loaded directly from tracked `*_gene_evaluations.csv` receipts."
                    ),
                    kind="info",
                )
            )

        # 1D. Searchable 1,000-gene table + BH-FDR Volcano
        _query = gene_search_input.value.strip().upper()
        if not _df_eval.empty:
            _tbl = _df_eval.copy()
            if _query:
                _name_m = _tbl["gene_name"].astype(str).str.upper().str.contains(_query, regex=False) if "gene_name" in _tbl.columns else False
                _id_m = _tbl["gene"].astype(str).str.upper().str.contains(_query, regex=False)
                _tbl = _tbl[_name_m | _id_m]
            _tbl_show = pd.DataFrame({
                "Gene": _tbl["gene_name"] if "gene_name" in _tbl.columns else _tbl["gene"],
                "Ensembl ID": _tbl["gene"],
                "Pearson r": _tbl["pearson_r"].round(4),
                "Spearman rho": _tbl["spearman_rho"].round(4) if "spearman_rho" in _tbl.columns else 0.0,
                "Spearman q": _tbl["spearman_q"].map(lambda x: f"{float(x):.2e}") if "spearman_q" in _tbl.columns else "N/A",
                "MSE": _tbl["mse"].round(4) if "mse" in _tbl.columns else 0.0,
                "FDR Sig": _tbl["significant_fdr"].map(lambda b: "Yes" if bool(b) else "No") if "significant_fdr" in _tbl.columns else "N/A",
            }).sort_values("Pearson r", ascending=False)
            _items_t1.extend([
                mo.md(f"### Searchable 1,000-Gene Evaluation Table ({len(_tbl_show)} matching rows)"),
                mo.ui.table(_tbl_show.head(200), pagination=True),
            ])

            # Volcano plot
            _alpha = float(alpha_slider.value)
            _vdf = _df_eval.copy()
            _pcol = "spearman_p" if "spearman_p" in _vdf.columns else "pearson_p"
            _ccol = "spearman_rho" if "spearman_rho" in _vdf.columns else "pearson_r"
            _vdf["pval_plot"] = _vdf[_pcol].fillna(1.0).clip(lower=1e-15)
            _vdf["neg_log10_p"] = -np.log10(_vdf["pval_plot"])
            _vdf = _vdf.sort_values("pval_plot").reset_index(drop=True)
            if abs(_alpha - 0.05) < 1e-9 and "spearman_q" in _vdf.columns:
                _vdf["sig"] = (_vdf["spearman_q"].fillna(1.0) < _alpha) & (_vdf[_ccol] > 0)
            else:
                _n_tot = max(1, len(_vdf))
                _bh_crit = _alpha * (np.arange(1, len(_vdf) + 1) / _n_tot)
                _sig_idx = _vdf[(_vdf["pval_plot"] <= _bh_crit) & (_vdf[_ccol] > 0)].index
                _max_sig = int(_sig_idx.max()) if len(_sig_idx) > 0 else -1
                _vdf["sig"] = False
                if _max_sig >= 0:
                    _vdf.loc[:_max_sig, "sig"] = True
                _vdf["sig"] = _vdf["sig"] & (_vdf[_ccol] > 0)
            _sig_count_v = int(_vdf["sig"].sum())
            _vol_fig = go.Figure()
            for _flag, _trace_fn, _clr in [
                (False, lambda n: f"Not Significant ({n} genes)", "#ADB5BD"),
                (True, lambda n: f"Spearman FDR q < {_alpha:.2f} ({n} genes)", "#E63946"),
            ]:
                _sub = _vdf[_vdf["sig"] == _flag]
                _vol_fig.add_trace(
                    go.Scatter(
                        x=_sub[_ccol],
                        y=_sub["neg_log10_p"],
                        mode="markers",
                        marker=dict(size=6 if _flag else 4.5, color=_clr, opacity=0.8 if _flag else 0.45),
                        name=_trace_fn(len(_sub)),
                        text=_sub["gene_name"].fillna(_sub["gene"]).astype(str) if "gene_name" in _sub.columns else _sub["gene"].astype(str),
                        hoverinfo="text+x+y",
                    )
                )
            _vol_fig.add_vline(x=0.25, line_dash="dash", line_color="#1D3557", annotation_text="KPI (0.25)")
            _vol_fig.update_layout(
                title=f"Benjamini-Hochberg FDR Volcano Plot (Spearman) — {_sel_m_disp} ({_sig_count_v}/{len(_vdf)} Significant at alpha = {_alpha:.2f})",
                xaxis_title="Spearman rho",
                yaxis_title="-log10(one-sided p-value)",
                template="plotly_white",
                height=400,
            )
            volcano_view = mo.vstack([_vol_fig])
            _items_t1.append(volcano_view)
        else:
            volcano_view = mo.callout(
                mo.md("Select a valid model to render the BH-FDR Volcano Plot."),
                kind="warn",
            )

        # 1E. Hospital TSS & Slide Preparation Audits
        _tss_audit = BENCHMARK_REPORT.get("tss_hospital_audit", {})
        _mod_audit = BENCHMARK_REPORT.get("slide_modality_audit", {})
        if _tss_audit:
            _gkf = _tss_audit.get("site_disjoint_group_kfold", {})
            _within = _tss_audit.get("within_tss_test", {})
            _items_t1.append(
                mo.callout(
                    mo.md(
                        f"**Hospital / TSS Confounding Audit ({_tss_audit.get('n_unique_tss_cohort', '?')} TCGA sites):** "
                        f"Site-disjoint 5-fold `GroupKFold` (`RidgeCV`) achieves **{_gkf.get('group_kfold_mean_median_r', 0.0):.4f} ± {_gkf.get('group_kfold_std_median_r', 0.0):.4f}** median r when entire hospitals are held out, "
                        f"confirming predictions do not rely purely on hospital-level staining artifacts."
                    ),
                    kind="info",
                )
            )
            _by_tss = _within.get("by_tss", {})
            if _by_tss:
                _tss_rows = [
                    {
                        "TSS Site": code,
                        "Test Patients": info.get("n_patients"),
                        "Best Model Med r": round(float(info.get("best_model_median_pearson_r", 0.0)), 4),
                        "RidgeCV Med r": round(float(info.get("models", {}).get("ridge_cv_tuned", 0.0)), 4),
                    }
                    for code, info in _by_tss.items()
                ]
                _items_t1.append(mo.ui.table(pd.DataFrame(_tss_rows), pagination=False))

        if _mod_audit:
            _cnt = _mod_audit.get("counts", {})
            _pct = _mod_audit.get("percentages", {})
            _mag = _mod_audit.get("magnification_counts", {})
            _mpp = _mod_audit.get("mpp_summary", {})
            _items_t1.append(
                mo.callout(
                    mo.md(
                        f"**Slide Preparation & Magnification Audit ({_mod_audit.get('total_slides', 0)} matched COAD slides):** "
                        f"`BS` (top/bottom frozen flanking): **{_cnt.get('BS', 0)} ({_pct.get('BS', 0):.1f}%)**, "
                        f"`TS` (tissue frozen section): **{_cnt.get('TS', 0)} ({_pct.get('TS', 0):.1f}%)**, "
                        f"`MS`: **{_cnt.get('MS', 0)} ({_pct.get('MS', 0):.1f}%)**, `DX` (diagnostic FFPE): **{_cnt.get('DX', 0)}**. "
                        f"Magnifications: `40x`: {_mag.get('40x', 0)}, `20x`: {_mag.get('20x', 0)}, `5x`: {_mag.get('5x', 0)} "
                        f"(median `mpp_x = {_mpp.get('median_mpp_x', 0):.3f}` um/px)."
                    ),
                    kind="neutral",
                )
            )

        # 1F. Spatial Attention / Input x Grad
        _slides_list = ATTENTION_METADATA.get("slides", [])
        _sel_sid = unique_slides.get(slide_selector.value)
        _sel_am = attn_model_selector.value
        _mrec = next((r for r in _slides_list if r.get("slide_id") == _sel_sid and r.get("model_name") == _sel_am), None)
        if _mrec is None and _sel_sid:
            _mrec = next((r for r in _slides_list if r.get("slide_id") == _sel_sid), None)
        if _mrec is not None:
            _items_t1.append(
                mo.md(
                    f"### Spatial Interpretability: `{_mrec.get('patient_barcode')}` | `{_mrec.get('model_name')}`\n"
                    f"Interactive patch-level importance weights from `attention_metadata.json` (`{_mrec.get('attribution_type', 'Attention')}`)."
                )
            )
            _astats = _mrec.get("attention_stats", {})
            _items_t1.append(
                mo.hstack(
                    [
                        mo.stat(value=f"{_mrec.get('n_patches', 0):,}", label="QC Patches", caption=_mrec.get("selection_rationale", "")),
                        mo.stat(value=f"{_astats.get('focus_ratio', 0.0):.2f}x", label="Focus Ratio (max/mean)", caption="Higher = sharper hotspot"),
                        mo.stat(value=f"{_astats.get('entropy', 0.0):.3f}", label="Spatial Entropy", caption="Distribution spread"),
                    ],
                    justify="start",
                )
            )
            _pxl, _pyl, _pal = _mrec.get("patch_x", []), _mrec.get("patch_y", []), _mrec.get("patch_attn", [])
            if _pxl and _pyl and _pal:
                _att_fig = go.Figure(
                    go.Scatter(
                        x=_pxl,
                        y=_pyl,
                        mode="markers",
                        marker=dict(size=5.5, color=_pal, colorscale="Turbo", showscale=True, colorbar=dict(title="Weight")),
                        text=[f"({x}, {y}) weight={a:.5f}" for x, y, a in zip(_pxl, _pyl, _pal)],
                        hoverinfo="text",
                    )
                )
                _att_fig.update_layout(
                    title=f"Patch Attention Map ({_mrec.get('model_name')}): {_mrec.get('slide_id')}",
                    xaxis_title="Level-0 X (px)",
                    yaxis_title="Level-0 Y (px)",
                    yaxis=dict(autorange="reversed", scaleanchor="x", scaleratio=1),
                    template="plotly_white",
                    height=380,
                )
                _items_t1.append(_att_fig)

            _png_path = HEATMAP_DIR / _mrec.get("png_filename", "__missing__")
            if _png_path.is_file():
                _items_t1.append(mo.image(src=_png_path, rounded=True))
            else:
                _items_t1.append(
                    mo.callout(
                        mo.md(
                            "**Fresh-clone mode:** High-resolution H&E attention overlay PNGs (`results/full_cohort_v3/attention_heatmaps/*.png`) "
                            "are gitignored (~80 MB). The interactive Plotly coordinate map above renders directly from tracked `attention_metadata.json`."
                        ),
                        kind="info",
                    )
                )

        tab1_coad_view = mo.vstack(_items_t1)

    return tab1_coad_view, volcano_view


@app.cell
def _(CMS_CALLS_DF, CMS_SUMMARY, go, mo, pd, px):
    if not CMS_SUMMARY:
        tab2_cms_view = mo.callout(
            mo.md("CMS stratification summary (`results/full_cohort_v3/cms_stratification/coad_cms_stratification_summary.json`) was not found."),
            kind="warn",
        )
    else:
        _items_t2 = [
            mo.md(
                "## 2. Consensus Molecular Subtypes (CMS1–CMS4) & PanCanAtlas Concordance\n"
                "Colorectal cancers separate into four biological subtypes: **CMS1** (immune-rich / MSI-H), "
                "**CMS2** (canonical epithelial / CIN), **CMS3** (metabolic), and **CMS4** (mesenchymal / fibrotic stroma). "
                "Below we inspect how Nearest Template Prediction (NTP) calls distribute across splits and whether morphology-based predictions recover real biological contrasts."
            )
        ]

        # Split breakdown bar chart
        _split_cms = CMS_SUMMARY.get("split_cms_counts", {})
        _cms_order = ["CMS1", "CMS2", "CMS3", "CMS4", "Unclassified"]
        _split_rows = []
        for _sp in ("train", "val", "test"):
            _counts = _split_cms.get(_sp, {})
            for _cls in _cms_order:
                _split_rows.append({"Split": _sp.title(), "CMS Subtype": _cls, "Patients": int(_counts.get(_cls, 0))})
        _sp_df = pd.DataFrame(_split_rows)
        _sp_fig = px.bar(
            _sp_df,
            x="Split",
            y="Patients",
            color="CMS Subtype",
            barmode="stack",
            title=f"CMS1–CMS4 Distribution Across Patient-Disjoint Splits (Total N={CMS_SUMMARY.get('n_cohort_patients', '?')})",
            template="plotly_white",
            height=380,
        )
        _items_t2.append(_sp_fig)

        # PanCanAtlas & MSI Concordance Heatmaps
        _pancan = CMS_SUMMARY.get("cms_vs_pancan_subtype", {})
        _msi = CMS_SUMMARY.get("cms_vs_msi_status", {})
        if _pancan:
            _pc_df = pd.DataFrame(_pancan).T.fillna(0).astype(int)
            _pc_fig = px.imshow(
                _pc_df,
                text_auto=True,
                color_continuous_scale="Blues",
                title="CMS Subtype vs PanCanAtlas Molecular Subtype (COAD_MSI / COAD_CIN / COAD_GS / COAD_POLE)",
                labels=dict(x="PanCanAtlas Call", y="NTP CMS Subtype", color="Patients"),
                height=360,
            )
            _items_t2.append(_pc_fig)
        if _msi:
            _msi_df = pd.DataFrame(_msi).T.fillna(0).astype(int)
            _msi_fig = px.imshow(
                _msi_df,
                text_auto=True,
                color_continuous_scale="Teal",
                title="CMS Subtype vs Microsatellite Instability Status (MSI-H vs MSS/MSI-L)",
                labels=dict(x="MSI Status", y="NTP CMS Subtype", color="Patients"),
                height=340,
            )
            _items_t2.append(_msi_fig)

        # Per-CMS test accuracy
        _by_cms = CMS_SUMMARY.get("per_model_test_metrics_by_cms", {})
        _cms_perf_rows = []
        for _mkey, _subd in _by_cms.items():
            for _cls, _vals in _subd.items():
                _cms_perf_rows.append({
                    "Model": _mkey,
                    "CMS Subtype": _cls,
                    "Test Patients": int(_vals.get("n_test_patients", 0)),
                    "Median Gene r": round(float(_vals["median_gene_pearson_r"]), 4) if _vals.get("median_gene_pearson_r") is not None else None,
                    "RMSE": round(float(_vals.get("rmse", 0.0)), 4),
                    "MAE": round(float(_vals.get("mae", 0.0)), 4),
                })
        if _cms_perf_rows:
            _cp_df = pd.DataFrame(_cms_perf_rows)
            _cp_plot = _cp_df.dropna(subset=["Median Gene r"])
            _cp_fig = px.bar(
                _cp_plot,
                x="CMS Subtype",
                y="Median Gene r",
                color="Model",
                barmode="group",
                title="Held-Out Test Predictability by CMS Subtype (Unclassified n=1 omitted from correlation)",
                template="plotly_white",
                height=380,
            )
            _items_t2.extend([_cp_fig, mo.ui.table(_cp_df, pagination=False)])

        # CMS1 vs CMS4 immune & stroma contrast
        _contrasts = CMS_SUMMARY.get("cms1_vs_cms4_signatures_test", {})
        if _contrasts:
            _c_rows = []
            for _src, _cd in _contrasts.items():
                for _cname, _cv in _cd.items():
                    _c_rows.append({
                        "Source": _src,
                        "Contrast": "Immune (CMS1 > CMS4)" if "immune" in _cname else "Stroma (CMS4 > CMS1)",
                        "Group A Median": round(float(_cv.get("median_a", 0.0)), 4),
                        "Group B Median": round(float(_cv.get("median_b", 0.0)), 4),
                        "One-Sided MWU p": float(_cv.get("p_value_greater", 1.0)),
                        "p (formatted)": f"{float(_cv.get('p_value_greater', 1.0)):.4f}",
                    })
            _cdf = pd.DataFrame(_c_rows)
            _c_fig = go.Figure()
            for _cname_label in ["Immune (CMS1 > CMS4)", "Stroma (CMS4 > CMS1)"]:
                _sub = _cdf[_cdf["Contrast"] == _cname_label]
                _c_fig.add_trace(
                    go.Bar(
                        name=_cname_label,
                        x=_sub["Source"],
                        y=_sub["Group A Median"] - _sub["Group B Median"],
                        text=[f"p={p}" for p in _sub["p (formatted)"]],
                        textposition="outside",
                    )
                )
            _c_fig.update_layout(
                title="Held-Out CMS1 vs CMS4 Biological Signature Separation (Median Delta & One-Sided MWU p)",
                yaxis_title="Median z-score Difference (Target Group - Contrast Group)",
                barmode="group",
                template="plotly_white",
                height=380,
            )
            _items_t2.extend([
                _c_fig,
                mo.callout(
                    mo.md(
                        "**Honest statistical note:** `edge_aware_transformer` strongly recovers the **CMS1 > CMS4 immune surge** "
                        "(`p = 0.0019`, median `0.9957` vs `-0.0153`), while its **CMS4 > CMS1 stroma separation** "
                        "(`median 0.8010` vs `0.2483`) sits right on the borderline at **`p = 0.0533`** (one-sided Mann-Whitney U; "
                        "`ridge_cv_tuned` reaches `p = 0.0206` and observed RNA reaches `p = 0.0051`)."
                    ),
                    kind="warn",
                ),
                mo.ui.table(_cdf[["Source", "Contrast", "Group A Median", "Group B Median", "p (formatted)"]], pagination=False),
            ])

        if not CMS_CALLS_DF.empty:
            _items_t2.extend([
                mo.md(f"### Patient-Level Molecular Calls ({len(CMS_CALLS_DF)} Patients)"),
                mo.ui.table(CMS_CALLS_DF.head(150), pagination=True),
            ])

        tab2_cms_view = mo.vstack(_items_t2)

    return (tab2_cms_view,)


@app.cell
def _(
    EVALUATION_DFS,
    HALLMARK_DF,
    HYPOTHESIS_SUMMARY,
    MODEL_OPTIONS,
    attach_composite_q,
    go,
    mo,
    model_selector,
    pd,
):
    _sel_disp = model_selector.value
    _sel_key = MODEL_OPTIONS.get(_sel_disp, {}).get("key")
    _pm_hyps = HYPOTHESIS_SUMMARY.get("per_model_hypotheses", {})
    _raw_hyps = _pm_hyps.get(_sel_key, HYPOTHESIS_SUMMARY.get("hypotheses", {}))
    _hyps = attach_composite_q(_raw_hyps)

    if not _hyps:
        hyp_view = mo.callout(
            mo.md("Biological hypothesis summary (`results/full_cohort_v3/hypothesis_validation/hypothesis_summary.json`) was not found."),
            kind="warn",
        )
    else:
        _dom_rows = []
        _gene_rows = []
        for _hk in ["A", "B", "C", "D", "E", "Checkpoint"]:
            if _hk not in _hyps:
                continue
            _hr = _hyps[_hk]
            _comp_q = float(_hr.get("composite_q_value", 1.0))
            _dom_rows.append({
                "Domain": f"{_hk}: {_hr.get('hypothesis_description', '')}",
                "Genes Tested": ", ".join(_hr.get("genes_tested", [])),
                "Median r": round(float(_hr.get("median_pearson", 0.0)), 4),
                "Composite r": round(float(_hr.get("composite_pearson_r", 0.0)), 4),
                "Composite p": f"{float(_hr.get('composite_p_value', _hr.get('overall_p_value', 1.0))):.2e}",
                "6-Domain BH-FDR q": f"{_comp_q:.2e}",
                "Genes FDR<0.05": f"{_hr.get('n_significant_fdr', 0)} / {_hr.get('n_genes', 0)}",
                "Validated (q<0.05)": "YES" if (_comp_q < 0.05 and float(_hr.get("composite_pearson_r", 0.0)) > 0) else "NO",
            })
            for _gr in _hr.get("gene_results", []):
                _gene_rows.append({
                    "Domain": _hk,
                    "Gene": _gr.get("gene_name", ""),
                    "Pearson r": round(float(_gr.get("pearson_r", 0.0)), 4),
                    "Spearman rho": round(float(_gr.get("spearman_rho", 0.0)), 4),
                    "Spearman FDR q": f"{float(_gr.get('spearman_q', 1.0)):.2e}",
                    "FDR Sig": "Yes" if _gr.get("significant_fdr") else "No",
                    "Histology Correlate": _gr.get("correlate", ""),
                })

        _dom_df = pd.DataFrame(_dom_rows)
        _dom_fig = go.Figure(
            go.Bar(
                x=_dom_df["Domain"],
                y=_dom_df["Composite r"],
                marker_color="#2A9D8F",
                text=[f"q={q}" for q in _dom_df["6-Domain BH-FDR q"]],
                textposition="outside",
            )
        )
        _dom_fig.add_hline(y=0.25, line_dash="dash", line_color="#D90429", annotation_text="Target (r = 0.25)")
        _dom_fig.update_layout(
            title=f"6-Domain Composite Signature Pearson r & BH-FDR composite_q_value ({_sel_disp})",
            yaxis_title="Composite Signature Pearson r",
            template="plotly_white",
            height=390,
        )

        _hyp_items = [
            mo.md(
                f"## 3. Biological Domains A–E + Checkpoint & Curated Pathway Enrichment (`{_sel_disp}`)\n"
                "Each domain tests whether a patient-level z-scored composite of morphology-linked markers is accurately predicted on held-out slides, "
                "with **6-domain Benjamini-Hochberg FDR (`composite_q_value`)** controlling false positives across all six domains."
            ),
            model_selector,
            mo.callout(
                mo.md(
                    "**Why does `CD68` drop out in TCGA-COAD (`r = -0.0112`, MSE `0.1086`)?** "
                    "On chromosome 17p13.1, the `CD68` locus physically overlaps with the neighboring `MPDU1` gene. "
                    "Under **unstranded STAR RNA-seq counting** (`tpm_unstranded`), overlapping reads cannot be assigned cleanly to one strand, "
                    "compressing variance for `CD68` in COAD while specific macrophage (`CD163`, `r = 0.6602`) and T-cell (`CD3D`, `CD3E`, `CD8A`, `PTPRC`) markers remain strongly predictable."
                ),
                kind="info",
            ),
            _dom_fig,
            mo.ui.table(_dom_df, pagination=False),
            mo.md("### Marker-by-Marker Biological Breakdown"),
            mo.ui.table(pd.DataFrame(_gene_rows), pagination=True),
        ]

        _pm_hm = HYPOTHESIS_SUMMARY.get("per_model_hallmark", {})
        _pw_df = pd.DataFrame(_pm_hm[_sel_key]) if (_sel_key and _sel_key in _pm_hm) else HALLMARK_DF.copy()
        if not _pw_df.empty:
            _pw_s = _pw_df.sort_values("nes", ascending=True)
            _pw_fig = go.Figure(
                go.Bar(
                    y=[p.replace("HALLMARK_", "").replace("_", " ") for p in _pw_s["pathway"]],
                    x=_pw_s["nes"],
                    orientation="h",
                    marker_color=["#2A9D8F" if bool(s) else "#ADB5BD" for s in _pw_s["significant_fdr"]],
                    text=[f"MWU Z={z:.2f}, q={q:.2e}" for z, q in zip(_pw_s["nes"], _pw_s["fdr_q"])],
                    hoverinfo="text+y",
                )
            )
            _pw_fig.update_layout(
                title=f"Curated Hallmark Subset Enrichment (Mann-Whitney U Z-Score vs 1,000-Gene Background) — {_sel_disp}",
                xaxis_title="Mann-Whitney U Z-Score (stored as nes)",
                template="plotly_white",
                height=400,
                margin=dict(l=230, r=40, t=55, b=40),
            )
            _hyp_items.extend([
                mo.callout(
                    mo.md(
                        "**Curated subset methodology note:** These enrichment scores (`gene_set_source = curated_hallmark_subset`) "
                        "evaluate **compact 6–8 gene marker subsets** via **one-sided Mann-Whitney U z-scores** against the 1,000-gene background, "
                        "rather than full-transcriptome MSigDB GSEA."
                    ),
                    kind="neutral",
                ),
                _pw_fig,
            ])

        hyp_view = mo.vstack(_hyp_items)

    # Top-10 & Bottom-10 predicted genes table
    _pm_tb = HYPOTHESIS_SUMMARY.get("per_model_top_bottom", {})
    _tb_entry = _pm_tb.get(_sel_key) if _sel_key and _sel_key in _pm_tb else HYPOTHESIS_SUMMARY.get("top_bottom_genes", {})
    _top_rows = list(_tb_entry.get("top_10", [])) if isinstance(_tb_entry, dict) else []
    _bottom_rows = list(_tb_entry.get("bottom_10", [])) if isinstance(_tb_entry, dict) else []

    if not _top_rows and _sel_disp in EVALUATION_DFS:
        _df_tb = EVALUATION_DFS[_sel_disp].copy()
        if "gene_type" in _df_tb.columns and (_df_tb["gene_type"] == "protein_coding").any():
            _df_tb = _df_tb[_df_tb["gene_type"] == "protein_coding"]

        def _df_to_tb_recs(sub_df):
            recs = []
            for rank_i, (_, row) in enumerate(sub_df.iterrows(), start=1):
                q_val = float(row["spearman_q"]) if "spearman_q" in row else float(row.get("pearson_q", 1.0))
                p_q_val = float(row["pearson_q"]) if "pearson_q" in row else q_val
                is_sig = bool(row["significant_fdr"]) if "significant_fdr" in row else (q_val < 0.05)
                recs.append({
                    "rank": rank_i,
                    "gene": row["gene_name"] if "gene_name" in row and pd.notna(row["gene_name"]) else row["gene"],
                    "gene_id": row["gene"],
                    "pearson_r": float(row["pearson_r"]),
                    "spearman_rho": float(row.get("spearman_rho", 0.0)),
                    "spearman_q": q_val,
                    "pearson_q": p_q_val,
                    "status": "Significant (FDR < 0.05)" if is_sig else "Not Significant",
                })
            return recs

        _top_rows = _df_to_tb_recs(_df_tb.sort_values(by="pearson_r", ascending=False).head(10))
        _bottom_rows = _df_to_tb_recs(_df_tb.sort_values(by="pearson_r", ascending=True).head(10))

    if not _top_rows:
        tb_view = mo.callout(
            mo.md("Top-10 / Bottom-10 gene evaluation data unavailable."),
            kind="warn",
        )
    else:
        def _fmt_tb_df(rows):
            return pd.DataFrame([
                {
                    "Rank": r.get("rank", idx + 1),
                    "Gene": r.get("gene", ""),
                    "Ensembl ID": r.get("gene_id", ""),
                    "Pearson r": round(float(r.get("pearson_r", 0.0)), 4),
                    "Spearman rho": round(float(r.get("spearman_rho", 0.0)), 4),
                    "Spearman FDR q": f"{float(r.get('spearman_q', r.get('fdr_q', 1.0))):.2e}",
                    "Pearson FDR q": f"{float(r.get('pearson_q', r.get('fdr_q', 1.0))):.2e}",
                    "Status": r.get("status", "Significant (FDR < 0.05)" if r.get("significant_fdr") else "Not Significant"),
                }
                for idx, r in enumerate(rows)
            ])

        tb_view = mo.vstack([
            mo.md(f"### Top-10 Most Predictable vs Bottom-10 Least Predictable Genes — `{_sel_disp}`"),
            mo.md("#### Top 10 Predicted Protein-Coding Genes"),
            mo.ui.table(_fmt_tb_df(_top_rows), pagination=False),
            mo.md("#### Bottom 10 Genes (Biological Specificity Controls)"),
            mo.ui.table(_fmt_tb_df(_bottom_rows), pagination=False),
        ])

    tab3_bio_view = mo.vstack([hyp_view, tb_view])
    return hyp_view, tab3_bio_view, tb_view


@app.cell
def _(
    EPOCH_CURVES_DF,
    EPOCH_SUMMARY,
    MODEL_DISPLAY_META,
    epoch_budget_selector,
    go,
    make_subplots,
    mo,
    pd,
):
    if EPOCH_CURVES_DF.empty or not EPOCH_SUMMARY:
        tab4_epoch_view = mo.callout(
            mo.md("Epoch ablation artifacts (`results/epoch_ablation_v3/epoch_curves.csv` and `epoch_ablation_summary.json`) were not found."),
            kind="warn",
        )
    else:
        _runs = EPOCH_SUMMARY.get("runs", {})
        _models_ep = EPOCH_SUMMARY.get("models", sorted(EPOCH_CURVES_DF["model"].unique().tolist()))
        _budgets = EPOCH_SUMMARY.get("budgets", sorted(EPOCH_CURVES_DF["epoch_budget"].unique().tolist()))
        _sel_budget = int(epoch_budget_selector.value) if str(epoch_budget_selector.value).isdigit() else int(max(_budgets))

        # Epoch curves across all 6 deep models showing train_loss vs val_median_r for selected budget
        _sub_b = EPOCH_CURVES_DF[EPOCH_CURVES_DF["epoch_budget"] == _sel_budget]
        _fig_curves = make_subplots(
            rows=1,
            cols=2,
            subplot_titles=(f"Training Loss ({_sel_budget}-Epoch Budget)", f"Validation Median Pearson r ({_sel_budget}-Epoch Budget)"),
        )
        for _mk in _models_ep:
            _mdf = _sub_b[_sub_b["model"] == _mk].sort_values("epoch")
            if _mdf.empty:
                continue
            _meta = MODEL_DISPLAY_META.get(_mk, {"label": _mk, "color": "#264653"})
            _lbl = _meta["label"]
            _clr = _meta["color"]
            _fig_curves.add_trace(
                go.Scatter(x=_mdf["epoch"], y=_mdf["train_loss"], mode="lines", name=_lbl, line=dict(color=_clr), legendgroup=_mk),
                row=1,
                col=1,
            )
            _fig_curves.add_trace(
                go.Scatter(x=_mdf["epoch"], y=_mdf["val_median_r"], mode="lines", name=_lbl, line=dict(color=_clr), legendgroup=_mk, showlegend=False),
                row=1,
                col=2,
            )
            _best_rows = _mdf[_mdf["is_best"].astype(bool)]
            if not _best_rows.empty:
                _br = _best_rows.iloc[-1]
                _fig_curves.add_trace(
                    go.Scatter(
                        x=[_br["epoch"]],
                        y=[_br["val_median_r"]],
                        mode="markers",
                        marker=dict(size=9, color=_clr, symbol="star"),
                        showlegend=False,
                        legendgroup=_mk,
                        text=[f"{_lbl} best val @ ep {int(_br['epoch'])}: {_br['val_median_r']:.4f}"],
                        hoverinfo="text",
                    ),
                    row=1,
                    col=2,
                )
        _fig_curves.update_xaxes(title_text="Epoch", row=1, col=1)
        _fig_curves.update_xaxes(title_text="Epoch", row=1, col=2)
        _fig_curves.update_yaxes(title_text="Hybrid MSE+Corr Loss", row=1, col=1)
        _fig_curves.update_yaxes(title_text="Validation Median r", row=1, col=2)
        _fig_curves.update_layout(template="plotly_white", height=430, legend=dict(orientation="h", y=-0.18))

        # Best-checkpoint vs final-epoch test median r across 45 / 100 / 200
        _run_rows = []
        for _rk, _rv in _runs.items():
            _run_rows.append({
                "Model": MODEL_DISPLAY_META.get(_rv["model"], {}).get("label", _rv["model"]),
                "Budget": int(_rv["epoch_budget"]),
                "Best Epoch": int(_rv["best_epoch"]),
                "Best Val r": round(float(_rv["best_val_median_r"]), 4),
                "Final Val r": round(float(_rv["final_val_median_r"]), 4),
                "Best-Ckpt Test r": round(float(_rv["best_ckpt_test_median_r"]), 4),
                "Final-Epoch Test r": round(float(_rv["final_epoch_test_median_r"]), 4),
                "Overfit Drop (Best - Final)": round(float(_rv["best_ckpt_test_median_r"]) - float(_rv["final_epoch_test_median_r"]), 4),
                "Best FDR<0.05": int(_rv.get("best_ckpt_test_fdr05", 0)),
            })
        _rdf = pd.DataFrame(_run_rows).sort_values(["Budget", "Best-Ckpt Test r"], ascending=[True, False])

        _ep_sel_df = _rdf[_rdf["Budget"] == _sel_budget]
        _fig_overfit = go.Figure()
        _fig_overfit.add_trace(go.Bar(name="Best Validation Checkpoint (Early Stopped)", x=_ep_sel_df["Model"], y=_ep_sel_df["Best-Ckpt Test r"], marker_color="#2A9D8F"))
        _fig_overfit.add_trace(go.Bar(name=f"Final Epoch ({_sel_budget} Epochs, No Early Stopping)", x=_ep_sel_df["Model"], y=_ep_sel_df["Final-Epoch Test r"], marker_color="#E63946"))
        _fig_overfit.update_layout(
            barmode="group",
            title=f"Early Stopping vs Uncapped Training ({_sel_budget}-Epoch Budget): Test Median Pearson r",
            yaxis_title="Held-Out Test Median Pearson r",
            template="plotly_white",
            height=400,
        )

        tab4_epoch_view = mo.vstack([
            mo.md(
                "## 4. Epoch Ablation (`45 / 100 / 200` Epochs): Why Early Stopping Matters\n"
                "Across `45`, `100`, and `200` epoch budgets on `320` training patients, longer training pushes training loss toward zero "
                "while validation and held-out test correlation peak early (epochs `9–48`) and then **decline** due to memorization. "
                "Restoring the validation-best checkpoint recovers peak test generalization (`0.383–0.388` for Edge-Aware Spatial Transformer) while avoiding overfitting drops of up to `-0.08` r."
            ),
            epoch_budget_selector,
            _fig_curves,
            _fig_overfit,
            mo.ui.table(_rdf, pagination=False),
        ])

    return (tab4_epoch_view,)


@app.cell
def _(
    MODEL_DISPLAY_META,
    PHIKON_COMPARISON,
    PHIKON_DIR,
    go,
    mo,
    pd,
    phikon_model_selector,
    px,
    safe_csv,
):
    if not PHIKON_COMPARISON:
        tab5_phikon_view = mo.callout(
            mo.md("Phikon vs ResNet-50 comparison report (`results/phikon_vs_resnet50_benchmark_v2/comparison_report.json`) was not found."),
            kind="warn",
        )
    else:
        _cohort = PHIKON_COMPARISON.get("cohort", {})
        _backbones = PHIKON_COMPARISON.get("backbones", {})
        _deltas = PHIKON_COMPARISON.get("head_to_head_delta_phikon_minus_resnet50", {})
        _ph_models = _backbones.get("phikon", {}).get("models", {})
        _rn_models = _backbones.get("resnet50", {}).get("models", {})

        _rows = []
        for _mk in _ph_models.keys():
            _pm = _ph_models.get(_mk, {})
            _rm = _rn_models.get(_mk, {})
            _dm = _deltas.get(_mk, {})
            _rows.append({
                "Model": MODEL_DISPLAY_META.get(_mk, {}).get("label", _mk.replace("_", " ").title()),
                "key": _mk,
                "Phikon (768D) Med r": round(float(_pm.get("median_pearson_r", 0.0)), 4),
                "ResNet-50 (2048D) Med r": round(float(_rm.get("median_pearson_r", 0.0)), 4),
                "Delta (Phikon - ResNet-50)": round(float(_dm.get("delta_median_pearson_r", 0.0)), 4),
                "% Genes Phikon > ResNet-50": round(float(_dm.get("pct_genes_phikon_higher_r", 0.0)), 1),
                "Wilcoxon p": f"{float(_dm.get('wilcoxon_p_value', 1.0)):.2e}",
                "Phikon FDR<0.05": int(_pm.get("significant_genes_spearman_fdr05", 0)),
                "ResNet-50 FDR<0.05": int(_rm.get("significant_genes_spearman_fdr05", 0)),
            })
        _pdf = pd.DataFrame(_rows)

        _bar_fig = go.Figure()
        _bar_fig.add_trace(go.Bar(name="Owkin Phikon ViT-B/16 (768D)", x=_pdf["Model"], y=_pdf["Phikon (768D) Med r"], marker_color="#F15BB5"))
        _bar_fig.add_trace(go.Bar(name="ImageNet ResNet-50 (2048D)", x=_pdf["Model"], y=_pdf["ResNet-50 (2048D) Med r"], marker_color="#457B9D"))
        _bar_fig.update_layout(
            barmode="group",
            title=f"Controlled {_cohort.get('n_patients_total', 120)}-Patient Parity Benchmark ({_cohort.get('n_train', 84)}/{_cohort.get('n_val', 18)}/{_cohort.get('n_test', 18)}): Phikon vs ResNet-50",
            yaxis_title="Test Median Pearson r",
            template="plotly_white",
            height=400,
        )

        _items_t5 = [
            mo.md(
                "## 5. Pathology Foundation Pilot: Owkin Phikon (768D) vs ImageNet ResNet-50 (2048D)\n"
                f"Both backbones were extracted at **exact patch-coordinate parity** (`{_cohort.get('total_patches_evaluated', 23037):,}` patches across `{_cohort.get('n_patients_total', 120)}` Primary Tumor patients). "
                "Despite 2.67x smaller embeddings, Phikon boosts fairly tuned linear and deep models by `+0.0458` to `+0.0799` median Pearson r."
            )
        ]
        if PHIKON_COMPARISON.get("ssl_pretraining_overlap_caveat"):
            _items_t5.append(
                mo.callout(
                    mo.md(f"**SSL Pretraining Overlap Caveat:** {PHIKON_COMPARISON['ssl_pretraining_overlap_caveat']}"),
                    kind="info",
                )
            )
        _items_t5.extend([_bar_fig, mo.ui.table(_pdf.drop(columns=["key"]), pagination=False), phikon_model_selector])

        # Paired per-gene scatter from tracked CSVs for selected model
        _sel_ph_model = phikon_model_selector.value
        _ph_csv = safe_csv(PHIKON_DIR / f"phikon_{_sel_ph_model}_gene_evaluations.csv")
        _rn_csv = safe_csv(PHIKON_DIR / f"resnet50_{_sel_ph_model}_gene_evaluations.csv")
        if not _ph_csv.empty and not _rn_csv.empty:
            _merged = _ph_csv[["gene", "gene_name", "pearson_r"]].merge(
                _rn_csv[["gene", "pearson_r"]], on="gene", suffixes=("_phikon", "_resnet50")
            )
            _merged["Winner"] = _merged["pearson_r_phikon"] > _merged["pearson_r_resnet50"]
            _sc = px.scatter(
                _merged,
                x="pearson_r_resnet50",
                y="pearson_r_phikon",
                color="Winner",
                hover_data=["gene_name", "gene"],
                title=f"Per-Gene Paired Comparison (1,000 Genes, {_sel_ph_model}): Phikon vs ResNet-50",
                labels={"pearson_r_resnet50": "ResNet-50 (2048D) Pearson r", "pearson_r_phikon": "Phikon (768D) Pearson r"},
                color_discrete_map={True: "#F15BB5", False: "#457B9D"},
                template="plotly_white",
                height=410,
            )
            _sc.add_shape(type="line", x0=-0.5, y0=-0.5, x1=0.9, y1=0.9, line=dict(color="#1D3557", dash="dash"))
            _items_t5.append(_sc)

        tab5_phikon_view = mo.vstack(_items_t5)

    return (tab5_phikon_view,)


@app.cell
def _(MULTITISSUE_SUMMARY, mo):
    _cohorts = list(MULTITISSUE_SUMMARY.get("cohorts", {}).keys()) or ["luad", "brca"]
    mt_cohort_selector = mo.ui.dropdown(
        options=[c.upper() for c in _cohorts],
        value=_cohorts[0].upper(),
        label="Tissue Cohort:",
    )
    mt_backbone_selector = mo.ui.dropdown(
        options=["phikon", "resnet50"],
        value="phikon",
        label="Feature Backbone:",
    )
    mt_controls = mo.hstack([mt_cohort_selector, mt_backbone_selector], justify="start", gap=2)
    return mt_backbone_selector, mt_cohort_selector, mt_controls


@app.cell
def _(
    MODEL_DISPLAY_META,
    MULTITISSUE_MANIFEST,
    MULTITISSUE_SUMMARY,
    attach_composite_q,
    go,
    mo,
    mt_backbone_selector,
    mt_cohort_selector,
    mt_controls,
    pd,
):
    _cohorts = MULTITISSUE_SUMMARY.get("cohorts", {})
    _ckey = mt_cohort_selector.value.lower()
    _bkey = mt_backbone_selector.value

    if not _cohorts or _ckey not in _cohorts:
        tab6_multitissue_view = mo.callout(
            mo.md("Multi-tissue summary (`results/multitissue_v1/multitissue_benchmark_summary.json`) was not found."),
            kind="warn",
        )
    else:
        _cd = _cohorts[_ckey]
        _bd = _cd.get("by_backbone", {}).get(_bkey, {})
        _sc = _cd.get("split_counts", {})
        _n_pts = _cd.get("n_aligned_patients", "?")
        _mt_info = MULTITISSUE_MANIFEST.get(f"TCGA-{_ckey.upper()}", {})

        # 1. In-Domain Frozen vs FFPE + 50/50 Ensemble
        _by_mod = _bd.get("by_modality", {})
        _ens = _bd.get("paired_frozen_ffpe_ensemble", {})
        _froz_models = {
            **(_by_mod.get("frozen", {}).get("linear_baselines", {})),
            **(_by_mod.get("frozen", {}).get("deep_architectures", {})),
        }
        _ffpe_models = {
            **(_by_mod.get("ffpe", {}).get("linear_baselines", {})),
            **(_by_mod.get("ffpe", {}).get("deep_architectures", {})),
        }
        _eval_order = [
            "edge_aware_transformer",
            "patch_gcn_network",
            "foundation_lora_adapter",
            "gated_attention_mil",
            "ridge_cv_tuned",
            "elastic_net_regression",
        ]
        _mod_rows = []
        for _mk in _eval_order:
            if _mk not in _froz_models and _mk not in _ffpe_models:
                continue
            _fr_r = float(_froz_models.get(_mk, {}).get("median_pearson_r", 0.0))
            _ff_r = float(_ffpe_models.get(_mk, {}).get("median_pearson_r", 0.0))
            _en_entry = _ens.get(_mk, {})
            _en_r = float(_en_entry.get("median_pearson_r", 0.0))
            _vs_froz = _en_entry.get("vs_frozen_wilcoxon", {})
            _vs_ffpe = _en_entry.get("vs_ffpe_wilcoxon", {})
            _mod_rows.append({
                "Model": MODEL_DISPLAY_META.get(_mk, {}).get("label", _mk),
                "Frozen Med r": round(_fr_r, 4),
                "FFPE Med r": round(_ff_r, 4),
                "50/50 Ensemble Med r": round(_en_r, 4),
                "Gain vs Frozen": f"{float(_vs_froz.get('median_diff', 0.0)):+.4f} (p={float(_vs_froz.get('p_value', 1.0)):.1e})" if _vs_froz else "N/A",
                "Gain vs FFPE": f"{float(_vs_ffpe.get('median_diff', 0.0)):+.4f} (p={float(_vs_ffpe.get('p_value', 1.0)):.1e})" if _vs_ffpe else "N/A",
                "Ensemble FDR<0.05": int(_en_entry.get("significant_genes_fdr05", 0)),
            })
        _mod_df = pd.DataFrame(_mod_rows)

        _fig_mod = go.Figure()
        _fig_mod.add_trace(go.Bar(name="Frozen Section (TS/BS)", x=_mod_df["Model"], y=_mod_df["Frozen Med r"], marker_color="#457B9D"))
        _fig_mod.add_trace(go.Bar(name="Diagnostic FFPE (DX)", x=_mod_df["Model"], y=_mod_df["FFPE Med r"], marker_color="#E76F51"))
        _fig_mod.add_trace(go.Bar(name="Paired 50/50 Frozen+FFPE Ensemble", x=_mod_df["Model"], y=_mod_df["50/50 Ensemble Med r"], marker_color="#2A9D8F"))
        _fig_mod.update_layout(
            barmode="group",
            title=f"TCGA-{_ckey.upper()} (N={_n_pts}) — Frozen vs FFPE vs 50/50 Ensemble ({_bkey.upper()})",
            yaxis_title="Test Median Pearson r",
            template="plotly_white",
            height=410,
        )

        # 2. Cross-modality transfer
        _cm = _bd.get("cross_modality", {})
        _cm_rows = []
        for _dir_k, _dir_lbl in [("frozen_to_ffpe", "Frozen -> FFPE"), ("ffpe_to_frozen", "FFPE -> Frozen")]:
            for _nm_k, _nm_lbl in [("zeroshot", "Zero-Shot"), ("target_norm", "Target-Norm")]:
                for _mk in _eval_order:
                    _entry = _cm.get(_dir_k, {}).get(_nm_k, {}).get(_mk)
                    if not _entry:
                        continue
                    _cm_rows.append({
                        "Direction": _dir_lbl,
                        "Calibration": _nm_lbl,
                        "Model": MODEL_DISPLAY_META.get(_mk, {}).get("label", _mk),
                        "Transfer Med r": round(float(_entry.get("median_pearson_r", 0.0)), 4),
                        "FDR<0.05": int(_entry.get("significant_genes_fdr05", 0)),
                    })
        _cm_df = pd.DataFrame(_cm_rows)
        _fig_cm = go.Figure()
        if not _cm_df.empty:
            for (_d_lbl, _c_lbl), _grp in _cm_df.groupby(["Direction", "Calibration"]):
                _fig_cm.add_trace(go.Bar(name=f"{_d_lbl} ({_c_lbl})", x=_grp["Model"], y=_grp["Transfer Med r"]))
            _fig_cm.update_layout(
                barmode="group",
                title=f"Cross-Modality Transfer ({_ckey.upper()} / {_bkey.upper()}): Zero-Shot vs Target-Norm",
                yaxis_title="Test Median Pearson r",
                template="plotly_white",
                height=390,
            )

        # 3. Domain validation (Frozen & FFPE) with 6-domain BH-FDR composite_q_value
        _bio_rows = []
        for _mod_k in ("frozen", "ffpe"):
            _hraw = _by_mod.get(_mod_k, {}).get("hypothesis_validation", {})
            _hwith_q = attach_composite_q(_hraw)
            for _hk, _hv in _hwith_q.items():
                _bio_rows.append({
                    "Modality": _mod_k.upper(),
                    "Domain": f"{_hk}: {_hv.get('hypothesis_description', '')}",
                    "Median r": round(float(_hv.get("median_pearson", 0.0)), 4),
                    "Composite r": round(float(_hv.get("composite_pearson_r", 0.0)), 4),
                    "6-Domain BH-FDR q": f"{float(_hv.get('composite_q_value', 1.0)):.2e}",
                    "FDR Genes": f"{_hv.get('n_significant_fdr', 0)} / {_hv.get('n_genes', 0)}",
                })

        _items_t6 = [
            mo.md(
                f"## 6. Multi-Tissue Paired Generalization: TCGA-LUAD (`N=199`) & TCGA-BRCA (`N=200`)\n"
                f"Active Cohort: **TCGA-{_ckey.upper()}** (`{_n_pts}` aligned patients; splits `{_sc.get('train', '?')}/{_sc.get('val', '?')}/{_sc.get('test', '?')}`; "
                f"`{_mt_info.get('n_unique_tss', '?')}` hospitals), where **every patient has both a Frozen slide and a diagnostic FFPE slide** matched to RNA-seq. "
                "Use the selectors below to switch cohort (`LUAD` / `BRCA`) and backbone (`phikon` / `resnet50`)."
            ),
            mt_controls,
            _fig_mod,
            mo.ui.table(_mod_df, pagination=False),
        ]
        if not _cm_df.empty:
            _items_t6.extend([
                mo.md("### Cross-Modality Domain Shift (`Frozen -> FFPE` vs `FFPE -> Frozen`)"),
                _fig_cm,
                mo.ui.table(_cm_df, pagination=False),
            ])
        if _bio_rows:
            _items_t6.extend([
                mo.md("### Multi-Tissue 6-Domain Biological Validation (BH-FDR `composite_q_value`)"),
                mo.ui.table(pd.DataFrame(_bio_rows), pagination=False),
            ])

        tab6_multitissue_view = mo.vstack(_items_t6)

    return (tab6_multitissue_view,)


@app.cell
def _(
    nav_tabs,
    tab1_coad_view,
    tab2_cms_view,
    tab3_bio_view,
    tab4_epoch_view,
    tab5_phikon_view,
    tab6_multitissue_view,
):
    _views = {
        "1. COAD Model Zoo & Genes": tab1_coad_view,
        "2. CMS1-CMS4 & PanCanAtlas": tab2_cms_view,
        "3. Biological Domains": tab3_bio_view,
        "4. Epoch Ablation (45/100/200)": tab4_epoch_view,
        "5. Phikon vs ResNet-50": tab5_phikon_view,
        "6. Multi-Tissue (LUAD & BRCA)": tab6_multitissue_view,
    }
    active_tab_view = _views.get(nav_tabs.value, tab1_coad_view)
    active_tab_view
    return (active_tab_view,)


if __name__ == "__main__":
    app.run()
