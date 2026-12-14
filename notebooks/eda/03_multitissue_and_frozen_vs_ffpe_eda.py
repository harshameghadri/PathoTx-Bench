#!/usr/bin/env python3
"""
PathoTx-Bench EDA 03: Multi-Tissue (LUAD & BRCA), Frozen vs FFPE, Cross-Modality Transfer,
50/50 Ensembles & Pan-Cancer Biological Domains.

Author: Sri Harsha Meghadri
Fresh-clone safe: consumes tracked JSON/CSV receipts under results/multitissue_v1/,
results/full_cohort_v3/, manifests/, and splits/multitissue/.

Run:
    marimo run notebooks/eda/03_multitissue_and_frozen_vs_ffpe_eda.py
    marimo edit notebooks/eda/03_multitissue_and_frozen_vs_ffpe_eda.py
"""

import marimo

__generated_with = "0.24.0"
app = marimo.App(width="full", app_title="PathoTx-Bench EDA 03: Multi-Tissue & Frozen vs FFPE")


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

    return Path, go, json, mo, np, os, pd, px


@app.cell
def _(Path, json, np, os, pd):
    def _resolve_roots():
        env_val = os.environ.get("PATHOTX_RESULTS_ROOT", "").strip()
        if env_val:
            cand = Path(env_val).expanduser().resolve()
            if (cand / "results").is_dir():
                return cand, cand / "results"
            if (cand / "multitissue_v1").is_dir() or (cand / "full_cohort_v3").is_dir() or cand.name == "results":
                return cand.parent, cand
            return cand, cand / "results"
        cwd = Path.cwd()
        if (cwd / "results").is_dir() and (cwd / "splits").is_dir():
            return cwd.resolve(), (cwd / "results").resolve()
        proj = Path(__file__).resolve().parents[2]
        return proj, proj / "results"

    def _safe_json(p):
        if p.is_file():
            try:
                return json.loads(p.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                return {}
        return {}

    def _safe_csv(p):
        if p.is_file():
            try:
                return pd.read_csv(p)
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
        if keys and not all("composite_q_value" in out[k] and out[k]["composite_q_value"] is not None for k in keys):
            pvals = [float(out[k].get("composite_p_value", out[k].get("overall_p_value", 1.0))) for k in keys]
            qvals = _compute_bh_q(pvals)
            for k, qv in zip(keys, qvals):
                out[k]["composite_q_value"] = float(qv)
        return out

    PROJECT_ROOT, RESULTS_ROOT = _resolve_roots()
    MT_DIR = RESULTS_ROOT / "multitissue_v1"
    _coad_v4 = RESULTS_ROOT / "full_cohort_v4_20x"
    COAD_DIR = _coad_v4 if (_coad_v4 / "final_benchmark_report.json").is_file() else (RESULTS_ROOT / "full_cohort_v3")
    MANIFESTS_DIR = PROJECT_ROOT / "manifests"

    MULTITISSUE_SUMMARY = _safe_json(MT_DIR / "multitissue_benchmark_summary.json")
    MANIFEST_SUMMARY = _safe_json(MANIFESTS_DIR / "multitissue_manifest_summary.json")
    COAD_HYP = _safe_json(COAD_DIR / "hypothesis_validation" / "hypothesis_summary.json")
    HALLMARK_DF = _safe_csv(COAD_DIR / "hypothesis_validation" / "hallmark_enrichment.csv")

    MODEL_LABELS = {
        "edge_aware_transformer": "Edge-Aware Spatial Transformer",
        "patch_gcn_network": "Patch-GCN Network",
        "foundation_lora_adapter": "LoRA Foundation Adapter",
        "gated_attention_mil": "Gated Attention MIL",
        "ridge_cv_tuned": "Tuned RidgeCV (25-Alpha GCV)",
        "elastic_net_regression": "ElasticNet",
        "mean_predictor": "Mean Predictor",
    }

    attach_composite_q = _attach_composite_q
    safe_csv = _safe_csv
    return (
        COAD_DIR,
        COAD_HYP,
        HALLMARK_DF,
        MANIFEST_SUMMARY,
        MODEL_LABELS,
        MT_DIR,
        MULTITISSUE_SUMMARY,
        attach_composite_q,
        safe_csv,
    )


@app.cell
def _(MANIFEST_SUMMARY, MULTITISSUE_SUMMARY, mo):
    _cohorts = MULTITISSUE_SUMMARY.get("cohorts", {})
    _luad = _cohorts.get("luad", {})
    _brca = _cohorts.get("brca", {})
    _luad_m = MANIFEST_SUMMARY.get("TCGA-LUAD", {})
    _brca_m = MANIFEST_SUMMARY.get("TCGA-BRCA", {})
    _luad_ens = _luad.get("by_backbone", {}).get("phikon", {}).get("paired_frozen_ffpe_ensemble", {}).get("edge_aware_transformer", {}).get("median_pearson_r")
    _brca_ens = _brca.get("by_backbone", {}).get("phikon", {}).get("paired_frozen_ffpe_ensemble", {}).get("edge_aware_transformer", {}).get("median_pearson_r")

    eda3_header = mo.vstack([
        mo.md(
            "# PathoTx-Bench EDA 03: Multi-Tissue Generalization (`LUAD` & `BRCA`), Frozen vs FFPE & Biological Domains\n"
            "*Author: **Sri Harsha Meghadri** — Evaluating how PathoTx-Bench generalizes beyond colon cancer to paired lung adenocarcinoma (`TCGA-LUAD`) and breast invasive carcinoma (`TCGA-BRCA`), "
            "comparing Frozen cryosections vs diagnostic FFPE slides, cross-modality transfer, 50/50 paired ensembles, and 6-domain biological validation.*"
        ),
        mo.hstack(
            [
                mo.stat(value=f"N={_luad.get('n_aligned_patients', '?')}", label="TCGA-LUAD Paired Cohort", caption=f"From {_luad_m.get('n_eligible_patients_all_3_modalities', '?')} eligible ({_luad_m.get('n_unique_tss', '?')} TSS) | {_luad.get('split_counts', {})}"),
                mo.stat(value=f"N={_brca.get('n_aligned_patients', '?')}", label="TCGA-BRCA Paired Cohort", caption=f"From {_brca_m.get('n_eligible_patients_all_3_modalities', '?')} eligible ({_brca_m.get('n_unique_tss', '?')} TSS) | {_brca.get('split_counts', {})}"),
                mo.stat(value=f"{_luad_ens:.4f}" if _luad_ens is not None else "N/A", label="LUAD Phikon 50/50 Ensemble", caption="Edge-Aware Spatial Transformer"),
                mo.stat(value=f"{_brca_ens:.4f}" if _brca_ens is not None else "N/A", label="BRCA Phikon 50/50 Ensemble", caption="Edge-Aware Spatial Transformer"),
            ],
            justify="space-between",
        ),
    ])
    eda3_header
    return (eda3_header,)


@app.cell
def _(MULTITISSUE_SUMMARY, mo):
    _c_opts = [c.upper() for c in MULTITISSUE_SUMMARY.get("cohorts", {}).keys()] or ["LUAD", "BRCA"]
    cohort_selector = mo.ui.dropdown(options=_c_opts, value=_c_opts[0], label="Tissue Cohort:")
    backbone_selector = mo.ui.dropdown(options=["phikon", "resnet50"], value="phikon", label="Feature Backbone:")
    metric_selector = mo.ui.dropdown(
        options=["median_pearson_r", "median_spearman_rho", "significant_genes_fdr05"],
        value="median_pearson_r",
        label="Evaluation Metric:",
    )
    return backbone_selector, cohort_selector, metric_selector


@app.cell
def _(
    MODEL_LABELS,
    MULTITISSUE_SUMMARY,
    backbone_selector,
    cohort_selector,
    go,
    metric_selector,
    mo,
    pd,
    px,
):
    _cohorts = MULTITISSUE_SUMMARY.get("cohorts", {})
    if not _cohorts:
        matrix_view = mo.callout(
            mo.md("Multi-tissue benchmark summary (`results/multitissue_v1/multitissue_benchmark_summary.json`) was not found."),
            kind="warn",
        )
    else:
        _metric = metric_selector.value
        _all_rows = []
        for _ck, _cd in _cohorts.items():
            for _bk in ("phikon", "resnet50"):
                _bd = _cd.get("by_backbone", {}).get(_bk, {})
                for _mod in ("frozen", "ffpe"):
                    _md = _bd.get("by_modality", {}).get(_mod, {})
                    _mgroup = {**_md.get("linear_baselines", {}), **_md.get("deep_architectures", {})}
                    for _mk, _mv in _mgroup.items():
                        if _mk == "mean_predictor":
                            continue
                        _all_rows.append({
                            "Cohort": _ck.upper(),
                            "Backbone": _bk.upper(),
                            "Modality": _mod.upper(),
                            "Condition": f"{_ck.upper()} {_mod.upper()} ({_bk})",
                            "Model": MODEL_LABELS.get(_mk, _mk),
                            "model_key": _mk,
                            "Value": float(_mv.get(_metric, 0.0)),
                            "Median r": round(float(_mv.get("median_pearson_r", 0.0)), 4),
                            "Median rho": round(float(_mv.get("median_spearman_rho", 0.0)), 4),
                            "FDR<0.05": int(_mv.get("significant_genes_fdr05", 0)),
                        })
        _mdf = pd.DataFrame(_all_rows)

        _sel_c = cohort_selector.value
        _sel_b = backbone_selector.value.upper()
        _sub_cb = _mdf[(_mdf["Cohort"] == _sel_c) & (_mdf["Backbone"] == _sel_b)]
        _fig_grid = px.bar(
            _mdf,
            x="Model",
            y="Value",
            color="Backbone",
            facet_col="Modality",
            facet_row="Cohort",
            barmode="group",
            title=f"Full Multi-Tissue Matrix (LUAD & BRCA x Frozen & FFPE x Phikon & ResNet-50) — {_metric}",
            template="plotly_white",
            height=620,
        )
        _fig_grid.update_xaxes(tickangle=-25)

        # Phikon vs ResNet-50 Wilcoxon delta table for active cohort
        _pvr = _cohorts.get(_sel_c.lower(), {}).get("phikon_vs_resnet50", {})
        _pvr_rows = []
        for _mod in ("frozen", "ffpe"):
            for _mk, _dv in _pvr.get(_mod, {}).items():
                _pvr_rows.append({
                    "Modality": _mod.upper(),
                    "Model": MODEL_LABELS.get(_mk, _mk),
                    "Phikon Med r": round(float(_dv.get("median_a", 0.0)), 4),
                    "ResNet-50 Med r": round(float(_dv.get("median_b", 0.0)), 4),
                    "Paired Delta": f"{float(_dv.get('median_diff', 0.0)):+.4f}",
                    "% Genes Phikon > ResNet-50": round(float(_dv.get("pct_a_gt_b", 0.0)), 1),
                    "Wilcoxon p": f"{float(_dv.get('p_value', 1.0)):.2e}",
                })

        _items_m = [
            mo.md(
                "## 1. Frozen vs FFPE × ResNet-50 vs Phikon Matrix (`TCGA-LUAD` & `TCGA-BRCA`)\n"
                "Each patient in this paired study has **both** a Frozen cryosection and a diagnostic FFPE slide. "
                "Across nearly every cohort, modality, and model, pathology-pretrained `Phikon` (768D) outperforms `ResNet-50` (2048D) by `+0.03` to `+0.10` median Pearson r."
            ),
            mo.hstack([cohort_selector, backbone_selector, metric_selector], justify="start", gap=2),
            _fig_grid,
            mo.md(f"### Paired Phikon vs ResNet-50 Gains in TCGA-{_sel_c}"),
            mo.ui.table(pd.DataFrame(_pvr_rows), pagination=False),
            mo.md(f"### Active Cohort Summary (`{_sel_c}` / `{_sel_b}`)"),
            mo.ui.table(_sub_cb[["Modality", "Model", "Median r", "Median rho", "FDR<0.05"]], pagination=False),
        ]
        matrix_view = mo.vstack(_items_m)

    matrix_view
    return (matrix_view,)


@app.cell
def _(MODEL_LABELS, MULTITISSUE_SUMMARY, backbone_selector, cohort_selector, go, mo, pd):
    _cohorts = MULTITISSUE_SUMMARY.get("cohorts", {})
    _ck = cohort_selector.value.lower()
    _bk = backbone_selector.value
    _bd = _cohorts.get(_ck, {}).get("by_backbone", {}).get(_bk, {})
    _cm = _bd.get("cross_modality", {})
    _ens = _bd.get("paired_frozen_ffpe_ensemble", {})
    _by_mod = _bd.get("by_modality", {})

    if not _cm and not _ens:
        transfer_ens_view = mo.callout(
            mo.md("Cross-modality transfer and paired ensemble fields were not found in `multitissue_benchmark_summary.json`."),
            kind="warn",
        )
    else:
        _order = [
            "edge_aware_transformer",
            "patch_gcn_network",
            "foundation_lora_adapter",
            "gated_attention_mil",
            "ridge_cv_tuned",
            "elastic_net_regression",
        ]
        # Cross-modality chart
        _cm_rows = []
        for _dir_k, _dir_lbl in [("frozen_to_ffpe", "Frozen -> FFPE"), ("ffpe_to_frozen", "FFPE -> Frozen")]:
            for _nm_k, _nm_lbl in [("zeroshot", "Zero-Shot"), ("target_norm", "Target-Norm")]:
                for _mk in _order:
                    _ev = _cm.get(_dir_k, {}).get(_nm_k, {}).get(_mk)
                    if not _ev:
                        continue
                    _cm_rows.append({
                        "Direction": _dir_lbl,
                        "Mode": _nm_lbl,
                        "Model": MODEL_LABELS.get(_mk, _mk),
                        "Median r": round(float(_ev.get("median_pearson_r", 0.0)), 4),
                        "FDR<0.05": int(_ev.get("significant_genes_fdr05", 0)),
                    })
        _cm_df = pd.DataFrame(_cm_rows)
        _fig_cm = go.Figure()
        for (_d, _m), _grp in _cm_df.groupby(["Direction", "Mode"]):
            _fig_cm.add_trace(go.Bar(name=f"{_d} ({_m})", x=_grp["Model"], y=_grp["Median r"]))
        _fig_cm.update_layout(
            barmode="group",
            title=f"Cross-Modality Domain Transfer ({_ck.upper()} / {_bk.upper()}): Zero-Shot vs Target-Norm",
            yaxis_title="Test Median Pearson r",
            template="plotly_white",
            height=400,
        )

        # 50/50 Frozen+FFPE Ensemble boost chart
        _froz_m = {**(_by_mod.get("frozen", {}).get("linear_baselines", {})), **(_by_mod.get("frozen", {}).get("deep_architectures", {}))}
        _ffpe_m = {**(_by_mod.get("ffpe", {}).get("linear_baselines", {})), **(_by_mod.get("ffpe", {}).get("deep_architectures", {}))}
        _ens_rows = []
        for _mk in _order:
            if _mk not in _ens:
                continue
            _ev = _ens[_mk]
            _vs_f = _ev.get("vs_frozen_wilcoxon", {})
            _vs_d = _ev.get("vs_ffpe_wilcoxon", {})
            _ens_rows.append({
                "Model": MODEL_LABELS.get(_mk, _mk),
                "Frozen Med r": round(float(_froz_m.get(_mk, {}).get("median_pearson_r", 0.0)), 4),
                "FFPE Med r": round(float(_ffpe_m.get(_mk, {}).get("median_pearson_r", 0.0)), 4),
                "50/50 Ensemble Med r": round(float(_ev.get("median_pearson_r", 0.0)), 4),
                "Boost vs Frozen": f"{float(_vs_f.get('median_diff', 0.0)):+.4f} (p={float(_vs_f.get('p_value', 1.0)):.1e})",
                "Boost vs FFPE": f"{float(_vs_d.get('median_diff', 0.0)):+.4f} (p={float(_vs_d.get('p_value', 1.0)):.1e})",
                "Ensemble FDR<0.05": int(_ev.get("significant_genes_fdr05", 0)),
            })
        _ens_df = pd.DataFrame(_ens_rows)
        _fig_ens = go.Figure()
        _fig_ens.add_trace(go.Bar(name="Frozen Only", x=_ens_df["Model"], y=_ens_df["Frozen Med r"], marker_color="#457B9D"))
        _fig_ens.add_trace(go.Bar(name="FFPE Only", x=_ens_df["Model"], y=_ens_df["FFPE Med r"], marker_color="#E76F51"))
        _fig_ens.add_trace(go.Bar(name="50/50 Frozen+FFPE Ensemble", x=_ens_df["Model"], y=_ens_df["50/50 Ensemble Med r"], marker_color="#2A9D8F"))
        _fig_ens.update_layout(
            barmode="group",
            title=f"Paired 50/50 Frozen + FFPE Ensemble Boost ({_ck.upper()} / {_bk.upper()})",
            yaxis_title="Test Median Pearson r",
            template="plotly_white",
            height=400,
        )

        transfer_ens_view = mo.vstack([
            mo.md(
                "## 2. Cross-Modality Transfer & Paired `50/50` Frozen + FFPE Ensemble Boosts\n"
                "- **Cross-Modality Transfer:** Training on Frozen cryosections and testing on FFPE slides (or vice versa) causes a domain shift drop; "
                "`target_norm` (re-normalizing patch embeddings to the target prep statistics) and `Phikon` SSL representations noticeably soften the drop.\n"
                "- **`50/50` Paired Ensemble:** Averaging predictions from a patient's Frozen and FFPE models **beats both individual preparations simultaneously** across every tested architecture."
            ),
            _fig_cm,
            mo.ui.table(_cm_df, pagination=False),
            _fig_ens,
            mo.ui.table(_ens_df, pagination=False),
        ])

    transfer_ens_view
    return (transfer_ens_view,)


@app.cell
def _(
    COAD_DIR,
    COAD_HYP,
    HALLMARK_DF,
    MT_DIR,
    MULTITISSUE_SUMMARY,
    attach_composite_q,
    backbone_selector,
    cohort_selector,
    go,
    mo,
    pd,
    safe_csv,
):
    _ck = cohort_selector.value.lower()
    _bk = backbone_selector.value
    _cohorts = MULTITISSUE_SUMMARY.get("cohorts", {})
    _bd = _cohorts.get(_ck, {}).get("by_backbone", {}).get(_bk, {})

    _dom_rows = []
    # 1. COAD full_cohort_v3 biological domains
    _coad_hyps = attach_composite_q(COAD_HYP.get("hypotheses", {}))
    for _hk in ["A", "B", "C", "D", "E", "Checkpoint"]:
        if _hk in _coad_hyps:
            _hv = _coad_hyps[_hk]
            _dom_rows.append({
                "Cohort / Modality": "COAD (Frozen/Flanking, ResNet-50)",
                "Domain": f"{_hk}: {_hv.get('hypothesis_description', '')}",
                "Median r": round(float(_hv.get("median_pearson", 0.0)), 4),
                "Composite r": round(float(_hv.get("composite_pearson_r", 0.0)), 4),
                "Composite p": f"{float(_hv.get('composite_p_value', _hv.get('overall_p_value', 1.0))):.2e}",
                "6-Domain BH-FDR q": f"{float(_hv.get('composite_q_value', 1.0)):.2e}",
                "Genes FDR<0.05": f"{_hv.get('n_significant_fdr', 0)} / {_hv.get('n_genes', 0)}",
            })

    # 2. Active multi-tissue cohort (Frozen & FFPE)
    for _mod in ("frozen", "ffpe"):
        _mt_hyps = attach_composite_q(_bd.get("by_modality", {}).get(_mod, {}).get("hypothesis_validation", {}))
        for _hk in ["A", "B", "C", "D", "E", "Checkpoint"]:
            if _hk in _mt_hyps:
                _hv = _mt_hyps[_hk]
                _dom_rows.append({
                    "Cohort / Modality": f"{_ck.upper()} ({_mod.upper()}, {_bk})",
                    "Domain": f"{_hk}: {_hv.get('hypothesis_description', '')}",
                    "Median r": round(float(_hv.get("median_pearson", 0.0)), 4),
                    "Composite r": round(float(_hv.get("composite_pearson_r", 0.0)), 4),
                    "Composite p": f"{float(_hv.get('composite_p_value', _hv.get('overall_p_value', 1.0))):.2e}",
                    "6-Domain BH-FDR q": f"{float(_hv.get('composite_q_value', 1.0)):.2e}",
                    "Genes FDR<0.05": f"{_hv.get('n_significant_fdr', 0)} / {_hv.get('n_genes', 0)}",
                })

    if not _dom_rows:
        bio_mt_view = mo.callout(
            mo.md("Biological domain summaries (`hypothesis_summary.json` / `multitissue_benchmark_summary.json`) were not found."),
            kind="warn",
        )
    else:
        _bdf = pd.DataFrame(_dom_rows)
        _fig_bio = go.Figure()
        for _cm_lbl, _grp in _bdf.groupby("Cohort / Modality"):
            _fig_bio.add_trace(go.Bar(name=_cm_lbl, x=_grp["Domain"], y=_grp["Composite r"]))
        _fig_bio.add_hline(y=0.25, line_dash="dash", line_color="#D90429")
        _fig_bio.update_layout(
            barmode="group",
            title=f"Pan-Cancer Biological Domain Composites: COAD vs {_ck.upper()} Frozen vs {_ck.upper()} FFPE ({_bk})",
            yaxis_title="Composite Signature Pearson r",
            template="plotly_white",
            height=420,
        )

        # Cross-tissue CD68 vs CD163 vs CD8A check from tracked CSVs
        _marker_rows = []
        _csv_sources = [
            ("COAD (ResNet-50)", COAD_DIR / "edge_aware_transformer_gene_evaluations.csv"),
            ("LUAD Frozen (Phikon)", MT_DIR / "luad_frozen_phikon" / "edge_aware_transformer_gene_evaluations.csv"),
            ("LUAD FFPE (Phikon)", MT_DIR / "luad_ffpe_phikon" / "edge_aware_transformer_gene_evaluations.csv"),
            ("BRCA Frozen (Phikon)", MT_DIR / "brca_frozen_phikon" / "edge_aware_transformer_gene_evaluations.csv"),
            ("BRCA FFPE (Phikon)", MT_DIR / "brca_ffpe_phikon" / "edge_aware_transformer_gene_evaluations.csv"),
        ]
        for _src_lbl, _csv_p in _csv_sources:
            _cdf = safe_csv(_csv_p)
            if _cdf.empty or "gene_name" not in _cdf.columns:
                continue
            for _g in ("CD68", "CD163", "CD8A"):
                _m = _cdf[_cdf["gene_name"].astype(str).str.upper() == _g]
                if not _m.empty:
                    _marker_rows.append({"Cohort": _src_lbl, "Gene": _g, "Pearson r": round(float(_m.iloc[0]["pearson_r"]), 4)})

        _items_b = [
            mo.md(
                "## 3. Biological Domains A–E + Checkpoint Across Tissues\n"
                "Immune infiltration (`A`), Tumor Proliferation (`B`), Desmoplastic Stroma (`C`), Angiogenesis (`D`), Apoptosis (`E`), and Immune Checkpoints (`Checkpoint`) evaluated with 6-domain BH-FDR `composite_q_value`."
            ),
            mo.callout(
                mo.md(
                    "**Why `CD68` drops out in COAD (`r = -0.0112`) and LUAD Frozen (`r = -0.0130`):** "
                    "In unstranded STAR RNA-seq counting (`tpm_unstranded`), `CD68` physically overlaps with the neighboring `MPDU1` gene on chromosome 17p13.1. "
                    "Ambiguous read overlap compresses variance in several cohorts, whereas clean immune/macrophage markers like `CD163` and `CD8A` retain strong predictability."
                ),
                kind="info",
            ),
            _fig_bio,
            mo.ui.table(_bdf, pagination=False),
        ]

        if _marker_rows:
            _mk_df = pd.DataFrame(_marker_rows)
            _fig_cd68 = go.Figure()
            for _g, _clr in [("CD68", "#ADB5BD"), ("CD163", "#2A9D8F"), ("CD8A", "#E63946")]:
                _sub = _mk_df[_mk_df["Gene"] == _g]
                _fig_cd68.add_trace(go.Bar(name=_g, x=_sub["Cohort"], y=_sub["Pearson r"], marker_color=_clr))
            _fig_cd68.update_layout(
                barmode="group",
                title="Why CD68 Drops Out vs Clean Immune Markers (CD163, CD8A) Across Cohorts",
                yaxis_title="Test Pearson r",
                template="plotly_white",
                height=350,
            )
            _items_b.append(_fig_cd68)

        if not HALLMARK_DF.empty:
            _items_b.append(
                mo.callout(
                    mo.md(
                        "**Curated Hallmark Subset Note:** COAD `hallmark_enrichment.csv` (`gene_set_source = curated_hallmark_subset`) "
                        "uses compact 6–8 gene literature marker subsets evaluated via one-sided Mann-Whitney U z-scores against the 1,000-gene background."
                    ),
                    kind="neutral",
                )
            )

        bio_mt_view = mo.vstack(_items_b)

    bio_mt_view
    return (bio_mt_view,)


if __name__ == "__main__":
    app.run()
