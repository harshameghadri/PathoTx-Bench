#!/usr/bin/env python3
"""
PathoTx-Bench EDA 02: Model Zoo, 45/100/200 Epoch Overfitting Curves, Phikon Gains & Gene Search.

Author: Sri Harsha Meghadri
Fresh-clone safe: reads tracked JSON/CSV receipts under results/full_cohort_v3/,
results/epoch_ablation_v3/, and results/phikon_vs_resnet50_benchmark_v2/.

Run:
    marimo run notebooks/eda/02_model_zoo_and_epoch_ablation_eda.py
    marimo edit notebooks/eda/02_model_zoo_and_epoch_ablation_eda.py
"""

import marimo

__generated_with = "0.24.0"
app = marimo.App(width="full", app_title="PathoTx-Bench EDA 02: Model Zoo & Epoch Ablation")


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

    return Path, go, json, make_subplots, mo, np, os, pd, px


@app.cell
def _(Path, json, np, os, pd):
    def _resolve_roots():
        env_val = os.environ.get("PATHOTX_RESULTS_ROOT", "").strip()
        if env_val:
            cand = Path(env_val).expanduser().resolve()
            if (cand / "results").is_dir():
                return cand, cand / "results"
            if (cand / "full_cohort_v3").is_dir() or cand.name == "results":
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

    PROJECT_ROOT, RESULTS_ROOT = _resolve_roots()
    _coad_v4 = RESULTS_ROOT / "full_cohort_v4_20x"
    COAD_DIR = _coad_v4 if (_coad_v4 / "final_benchmark_report.json").is_file() else (RESULTS_ROOT / "full_cohort_v3")
    EPOCH_DIR = RESULTS_ROOT / "epoch_ablation_v3"
    PHIKON_DIR = RESULTS_ROOT / "phikon_vs_resnet50_benchmark_v2"

    MODEL_META = {
        "edge_aware_transformer": {"label": "Edge-Aware Spatial Transformer", "family": "Deep Spatial Transformer", "color": "#D90429"},
        "cross_modal_transformer": {"label": "Cross-Modal Transformer", "family": "Deep Transformer", "color": "#E63946"},
        "m2ost_transformer": {"label": "M2OST Spatial Transformer", "family": "Deep Transformer", "color": "#F4A261"},
        "gated_attention_mil": {"label": "Gated Attention MIL", "family": "Deep MIL", "color": "#9B5DE5"},
        "foundation_lora_adapter": {"label": "LoRA Foundation Adapter", "family": "Deep PEFT", "color": "#F15BB5"},
        "lora_foundation_adapter": {"label": "LoRA Foundation Adapter", "family": "Deep PEFT", "color": "#F15BB5"},
        "patch_gcn_network": {"label": "Patch-GCN Network", "family": "Deep Spatial Graph", "color": "#F77F00"},
        "ridge_cv_tuned": {"label": "Tuned RidgeCV (25-Alpha GCV)", "family": "Linear Baseline", "color": "#1D3557"},
        "elastic_net_regression": {"label": "ElasticNet (alpha=0.1)", "family": "Linear Baseline", "color": "#2A9D8F"},
        "elastic_net_tuned": {"label": "Tuned ElasticNet (Val Grid)", "family": "Linear Baseline", "color": "#219EBC"},
        "random_forest": {"label": "Random Forest Regressor", "family": "Tree Baseline", "color": "#457B9D"},
        "ridge_strong_regression": {"label": "Strong Ridge (alpha=10.0)", "family": "Linear Baseline", "color": "#495057"},
        "ridge_regression": {"label": "Ridge (alpha=1.0)", "family": "Linear Baseline", "color": "#6C757D"},
        "mean_predictor": {"label": "Mean Predictor Baseline", "family": "Baseline", "color": "#ADB5BD"},
    }

    BENCHMARK_REPORT = _safe_json(COAD_DIR / "final_benchmark_report.json")
    EPOCH_SUMMARY = _safe_json(EPOCH_DIR / "epoch_ablation_summary.json")
    EPOCH_CURVES_DF = _safe_csv(EPOCH_DIR / "epoch_curves.csv")
    PHIKON_COMPARISON = _safe_json(PHIKON_DIR / "comparison_report.json")

    EVAL_DFS = {}
    ZOO_ROWS = []
    _keys = []
    for _sec in ("deep_architectures", "linear_baselines"):
        for _mk in BENCHMARK_REPORT.get(_sec, {}).keys():
            if _mk not in _keys:
                _keys.append(_mk)
    if COAD_DIR.is_dir():
        for _p in sorted(COAD_DIR.glob("*_gene_evaluations.csv")):
            _mk = _p.name[: -len("_gene_evaluations.csv")]
            if _mk not in _keys:
                _keys.append(_mk)

    for _mk in _keys:
        _df = _safe_csv(COAD_DIR / f"{_mk}_gene_evaluations.csv")
        if _df.empty or "pearson_r" not in _df.columns:
            continue
        _meta = MODEL_META.get(_mk, {"label": _mk.replace("_", " ").title(), "family": "Other", "color": "#264653"})
        _sig = int(_df["significant_fdr"].astype(bool).sum()) if "significant_fdr" in _df.columns else int((_df["spearman_q"] < 0.05).sum()) if "spearman_q" in _df.columns else 0
        _rep = BENCHMARK_REPORT.get("deep_architectures", {}).get(_mk) or BENCHMARK_REPORT.get("linear_baselines", {}).get(_mk) or {}
        EVAL_DFS[_mk] = _df
        ZOO_ROWS.append({
            "key": _mk,
            "Model": _meta["label"],
            "Family": _meta["family"],
            "Color": _meta["color"],
            "Median r": float(_df["pearson_r"].median()),
            "Mean r": float(_df["pearson_r"].mean()),
            "Median rho": float(_df["spearman_rho"].median()) if "spearman_rho" in _df.columns else 0.0,
            "Mean MSE": float(_df["mse"].mean()) if "mse" in _df.columns else float(_rep.get("mean_mse", 0.0)),
            "FDR q<0.05": _sig,
            "Genes": int(len(_df)),
            "Train (s)": float(_rep.get("training_seconds", 0.0)),
        })
    ZOO_DF = pd.DataFrame(ZOO_ROWS).sort_values("Median r", ascending=False) if ZOO_ROWS else pd.DataFrame()

    HAS_TEST_NPZ = (COAD_DIR / "test_predictions.npz").is_file()
    NPZ_BUNDLE = {}
    if HAS_TEST_NPZ:
        try:
            with np.load(COAD_DIR / "test_predictions.npz", allow_pickle=True) as _npz:
                NPZ_BUNDLE["patients"] = _npz["patients"].astype(str).tolist() if "patients" in _npz.files else []
                NPZ_BUNDLE["gene_names"] = _npz["gene_names"].astype(str).tolist() if "gene_names" in _npz.files else []
                NPZ_BUNDLE["targets"] = np.asarray(_npz["targets"], dtype=float) if "targets" in _npz.files else np.empty((0, 0))
                NPZ_BUNDLE["preds"] = {k[:-6]: np.asarray(_npz[k], dtype=float) for k in _npz.files if k.endswith("_preds")}
        except OSError:
            NPZ_BUNDLE = {}

    safe_csv = _safe_csv
    return (
        BENCHMARK_REPORT,
        COAD_DIR,
        EPOCH_CURVES_DF,
        EPOCH_SUMMARY,
        EVAL_DFS,
        HAS_TEST_NPZ,
        MODEL_META,
        NPZ_BUNDLE,
        PHIKON_COMPARISON,
        PHIKON_DIR,
        ZOO_DF,
        safe_csv,
    )


@app.cell
def _(EPOCH_SUMMARY, PHIKON_COMPARISON, ZOO_DF, mo):
    _top_deep = ZOO_DF[ZOO_DF["Family"].str.startswith("Deep")].iloc[0] if (not ZOO_DF.empty and ZOO_DF["Family"].str.startswith("Deep").any()) else None
    _top_lin = ZOO_DF[ZOO_DF["Family"] == "Linear Baseline"].iloc[0] if (not ZOO_DF.empty and (ZOO_DF["Family"] == "Linear Baseline").any()) else None
    _ph_delta = PHIKON_COMPARISON.get("head_to_head_delta_phikon_minus_resnet50", {}).get("gated_attention_mil", {}).get("delta_median_pearson_r")

    eda2_header = mo.vstack([
        mo.md(
            "# PathoTx-Bench EDA 02: Model Zoo, Overfitting Curves & Foundation Gains\n"
            "*Author: **Sri Harsha Meghadri** — Comparing linear baselines against deep spatial MIL/Transformers, "
            "diagnosing overfitting across 45/100/200-epoch training budgets, and quantifying paired gene gains from pathology self-supervised pretraining (Phikon vs ResNet-50).*"
        ),
        mo.hstack(
            [
                mo.stat(value=f"{_top_deep['Median r']:.4f}" if _top_deep is not None else "N/A", label="Top Deep Model (COAD)", caption=_top_deep["Model"] if _top_deep is not None else "Unavailable"),
                mo.stat(value=f"{_top_lin['Median r']:.4f}" if _top_lin is not None else "N/A", label="Best Fair Linear Baseline", caption=_top_lin["Model"] if _top_lin is not None else "Unavailable"),
                mo.stat(value=str(EPOCH_SUMMARY.get("budgets", [45, 100, 200])), label="Epoch Budgets Ablated", caption="Validation early stop vs final epoch"),
                mo.stat(value=f"{_ph_delta:+.4f}" if _ph_delta is not None else "N/A", label="Phikon MIL Gain vs ResNet-50", caption="120-patient coordinate-parity pilot"),
            ],
            justify="space-between",
        ),
    ])
    eda2_header
    return (eda2_header,)


@app.cell
def _(EVAL_DFS, MODEL_META, ZOO_DF, go, mo, px):
    if ZOO_DF.empty:
        zoo_view = mo.callout(
            mo.md("No TCGA-COAD model evaluation CSVs were found under `results/full_cohort_v3/`."),
            kind="warn",
        )
    else:
        _bar = px.bar(
            ZOO_DF,
            x="Model",
            y="Median r",
            color="Family",
            text=ZOO_DF["Median r"].map(lambda x: f"{x:.3f}"),
            title="13-Model Architecture Ranking: Linear Baselines vs Deep MIL, Transformers & Spatial Graphs",
            template="plotly_white",
            height=410,
        )
        _bar.add_hline(y=0.25, line_dash="dash", line_color="#D90429", annotation_text="KPI Target (r = 0.25)")
        _bar.update_layout(xaxis_tickangle=-25, margin=dict(l=40, r=40, t=55, b=95))

        _hist = go.Figure()
        for _mk in ["edge_aware_transformer", "cross_modal_transformer", "gated_attention_mil", "ridge_cv_tuned", "ridge_strong_regression"]:
            if _mk not in EVAL_DFS:
                continue
            _vals = EVAL_DFS[_mk]["pearson_r"].dropna().values
            _meta = MODEL_META.get(_mk, {"label": _mk, "color": "#264653"})
            _hist.add_trace(
                go.Histogram(
                    x=_vals,
                    name=f"{_meta['label']} ({_vals.mean():.3f} mean)",
                    opacity=0.45,
                    marker_color=_meta["color"],
                    histnorm="probability density",
                    xbins=dict(start=-0.5, end=0.9, size=0.04),
                )
            )
        _hist.add_vline(x=0.25, line_dash="dash", line_color="#D90429")
        _hist.update_layout(
            barmode="overlay",
            title="Per-Gene Pearson r Density: Deep Spatial Models vs Fair RidgeCV",
            xaxis_title="Gene Pearson r (n = 70 test patients)",
            yaxis_title="Density",
            template="plotly_white",
            height=380,
        )

        _show_df = ZOO_DF[["Model", "Family", "Median r", "Mean r", "Median rho", "Mean MSE", "FDR q<0.05", "Genes", "Train (s)"]].copy()
        for _c in ("Median r", "Mean r", "Median rho", "Mean MSE"):
            _show_df[_c] = _show_df[_c].round(4)
        _show_df["Train (s)"] = _show_df["Train (s)"].round(1)

        zoo_view = mo.vstack([
            mo.md(
                "## 1. Linear Baselines vs Deep MIL, Transformers & Spatial Graphs\n"
                "Cross-validating Ridge regularization (`Tuned RidgeCV`, median selected `alpha = 3,162`) raises linear accuracy from `0.2576` to `0.3186`, "
                "creating an honest benchmark. Every deep model still outperforms `RidgeCV`, led by `Edge-Aware Spatial Transformer` (`0.3824`, `780 / 1,000` FDR-significant genes)."
            ),
            _bar,
            _hist,
            mo.ui.table(_show_df, pagination=False),
        ])

    zoo_view
    return (zoo_view,)


@app.cell
def _(EPOCH_CURVES_DF, EPOCH_SUMMARY, mo):
    _ep_models = EPOCH_SUMMARY.get("models", sorted(EPOCH_CURVES_DF["model"].unique().tolist()) if not EPOCH_CURVES_DF.empty else ["edge_aware_transformer"])
    _ep_budgets = [str(b) for b in EPOCH_SUMMARY.get("budgets", [45, 100, 200])]
    ep_model_selector = mo.ui.dropdown(options=_ep_models or ["edge_aware_transformer"], value=_ep_models[0] if _ep_models else "edge_aware_transformer", label="Inspect Architecture:")
    ep_budget_selector = mo.ui.dropdown(options=_ep_budgets or ["200"], value=_ep_budgets[-1] if _ep_budgets else "200", label="Training Budget (Epochs):")
    return ep_budget_selector, ep_model_selector


@app.cell
def _(
    EPOCH_CURVES_DF,
    EPOCH_SUMMARY,
    MODEL_META,
    ep_budget_selector,
    ep_model_selector,
    go,
    make_subplots,
    mo,
    pd,
):
    if EPOCH_CURVES_DF.empty or not EPOCH_SUMMARY:
        epoch_view = mo.callout(
            mo.md("Epoch ablation files (`results/epoch_ablation_v3/epoch_curves.csv`, `epoch_ablation_summary.json`) were not found."),
            kind="warn",
        )
    else:
        _sel_m = ep_model_selector.value
        _sel_b = int(ep_budget_selector.value) if str(ep_budget_selector.value).isdigit() else 200
        _runs = EPOCH_SUMMARY.get("runs", {})

        # Curve across 45 / 100 / 200 for the chosen model
        _mdf_all = EPOCH_CURVES_DF[EPOCH_CURVES_DF["model"] == _sel_m].copy()
        _fig_ep = make_subplots(
            rows=1,
            cols=2,
            subplot_titles=(f"{_sel_m}: Train vs Validation Loss", f"{_sel_m}: Validation Median r & Test Checkpoints"),
        )
        _budget_colors = {45: "#2A9D8F", 100: "#F4A261", 200: "#D90429"}
        for _b in sorted(_mdf_all["epoch_budget"].unique()):
            _sub = _mdf_all[_mdf_all["epoch_budget"] == _b].sort_values("epoch")
            _clr = _budget_colors.get(int(_b), "#1D3557")
            _fig_ep.add_trace(
                go.Scatter(x=_sub["epoch"], y=_sub["train_loss"], mode="lines", name=f"{_b}ep Train Loss", line=dict(color=_clr, dash="dot")),
                row=1,
                col=1,
            )
            _fig_ep.add_trace(
                go.Scatter(x=_sub["epoch"], y=_sub["val_loss"], mode="lines", name=f"{_b}ep Val Loss", line=dict(color=_clr)),
                row=1,
                col=1,
            )
            _fig_ep.add_trace(
                go.Scatter(x=_sub["epoch"], y=_sub["val_median_r"], mode="lines", name=f"{_b}ep Val r", line=dict(color=_clr), showlegend=False),
                row=1,
                col=2,
            )
            _rkey = f"{_sel_m}_ep{int(_b)}"
            if _rkey in _runs:
                _rv = _runs[_rkey]
                _fig_ep.add_trace(
                    go.Scatter(
                        x=[int(_rv["best_epoch"]), int(_b)],
                        y=[float(_rv["best_ckpt_test_median_r"]), float(_rv["final_epoch_test_median_r"])],
                        mode="markers",
                        marker=dict(size=10, color=_clr, symbol=["star", "x"]),
                        name=f"{_b}ep Test (Best vs Final)",
                        text=[
                            f"{_b}ep Best-Ckpt Test r={_rv['best_ckpt_test_median_r']:.4f} (ep {_rv['best_epoch']})",
                            f"{_b}ep Final-Epoch Test r={_rv['final_epoch_test_median_r']:.4f} (ep {_b})",
                        ],
                        hoverinfo="text",
                    ),
                    row=1,
                    col=2,
                )
        _fig_ep.update_xaxes(title_text="Epoch", row=1, col=1)
        _fig_ep.update_xaxes(title_text="Epoch", row=1, col=2)
        _fig_ep.update_yaxes(title_text="Loss", row=1, col=1)
        _fig_ep.update_yaxes(title_text="Correlation (r)", row=1, col=2)
        _fig_ep.update_layout(template="plotly_white", height=430, legend=dict(orientation="h", y=-0.2))

        # Summary across all 6 deep models for selected budget
        _comp_rows = []
        for _rk, _rv in _runs.items():
            if int(_rv["epoch_budget"]) != _sel_b:
                continue
            _comp_rows.append({
                "Model": MODEL_META.get(_rv["model"], {}).get("label", _rv["model"]),
                "Best Epoch": int(_rv["best_epoch"]),
                "Best Val r": round(float(_rv["best_val_median_r"]), 4),
                "Final Val r": round(float(_rv["final_val_median_r"]), 4),
                "Best-Ckpt Test r": round(float(_rv["best_ckpt_test_median_r"]), 4),
                "Final-Epoch Test r": round(float(_rv["final_epoch_test_median_r"]), 4),
                "Overfitting Gap": round(float(_rv["best_ckpt_test_median_r"]) - float(_rv["final_epoch_test_median_r"]), 4),
            })
        _cdf = pd.DataFrame(_comp_rows).sort_values("Best-Ckpt Test r", ascending=False)
        _bar_cmp = go.Figure()
        _bar_cmp.add_trace(go.Bar(name="Best-Ckpt Test r (Validation Early Stop)", x=_cdf["Model"], y=_cdf["Best-Ckpt Test r"], marker_color="#2A9D8F"))
        _bar_cmp.add_trace(go.Bar(name=f"Final-Epoch Test r ({_sel_b} Epochs)", x=_cdf["Model"], y=_cdf["Final-Epoch Test r"], marker_color="#E63946"))
        _bar_cmp.update_layout(
            barmode="group",
            title=f"Early Stopping vs Final-Epoch Generalization Across All 6 Deep Models ({_sel_b} Epochs)",
            yaxis_title="Held-Out Test Median Pearson r",
            template="plotly_white",
            height=380,
        )

        epoch_view = mo.vstack([
            mo.md(
                "## 2. `45 / 100 / 200`-Epoch Overfitting Curves (`train_loss` vs `val_median_r` vs `test_median_r`)\n"
                "Dotted lines show training loss steadily dropping near zero (`0.02–0.24`), whereas validation correlation (solid lines) peaks early "
                "and then declines. Stars (`★`) mark the early-stopped test accuracy and crosses (`✕`) mark uncapped final-epoch test accuracy."
            ),
            mo.hstack([ep_model_selector, ep_budget_selector], justify="start", gap=2),
            _fig_ep,
            _bar_cmp,
            mo.ui.table(_cdf, pagination=False),
        ])

    epoch_view
    return (epoch_view,)


@app.cell
def _(PHIKON_COMPARISON, mo):
    _ph_m = list(PHIKON_COMPARISON.get("backbones", {}).get("phikon", {}).get("models", {}).keys())
    ph_model_selector = mo.ui.dropdown(
        options=_ph_m or ["gated_attention_mil"],
        value="gated_attention_mil" if "gated_attention_mil" in _ph_m else (_ph_m[0] if _ph_m else "gated_attention_mil"),
        label="Phikon Paired Scatter Model:",
    )
    return (ph_model_selector,)


@app.cell
def _(PHIKON_COMPARISON, PHIKON_DIR, go, mo, pd, ph_model_selector, px, safe_csv):
    if not PHIKON_COMPARISON:
        phikon_view = mo.callout(
            mo.md("Phikon vs ResNet-50 benchmark (`results/phikon_vs_resnet50_benchmark_v2/comparison_report.json`) was not found."),
            kind="warn",
        )
    else:
        _deltas = PHIKON_COMPARISON.get("head_to_head_delta_phikon_minus_resnet50", {})
        _ph_models = PHIKON_COMPARISON.get("backbones", {}).get("phikon", {}).get("models", {})
        _rn_models = PHIKON_COMPARISON.get("backbones", {}).get("resnet50", {}).get("models", {})
        _rows = []
        for _mk in _ph_models:
            _pm, _rm, _dm = _ph_models[_mk], _rn_models.get(_mk, {}), _deltas.get(_mk, {})
            _rows.append({
                "Model": _mk,
                "Phikon (768D) Med r": round(float(_pm.get("median_pearson_r", 0.0)), 4),
                "ResNet-50 (2048D) Med r": round(float(_rm.get("median_pearson_r", 0.0)), 4),
                "Delta Med r": round(float(_dm.get("delta_median_pearson_r", 0.0)), 4),
                "% Genes Improved": round(float(_dm.get("pct_genes_phikon_higher_r", 0.0)), 1),
                "Wilcoxon p": f"{float(_dm.get('wilcoxon_p_value', 1.0)):.2e}",
            })
        _pdf = pd.DataFrame(_rows)

        _items_p = [
            mo.md(
                "## 3. Owkin Phikon (768D) vs ResNet-50 (2048D) Paired Gene Gains\n"
                "Evaluating both feature extractors on the exact same `23,037` patches across `120` Primary Tumor patients (`84/18/18` split)."
            ),
        ]
        if PHIKON_COMPARISON.get("ssl_pretraining_overlap_caveat"):
            _items_p.append(
                mo.callout(mo.md(f"**SSL Overlap Caveat:** {PHIKON_COMPARISON['ssl_pretraining_overlap_caveat']}"), kind="info")
            )
        _items_p.extend([ph_model_selector, mo.ui.table(_pdf, pagination=False)])

        _sel_pm = ph_model_selector.value
        _ph_df = safe_csv(PHIKON_DIR / f"phikon_{_sel_pm}_gene_evaluations.csv")
        _rn_df = safe_csv(PHIKON_DIR / f"resnet50_{_sel_pm}_gene_evaluations.csv")
        if not _ph_df.empty and not _rn_df.empty:
            _m = _ph_df[["gene", "gene_name", "pearson_r"]].merge(_rn_df[["gene", "pearson_r"]], on="gene", suffixes=("_phikon", "_resnet50"))
            _m["delta"] = _m["pearson_r_phikon"] - _m["pearson_r_resnet50"]
            _m["Phikon Higher"] = _m["delta"] > 0

            _sc = px.scatter(
                _m,
                x="pearson_r_resnet50",
                y="pearson_r_phikon",
                color="Phikon Higher",
                hover_data=["gene_name", "delta"],
                title=f"Paired Per-Gene Scatter ({_sel_pm}): {100.0 * _m['Phikon Higher'].mean():.1f}% Genes Higher with Phikon",
                color_discrete_map={True: "#F15BB5", False: "#457B9D"},
                template="plotly_white",
                height=380,
            )
            _sc.add_shape(type="line", x0=-0.5, y0=-0.5, x1=0.9, y1=0.9, line=dict(color="#1D3557", dash="dash"))

            _dhist = go.Figure(go.Histogram(x=_m["delta"], nbinsx=40, marker_color="#F15BB5"))
            _dhist.add_vline(x=0.0, line_dash="dash", line_color="#1D3557")
            _dhist.update_layout(
                title=f"Distribution of Per-Gene Gains (Delta r = Phikon - ResNet-50, median={_m['delta'].median():+.4f})",
                xaxis_title="Delta Pearson r",
                yaxis_title="Genes",
                template="plotly_white",
                height=380,
            )
            _items_p.append(mo.hstack([_sc, _dhist], widths="equal"))

        phikon_view = mo.vstack(_items_p)

    phikon_view
    return (phikon_view,)


@app.cell
def _(EVAL_DFS, mo):
    _m_opts = list(EVAL_DFS.keys())
    search_model_selector = mo.ui.dropdown(
        options=_m_opts or ["edge_aware_transformer"],
        value="edge_aware_transformer" if "edge_aware_transformer" in _m_opts else (_m_opts[0] if _m_opts else "edge_aware_transformer"),
        label="Model:",
    )
    gene_query = mo.ui.text(value="", placeholder="Symbol or ENSG (e.g. CD8A, COL1A1, TNS1)", label="Search Gene:")
    min_r_slider = mo.ui.slider(start=-0.3, stop=0.75, step=0.05, value=0.0, label="Min Pearson r:")
    return gene_query, min_r_slider, search_model_selector


@app.cell
def _(EVAL_DFS, HAS_TEST_NPZ, NPZ_BUNDLE, gene_query, go, min_r_slider, mo, pd, search_model_selector):
    _mk = search_model_selector.value
    _df = EVAL_DFS.get(_mk, pd.DataFrame())
    if _df.empty:
        gene_table_view = mo.callout(mo.md(f"Gene evaluation table for `{_mk}` was not found."), kind="warn")
    else:
        _q = gene_query.value.strip().upper()
        _min_r = float(min_r_slider.value)
        _sub = _df[_df["pearson_r"] >= _min_r].copy()
        if _q:
            _nm = _sub["gene_name"].astype(str).str.upper().str.contains(_q, regex=False) if "gene_name" in _sub.columns else False
            _id = _sub["gene"].astype(str).str.upper().str.contains(_q, regex=False)
            _sub = _sub[_nm | _id]

        _show = pd.DataFrame({
            "Gene": _sub["gene_name"] if "gene_name" in _sub.columns else _sub["gene"],
            "Ensembl ID": _sub["gene"],
            "Pearson r": _sub["pearson_r"].round(4),
            "Spearman rho": _sub["spearman_rho"].round(4) if "spearman_rho" in _sub.columns else 0.0,
            "Spearman q": _sub["spearman_q"].map(lambda x: f"{float(x):.2e}") if "spearman_q" in _sub.columns else "N/A",
            "MSE": _sub["mse"].round(4) if "mse" in _sub.columns else 0.0,
            "FDR<0.05": _sub["significant_fdr"].map(lambda b: "Yes" if bool(b) else "No") if "significant_fdr" in _sub.columns else "N/A",
        }).sort_values("Pearson r", ascending=False)

        _items_g = [
            mo.md(f"## 4. Interactive 1,000-Gene Search Explorer (`{_mk}` — {len(_show)} matching genes)"),
            mo.hstack([search_model_selector, gene_query, min_r_slider], justify="start", gap=2),
            mo.ui.table(_show.head(250), pagination=True),
        ]

        if HAS_TEST_NPZ and NPZ_BUNDLE.get("preds") and _mk in NPZ_BUNDLE["preds"] and not _show.empty:
            _top_sym = str(_show.iloc[0]["Gene"])
            _g_names = NPZ_BUNDLE.get("gene_names", [])
            _g_idx = next((i for i, s in enumerate(_g_names) if str(s).upper() == _top_sym.upper()), None)
            if _g_idx is not None:
                _yt = NPZ_BUNDLE["targets"][:, _g_idx]
                _yp = NPZ_BUNDLE["preds"][_mk][:, _g_idx]
                _sc_top = go.Figure(go.Scatter(x=_yt, y=_yp, mode="markers", text=NPZ_BUNDLE.get("patients", []), marker=dict(size=8, color="#D90429")))
                _sc_top.update_layout(title=f"Top Matched Gene Patient Scatter: {_top_sym} ({_mk})", xaxis_title="Observed", yaxis_title="Predicted", template="plotly_white", height=340)
                _items_g.append(_sc_top)
        else:
            _items_g.append(
                mo.callout(
                    mo.md(
                        "**Fresh-clone notice:** Patient-level prediction arrays (`test_predictions.npz`) are gitignored. "
                        "Full per-gene search, correlation, error, and FDR metrics above remain 100% functional from tracked CSV receipts."
                    ),
                    kind="info",
                )
            )

        gene_table_view = mo.vstack(_items_g)

    gene_table_view
    return (gene_table_view,)


if __name__ == "__main__":
    app.run()
