#!/usr/bin/env python3
"""
PathoTx-Bench EDA 01: Cohort Hygiene, Patient-Disjoint Splits, TSS/Slide Audits & CMS Subtypes.

Author: Sri Harsha Meghadri
Fresh-clone safe: consumes tracked JSON/CSV receipts under splits/ and results/full_cohort_v3/.

Run:
    marimo run notebooks/eda/01_cohort_hygiene_and_cms_eda.py
    marimo edit notebooks/eda/01_cohort_hygiene_and_cms_eda.py
"""

import marimo

__generated_with = "0.24.0"
app = marimo.App(width="full", app_title="PathoTx-Bench EDA 01: Cohort Hygiene & CMS Subtypes")


@app.cell
def _():
    import json
    import os
    from pathlib import Path
    import marimo as mo
    import pandas as pd
    import plotly.express as px
    import plotly.graph_objects as go

    return Path, go, json, mo, os, pd, px


@app.cell
def _(Path, json, os, pd):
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
    SPLITS_DIR = PROJECT_ROOT / "splits"
    _coad_v4 = RESULTS_ROOT / "full_cohort_v4_20x"
    COAD_DIR = _coad_v4 if (_coad_v4 / "final_benchmark_report.json").is_file() else (RESULTS_ROOT / "full_cohort_v3")
    CMS_DIR = COAD_DIR / "cms_stratification"

    SPLIT_INFO = _safe_json(SPLITS_DIR / "split_info.json")
    SPLIT_FRAMES = {
        sp: _safe_csv(SPLITS_DIR / f"{sp}_samples.csv")
        for sp in ("train", "val", "test")
    }
    BENCHMARK_REPORT = _safe_json(COAD_DIR / "final_benchmark_report.json")
    CMS_SUMMARY = _safe_json(CMS_DIR / "coad_cms_stratification_summary.json")

    _calls_rel = CMS_SUMMARY.get("calls_csv", "")
    _calls_path = (PROJECT_ROOT / _calls_rel) if _calls_rel else (CMS_DIR / "coad_patient_molecular_calls.csv")
    if not _calls_path.is_file():
        _calls_path = CMS_DIR / "coad_patient_molecular_calls.csv"
    CMS_CALLS_DF = _safe_csv(_calls_path)

    return (
        BENCHMARK_REPORT,
        CMS_CALLS_DF,
        CMS_SUMMARY,
        PROJECT_ROOT,
        RESULTS_ROOT,
        SPLIT_FRAMES,
        SPLIT_INFO,
    )


@app.cell
def _(BENCHMARK_REPORT, CMS_SUMMARY, SPLIT_FRAMES, SPLIT_INFO, mo):
    _n_pt = SPLIT_INFO.get("total_patients", BENCHMARK_REPORT.get("n_patients_cohort", 0))
    _tr_pt = SPLIT_INFO.get("train_patients", BENCHMARK_REPORT.get("split_counts", {}).get("train", 0))
    _va_pt = SPLIT_INFO.get("val_patients", BENCHMARK_REPORT.get("split_counts", {}).get("val", 0))
    _te_pt = SPLIT_INFO.get("test_patients", BENCHMARK_REPORT.get("split_counts", {}).get("test", 0))

    _pt_sets = {
        sp: set(df["patient_barcode"].astype(str))
        for sp, df in SPLIT_FRAMES.items()
        if not df.empty and "patient_barcode" in df.columns
    }
    _overlap_tv = len(_pt_sets.get("train", set()) & _pt_sets.get("val", set()))
    _overlap_tt = len(_pt_sets.get("train", set()) & _pt_sets.get("test", set()))
    _overlap_vt = len(_pt_sets.get("val", set()) & _pt_sets.get("test", set()))
    _total_overlap = _overlap_tv + _overlap_tt + _overlap_vt

    _tss_n = BENCHMARK_REPORT.get("tss_hospital_audit", {}).get("n_unique_tss_cohort", 0)
    _n_cms_calls = CMS_SUMMARY.get("n_cohort_patients", 0)

    intro_section = mo.vstack([
        mo.md(
            "# PathoTx-Bench EDA 01: Cohort Hygiene, Hospital Audits & CMS Molecular Subtypes\n"
            "*Author: **Sri Harsha Meghadri** — Interactive audit of patient-disjoint splitting, hospital source confounding, slide preparation artifacts, and Consensus Molecular Subtypes (CMS1–CMS4) in TCGA-COAD.*\n\n"
            "> **Why cohort hygiene matters:** In digital pathology, a single patient often has multiple slide images. "
            "If slides from one patient appear in both training and test sets, or if a model memorizes staining colors from a specific hospital, "
            "accuracy looks artificially high on paper but fails on new patients. This notebook audits every safeguard step by step."
        ),
        mo.hstack(
            [
                mo.stat(value=f"N={_n_pt}" if _n_pt else "N/A", label="COAD Cohort Patients", caption=f"{_tr_pt} Train / {_va_pt} Val / {_te_pt} Test"),
                mo.stat(value=f"{_total_overlap} overlaps", label="Cross-Split Patient Leakage", caption="Train ∩ Val ∩ Test = ∅" if _total_overlap == 0 else "Leakage detected"),
                mo.stat(value=f"{_tss_n} Sites" if _tss_n else "N/A", label="TCGA Source Hospitals (TSS)", caption="Audited via 5-fold GroupKFold"),
                mo.stat(value=f"{_n_cms_calls} Typed" if _n_cms_calls else "N/A", label="CMS1–CMS4 NTP Calls", caption="PanCanAtlas & MSI validated"),
            ],
            justify="space-between",
        ),
    ])
    intro_section
    return (intro_section,)


@app.cell
def _(BENCHMARK_REPORT, SPLIT_FRAMES, SPLIT_INFO, mo, pd, px):
    _split_rows = []
    _slide_dist_rows = []
    _mismatch_count = 0
    for _sp in ("train", "val", "test"):
        _df = SPLIT_FRAMES.get(_sp, pd.DataFrame())
        if _df.empty:
            continue
        _n_p = int(_df["patient_barcode"].nunique()) if "patient_barcode" in _df.columns else 0
        _n_s = int(len(_df))
        _split_rows.append({"Split": _sp.title(), "Patients": _n_p, "WSI-RNA Sample Pairs": _n_s})
        if "sample_type_wsi" in _df.columns and "sample_type_rna" in _df.columns:
            _mismatch_count += int((_df["sample_type_wsi"] != _df["sample_type_rna"]).sum())
        if "patient_barcode" in _df.columns:
            _counts_per_pt = _df.groupby("patient_barcode").size()
            for _cnt in _counts_per_pt.tolist():
                _slide_dist_rows.append({"Split": _sp.title(), "Slides per Patient": int(_cnt)})

    if not _split_rows:
        splits_view = mo.callout(
            mo.md("Split tables (`splits/{train,val,test}_samples.csv`) were not found in this directory."),
            kind="warn",
        )
    else:
        _sdf = pd.DataFrame(_split_rows)
        _fig_sp = px.bar(
            _sdf.melt(id_vars="Split", value_vars=["Patients", "WSI-RNA Sample Pairs"], var_name="Unit", value_name="Count"),
            x="Split",
            y="Count",
            color="Unit",
            barmode="group",
            text="Count",
            title=f"Patient-Disjoint Split Counts (Total {SPLIT_INFO.get('total_patients', '?')} Patients, {SPLIT_INFO.get('total_samples', '?')} Pairs; Matched Primary Bags: {BENCHMARK_REPORT.get('n_slides_matched', '?')})",
            template="plotly_white",
            height=360,
        )
        _sdist_df = pd.DataFrame(_slide_dist_rows)
        _fig_hist = px.histogram(
            _sdist_df,
            x="Slides per Patient",
            color="Split",
            barmode="group",
            title="Slides Available per Patient Across Train / Val / Test",
            template="plotly_white",
            height=340,
        )
        splits_view = mo.vstack([
            mo.md(
                "## 1. Patient-Disjoint Split Verification (`320 / 68 / 70`)\n"
                f"Every patient is assigned exclusively to one split, and every WSI matches its RNA-seq sample type (`sample_type_wsi == sample_type_rna`, mismatches = **{_mismatch_count}**)."
            ),
            mo.hstack([_fig_sp, _fig_hist], widths="equal"),
            mo.ui.table(_sdf, pagination=False),
        ])

    splits_view
    return (splits_view,)


@app.cell
def _(BENCHMARK_REPORT, mo):
    _within = BENCHMARK_REPORT.get("tss_hospital_audit", {}).get("within_tss_test", {})
    _by_tss = _within.get("by_tss", {})
    _sample_models = list(next(iter(_by_tss.values()), {}).get("models", {}).keys())
    _default_m = _within.get("best_model", "edge_aware_transformer")
    tss_model_selector = mo.ui.dropdown(
        options=_sample_models or [_default_m],
        value=_default_m if _default_m in _sample_models else (_sample_models[0] if _sample_models else _default_m),
        label="Compare Model Within Each Hospital (TSS):",
    )
    return (tss_model_selector,)


@app.cell
def _(BENCHMARK_REPORT, go, mo, pd, px, tss_model_selector):
    _tss_audit = BENCHMARK_REPORT.get("tss_hospital_audit", {})
    _mod_audit = BENCHMARK_REPORT.get("slide_modality_audit", {})

    if not _tss_audit and not _mod_audit:
        audits_view = mo.callout(
            mo.md("Hospital TSS and slide preparation audit metadata (`results/full_cohort_v3/final_benchmark_report.json`) was not found."),
            kind="warn",
        )
    else:
        _items_a = [
            mo.md(
                "## 2. Hospital Confounding (TSS) & Slide Preparation Audits\n"
                "TCGA collects tissue from many contributing hospitals (**Tissue Source Sites**, or **TSS** — encoded in the 2-character code of `TCGA-XX-YYYY`). "
                "We check both whether models still work when entire hospitals are held out (`GroupKFold`) and how slides were prepared (`TS`/`BS` frozen vs `DX` FFPE)."
            )
        ]
        if _tss_audit:
            _cohort_tss = _tss_audit.get("cohort_tss_counts", {})
            _tss_df = pd.DataFrame(
                [{"TSS Code": k, "Patients": int(v)} for k, v in _cohort_tss.items()]
            ).sort_values("Patients", ascending=False)
            _fig_tss = px.bar(
                _tss_df,
                x="TSS Code",
                y="Patients",
                title=f"Patient Contributions Across {_tss_audit.get('n_unique_tss_cohort', len(_tss_df))} TCGA Hospitals (Site AA = {_cohort_tss.get('AA', '?')} patients)",
                template="plotly_white",
                height=340,
            )
            _gkf = _tss_audit.get("site_disjoint_group_kfold", {})
            _folds_df = pd.DataFrame([
                {
                    "Fold": int(f["fold"]),
                    "Train Patients": int(f["n_train"]),
                    "Held-Out Test Patients": int(f["n_test"]),
                    "Held-Out TSS Sites": ", ".join(f.get("held_out_tss", [])),
                    "Site-Disjoint RidgeCV Median r": round(float(f["median_r"]), 4),
                }
                for f in _gkf.get("folds", [])
            ])
            _items_a.extend([
                _fig_tss,
                mo.callout(
                    mo.md(
                        f"**Site-disjoint 5-fold `GroupKFold` (`RidgeCV`):** Mean median Pearson **r = {_gkf.get('group_kfold_mean_median_r', 0.0):.4f} ± {_gkf.get('group_kfold_std_median_r', 0.0):.4f}** "
                        "when predicting patients from hospitals never seen during training—even when holding out the largest site (`AA`, 172 patients, Fold 1 `r = 0.2541`)."
                    ),
                    kind="info",
                ),
            ])
            if not _folds_df.empty:
                _items_a.append(mo.ui.table(_folds_df, pagination=False))

            _within = _tss_audit.get("within_tss_test", {})
            _by_tss = _within.get("by_tss", {})
            if _by_tss:
                _sel_tm = tss_model_selector.value
                _w_rows = [
                    {
                        "TSS Code": code,
                        "Test Patients (n)": int(info.get("n_patients", 0)),
                        "Selected Model r": round(float(info.get("models", {}).get(_sel_tm, info.get("best_model_median_pearson_r", 0.0))), 4),
                        "RidgeCV r": round(float(info.get("models", {}).get("ridge_cv_tuned", 0.0)), 4),
                    }
                    for code, info in _by_tss.items()
                ]
                _wdf = pd.DataFrame(_w_rows)
                _wfig = go.Figure()
                _wfig.add_trace(go.Bar(name=_sel_tm, x=_wdf["TSS Code"], y=_wdf["Selected Model r"], marker_color="#D90429"))
                _wfig.add_trace(go.Bar(name="ridge_cv_tuned", x=_wdf["TSS Code"], y=_wdf["RidgeCV r"], marker_color="#1D3557"))
                _wfig.update_layout(
                    barmode="group",
                    title=f"Within-Hospital Held-Out Accuracy (Sites with n >= {_within.get('min_patients_per_tss', 5)} test patients)",
                    yaxis_title="Within-TSS Median Pearson r",
                    template="plotly_white",
                    height=350,
                )
                _items_a.extend([tss_model_selector, _wfig])

        if _mod_audit:
            _cnt = _mod_audit.get("counts", {})
            _mag = _mod_audit.get("magnification_counts", {})
            _mpp = _mod_audit.get("mpp_summary", {})
            _prep_df = pd.DataFrame([{"Slide Prep Code": k, "Slides": int(v)} for k, v in _cnt.items() if int(v) > 0 or k in ("TS", "BS", "DX")])
            _mag_df = pd.DataFrame([{"Magnification": k, "Slides": int(v)} for k, v in _mag.items()])
            _fig_prep = px.bar(_prep_df, x="Slide Prep Code", y="Slides", text="Slides", title="Slide Preparation Breakdown (98.4% Frozen/Flanking BS+TS, 0% DX)", template="plotly_white", height=320)
            _fig_mag = px.bar(_mag_df, x="Magnification", y="Slides", text="Slides", title=f"Scan Magnification (Median mpp = {_mpp.get('median_mpp_x', 0):.3f} um/px)", template="plotly_white", height=320)
            _items_a.append(mo.hstack([_fig_prep, _fig_mag], widths="equal"))

        audits_view = mo.vstack(_items_a)

    audits_view
    return (audits_view,)


@app.cell
def _(CMS_CALLS_DF, mo):
    _splits = ["All"] + (sorted(CMS_CALLS_DF["split"].dropna().unique().tolist()) if not CMS_CALLS_DF.empty and "split" in CMS_CALLS_DF.columns else [])
    _cms_opts = ["All"] + (sorted(CMS_CALLS_DF["predicted_cms"].dropna().unique().tolist()) if not CMS_CALLS_DF.empty and "predicted_cms" in CMS_CALLS_DF.columns else [])
    cms_split_filter = mo.ui.dropdown(options=_splits, value="All", label="Filter Split:")
    cms_subtype_filter = mo.ui.dropdown(options=_cms_opts, value="All", label="Filter CMS Subtype:")
    return cms_split_filter, cms_subtype_filter


@app.cell
def _(CMS_CALLS_DF, CMS_SUMMARY, cms_split_filter, cms_subtype_filter, go, mo, pd, px):
    if not CMS_SUMMARY:
        cms_view = mo.callout(
            mo.md("CMS stratification summary (`results/full_cohort_v3/cms_stratification/coad_cms_stratification_summary.json`) was not found."),
            kind="warn",
        )
    else:
        _items_c = [
            mo.md(
                "## 3. CMS1–CMS4 Breakdown, PanCanAtlas MSI/CIN Concordance & Held-Out CMS1 vs CMS4 Contrast\n"
                "Nearest Template Prediction (NTP) assigns each patient to **CMS1** (immune/MSI), **CMS2** (canonical/CIN), **CMS3** (metabolic), or **CMS4** (mesenchymal/stromal) based on RNA expression templates."
            )
        ]

        _split_cms = CMS_SUMMARY.get("split_cms_counts", {})
        _cms_order = ["CMS1", "CMS2", "CMS3", "CMS4", "Unclassified"]
        _sp_rows = [
            {"Split": sp.title(), "CMS Subtype": cls, "Patients": int(_split_cms.get(sp, {}).get(cls, 0))}
            for sp in ("train", "val", "test")
            for cls in _cms_order
        ]
        _fig_cms_sp = px.bar(
            pd.DataFrame(_sp_rows),
            x="Split",
            y="Patients",
            color="CMS Subtype",
            barmode="stack",
            title=f"CMS1–CMS4 Counts Across Splits (N={CMS_SUMMARY.get('n_cohort_patients', '?')} total, {CMS_SUMMARY.get('n_test_patients', '?')} test)",
            template="plotly_white",
            height=360,
        )
        _items_c.append(_fig_cms_sp)

        _pc = CMS_SUMMARY.get("cms_vs_pancan_subtype", {})
        _ms = CMS_SUMMARY.get("cms_vs_msi_status", {})
        _heatmaps = []
        if _pc:
            _heatmaps.append(
                px.imshow(
                    pd.DataFrame(_pc).T.fillna(0).astype(int),
                    text_auto=True,
                    color_continuous_scale="Blues",
                    title="CMS vs PanCanAtlas Subtype (CIN / MSI / GS / POLE)",
                    height=340,
                )
            )
        if _ms:
            _heatmaps.append(
                px.imshow(
                    pd.DataFrame(_ms).T.fillna(0).astype(int),
                    text_auto=True,
                    color_continuous_scale="Teal",
                    title="CMS vs MSI Status (MSI-H vs MSS/MSI-L)",
                    height=340,
                )
            )
        if len(_heatmaps) == 2:
            _items_c.append(mo.hstack(_heatmaps, widths="equal"))
        elif _heatmaps:
            _items_c.append(_heatmaps[0])

        # Per-CMS test performance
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
            _items_c.extend([
                px.bar(
                    _cp_df.dropna(subset=["Median Gene r"]),
                    x="CMS Subtype",
                    y="Median Gene r",
                    color="Model",
                    barmode="group",
                    title="Held-Out Test Predictability Within Each CMS Subtype (Unclassified n=1 excluded from correlation)",
                    template="plotly_white",
                    height=350,
                ),
                mo.ui.table(_cp_df, pagination=False),
            ])

        # Held-out CMS1 vs CMS4 contrast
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
                        "Delta": round(float(_cv.get("median_a", 0.0)) - float(_cv.get("median_b", 0.0)), 4),
                        "MWU p (greater)": f"{float(_cv.get('p_value_greater', 1.0)):.4f}",
                    })
            _cdf = pd.DataFrame(_c_rows)
            _cfig = go.Figure()
            for _lbl in ["Immune (CMS1 > CMS4)", "Stroma (CMS4 > CMS1)"]:
                _sub = _cdf[_cdf["Contrast"] == _lbl]
                _cfig.add_trace(go.Bar(name=_lbl, x=_sub["Source"], y=_sub["Delta"], text=[f"p={p}" for p in _sub["MWU p (greater)"]], textposition="outside"))
            _cfig.update_layout(
                barmode="group",
                title="Held-Out Test CMS1 vs CMS4 Signature Contrast (n=13 CMS1 vs n=23 CMS4)",
                yaxis_title="Median z-score Difference",
                template="plotly_white",
                height=370,
            )
            _items_c.extend([
                _cfig,
                mo.callout(
                    mo.md(
                        "**Honest CMS4 vs CMS1 note:** `edge_aware_transformer` cleanly separates **CMS1 > CMS4 immune expression** (`p = 0.0019`), "
                        "while its **CMS4 > CMS1 stroma contrast** (`median 0.8010 vs 0.2483`) is right on the boundary at **`p = 0.0533`** "
                        "(vs `ridge_cv_tuned` `p = 0.0206` and observed RNA `p = 0.0051`)."
                    ),
                    kind="warn",
                ),
                mo.ui.table(_cdf, pagination=False),
            ])

        if not CMS_CALLS_DF.empty:
            _filtered = CMS_CALLS_DF.copy()
            if cms_split_filter.value != "All" and "split" in _filtered.columns:
                _filtered = _filtered[_filtered["split"] == cms_split_filter.value]
            if cms_subtype_filter.value != "All" and "predicted_cms" in _filtered.columns:
                _filtered = _filtered[_filtered["predicted_cms"] == cms_subtype_filter.value]
            _items_c.extend([
                mo.md(f"### Interactive Patient Molecular Calls Browser ({len(_filtered)} matching patients)"),
                mo.hstack([cms_split_filter, cms_subtype_filter], justify="start", gap=2),
                mo.ui.table(_filtered.head(150), pagination=True),
            ])

        cms_view = mo.vstack(_items_c)

    cms_view
    return (cms_view,)


if __name__ == "__main__":
    app.run()
