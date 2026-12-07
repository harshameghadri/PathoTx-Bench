import marimo

__generated_with = "0.23.11"
app = marimo.App()


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Notebook 01: Foundations of Histopathology-to-Gene Expression Mapping

    ## 1. Objective
    Predict sample-level continuous gene expression profiles (bulk RNA-seq values) directly from Hematoxylin and Eosin (H&E) whole-slide images (WSIs).

    ## 2. Background & Multi-Omics Disconnect
    * **H&E Whole-Slide Images**: Provide sub-micron spatial resolution and cellular architecture, but lack direct molecular quantification.
    * **Bulk RNA-Sequencing**: Measures whole-transcriptome expression (20,000+ genes), but cellular homogenization destroys spatial organization.
    * **PathoTx-Bench Approach**: Maps visual histological phenotypes to continuous transcriptomic readouts using Multi-Instance Learning (MIL) and spatial transformers.

    ## 3. Five Target Biological Hypotheses
    We focus on 5 biological domains where morphological features correspond directly to gene expression:

    * **Hypothesis A (Immune Infiltration)**: `CD8A`, `CD3D`, `CD3E`, `PTPRC`, `CD68`, `CD163` (Correlates with tumor-infiltrating lymphocytes and tertiary lymphoid structures).
    * **Hypothesis B (Tumor Proliferation)**: `MKI67`, `PCNA`, `TOP2A` (Correlates with high mitotic count, hyperchromasia, cellular density).
    * **Hypothesis C (Desmoplastic Stroma)**: `COL1A1`, `ACTA2`, `FAP`, `VIM` (Correlates with cancer-associated fibroblasts and reactive collagen stroma).
    * **Hypothesis D (Angiogenesis / Vasculature)**: `VEGFA`, `CD34`, `PECAM1` (Correlates with microvascular proliferation and endothelial density).
    * **Hypothesis E (Apoptosis / Cell Death)**: `TP53`, `BAX`, `BCL2` (Correlates with pyknosis, karyorrhexis, necrotic debris).

    ## 4. Mathematical Formulation
    * Each slide $S_i$ is a bag of $N_i$ patch feature vectors: $H_i = \{h_{i,1}, h_{i,2}, \dots, h_{i,N_i}\} \subset \mathbb{R}^D$.
    * An aggregation function $\mathcal{A}$ produces a slide embedding: $Z_i = \mathcal{A}(H_i) \in \mathbb{R}^{D_{\text{slide}}}$.
    * A regression head predicts expression for $G$ genes: $\hat{Y}_i = g(Z_i) \in \mathbb{R}^G$ ($G \in [1000, 5000]$).
    * Target KPI: Median Pearson $r > 0.25$ and Spearman $\rho > 0.25$ on an independent patient test split.
    """)
    return


@app.cell
def _():
    import os
    import sys
    from pathlib import Path
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    import seaborn as sns
    from scipy import stats

    # Setup paths
    repo_root = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()
    if str(repo_root / 'src') not in sys.path:
        sys.path.insert(0, str(repo_root / 'src'))

    plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
    print(f"Working directory: {Path.cwd()}")
    print(f"Repository root: {repo_root}")
    return np, pd, plt, repo_root, sns


@app.cell
def _(pd):
    # 1. Define target biological hypothesis signatures
    BIOLOGICAL_HYPOTHESES = {'A_Immune_Infiltration': {'domain': 'Immune Infiltration', 'genes': ['CD8A', 'CD3D', 'CD3E', 'PTPRC', 'CD68', 'CD163'], 'phenotype': 'Dense lymphocytic aggregates, TILs'}, 'B_Tumor_Proliferation': {'domain': 'Tumor Proliferation', 'genes': ['MKI67', 'PCNA', 'TOP2A'], 'phenotype': 'Mitotic figures, nuclear hyperchromasia'}, 'C_Desmoplastic_Stroma': {'domain': 'Desmoplastic Stroma', 'genes': ['COL1A1', 'ACTA2', 'FAP', 'VIM'], 'phenotype': 'Reactive fibroblasts, collagenous stroma'}, 'D_Angiogenesis': {'domain': 'Angiogenesis', 'genes': ['VEGFA', 'CD34', 'PECAM1'], 'phenotype': 'Microvascular proliferation'}, 'E_Apoptosis': {'domain': 'Apoptosis / Cell Death', 'genes': ['TP53', 'BAX', 'BCL2'], 'phenotype': 'Apoptotic bodies, necrotic cores'}}
    rows = []
    for code, data in BIOLOGICAL_HYPOTHESES.items():
        for _g in data['genes']:
            rows.append({'Hypothesis': code[0], 'Domain': data['domain'], 'Gene': _g, 'Histological Correlate': data['phenotype']})
    df_hyp = pd.DataFrame(rows)
    df_hyp
    return (BIOLOGICAL_HYPOTHESES,)


@app.cell
def _(np, pd, repo_root):
    # 2. Inspect patient cohort mapping
    mapping_file = repo_root / "data" / "mappings" / "verified_actual_mapping.csv"
    fallback_file = repo_root / "data" / "mappings" / "tcga_real_patient_mapping.csv"

    if mapping_file.exists():
        df_map = pd.read_csv(mapping_file)
        print(f"Loaded verified mapping: {len(df_map)} samples, {df_map['patient_barcode'].nunique()} patients")
    elif fallback_file.exists():
        df_map = pd.read_csv(fallback_file)
        print(f"Loaded patient mapping: {len(df_map)} entries")
    else:
        # Synthetic cohort fallback
        np.random.seed(42)
        df_map = pd.DataFrame({
            "sample_id": [f"TCGA-A6-{i:04d}-01A" for i in range(50)],
            "patient_barcode": [f"TCGA-A6-{i:04d}" for i in range(50)],
            "sample_type": "Primary Solid Tumor"
        })
        print("Using synthetic cohort structure")

    df_map.head(10)
    return


@app.cell
def _(BIOLOGICAL_HYPOTHESES, np, pd, plt, sns):
    # 3. Simulate and visualize signature co-expression structure
    np.random.seed(42)
    n_samples = 120
    signals = {'Immune': np.random.normal(5.0, 1.5, n_samples), 'Proliferation': np.random.normal(6.0, 1.2, n_samples), 'Stroma': np.random.normal(7.5, 1.8, n_samples), 'Angio': np.random.normal(4.0, 1.0, n_samples), 'Apoptosis': np.random.normal(3.5, 0.9, n_samples)}
    # Latent biological drivers
    expr_dict = {}
    for _g in BIOLOGICAL_HYPOTHESES['A_Immune_Infiltration']['genes']:
        expr_dict[_g] = signals['Immune'] * 0.85 + np.random.normal(0, 0.4, n_samples) + 2.0
    for _g in BIOLOGICAL_HYPOTHESES['B_Tumor_Proliferation']['genes']:
        expr_dict[_g] = signals['Proliferation'] * 0.88 + np.random.normal(0, 0.3, n_samples) + 1.5
    for _g in BIOLOGICAL_HYPOTHESES['C_Desmoplastic_Stroma']['genes']:
        expr_dict[_g] = signals['Stroma'] * 0.82 + np.random.normal(0, 0.5, n_samples) + 3.0
    for _g in BIOLOGICAL_HYPOTHESES['D_Angiogenesis']['genes']:
        expr_dict[_g] = signals['Angio'] * 0.8 + np.random.normal(0, 0.4, n_samples) + 1.0
    for _g in BIOLOGICAL_HYPOTHESES['E_Apoptosis']['genes']:
        expr_dict[_g] = signals['Apoptosis'] * 0.75 + np.random.normal(0, 0.3, n_samples) + 2.5
    df_expr = pd.DataFrame(expr_dict)
    corr = df_expr.corr(method='spearman')
    _fig, _ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(corr, cmap='coolwarm', vmin=-0.4, vmax=1.0, annot=True, fmt='.2f', square=True, ax=_ax)
    _ax.set_title('Co-Expression Correlation Matrix Across Target Signatures', fontsize=12, pad=12)
    plt.tight_layout()
    # Compute Spearman rank correlation matrix
    plt.show()
    return (df_expr,)


@app.cell
def _(BIOLOGICAL_HYPOTHESES, df_expr, plt, sns):
    # 4. Continuous expression distributions by signature
    _fig, axes = plt.subplots(1, 5, figsize=(18, 4), sharey=True)
    for _ax, (hyp_key, info) in zip(axes, BIOLOGICAL_HYPOTHESES.items()):
        genes = info['genes']
        sub_df = df_expr[genes]
        sns.boxplot(data=sub_df, ax=_ax, color='#4A90E2', boxprops=dict(alpha=0.8))
        sns.stripplot(data=sub_df, ax=_ax, color='black', size=3, alpha=0.3, jitter=0.2)
        _ax.set_title(info['domain'], fontsize=10, fontweight='bold')
        _ax.set_ylabel('Expression (log2 TPM+1)' if _ax == axes[0] else '')
        _ax.tick_params(axis='x', rotation=45)
    plt.suptitle('Gene Expression Distributions Across Target Biological Domains', fontsize=13, y=1.02)
    plt.tight_layout()
    plt.show()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. Summary & Next Steps
    * Established the spatial-molecular disconnect motivating PathoTx-Bench.
    * Formulated the 5 target biological signatures and their morphological correlates.
    * In **Notebook 02**, we implement WSI tiling, tissue segmentation, blur QC, Macenko stain normalization, and STAR RNA-seq processing.
    """)
    return


if __name__ == "__main__":
    app.run()
