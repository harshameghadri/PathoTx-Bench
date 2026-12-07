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
    # Notebook 03: Deep Feature Extraction & Zero-Leakage Patient Splits

    ## 1. Objective
    Extract deep convolutional patch embeddings ($D = 512$ or $2048$), organize patches into multi-instance bags, and construct patient-stratified splits with zero data leakage.

    ## 2. Methodology
    * **Feature Representation**: Pre-trained ResNet-18 (512D) or ResNet-50 (2048D) backbone with global average pooling.
    * **Storage Format**: `.npy` feature matrix paired with `features_metadata.csv` recording `slide_id`, `x`, `y`, `patch_idx`.
    * **TCGA Barcode Hierarchy**: `TCGA-XX-XXXX-01A-01D-XXXX-XX` where the 12-character string `TCGA-XX-XXXX` identifies the unique patient.
    * **Zero-Leakage Imperative**: Assign all primary tumor slides (`01A`), recurrent tumor slides (`02A`), and normal adjacent tissue (`11A`) from a patient to the same split (70% Train / 15% Val / 15% Test).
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
    from sklearn.decomposition import PCA

    repo_root = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()
    if str(repo_root / 'src') not in sys.path:
        sys.path.insert(0, str(repo_root / 'src'))

    from src.utils import get_tcga_barcode, create_patient_splits

    print("Feature extraction & split tools loaded")
    return (
        PCA,
        create_patient_splits,
        get_tcga_barcode,
        np,
        pd,
        plt,
        repo_root,
        sns,
    )


@app.cell
def _(np, pd, repo_root):
    # 1. Load feature metadata or create synthetic bags
    feat_dir = repo_root / "data" / "features"
    feat_exp_dir = repo_root / "data" / "features_expanded"

    if (feat_exp_dir / "features_metadata.csv").exists():
        meta = pd.read_csv(feat_exp_dir / "features_metadata.csv")
        feats = np.load(feat_exp_dir / "features.npy", mmap_mode='r')
        print(f"Loaded real expanded dataset: {feats.shape[0]} patches ({feats.shape[1]}D) across {meta['slide_id'].nunique()} slides")
    elif (feat_dir / "features_metadata.csv").exists():
        meta = pd.read_csv(feat_dir / "features_metadata.csv")
        feats = np.load(feat_dir / "features.npy", mmap_mode='r')
        print(f"Loaded base dataset: {feats.shape[0]} patches ({feats.shape[1]}D) across {meta['slide_id'].nunique()} slides")
    else:
        # Synthetic demonstration data
        np.random.seed(42)
        n_slides = 30
        patches_per_slide = np.random.randint(100, 300, size=n_slides)
        total_p = int(np.sum(patches_per_slide))
    
        s_ids = []
        for i, count in enumerate(patches_per_slide):
            s_ids.extend([f"TCGA-A6-{i:04d}-01A"] * count)
        
        meta = pd.DataFrame({
            "slide_id": s_ids,
            "x": np.random.randint(0, 40, total_p) * 512,
            "y": np.random.randint(0, 40, total_p) * 512,
            "patch_idx": range(total_p)
        })
        feats = np.random.randn(total_p, 512).astype(np.float32)
        print(f"Created synthetic dataset: {total_p} patches (512D) across {n_slides} slides")

    meta.head(10)
    return feats, meta


@app.cell
def _(create_patient_splits, get_tcga_barcode, meta):
    # 2. Extract patient barcodes and verify zero-leakage splits
    meta['patient_barcode'] = meta['slide_id'].apply(get_tcga_barcode)
    paired_samples = meta[['slide_id', 'patient_barcode']].drop_duplicates().reset_index(drop=True)

    splits = create_patient_splits(paired_samples, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15, random_seed=42)

    train_pts = set(splits['train'])
    val_pts = set(splits['val'])
    test_pts = set(splits['test'])

    # Validate zero leakage
    assert len(train_pts & val_pts) == 0, "Leakage between Train & Val"
    assert len(train_pts & test_pts) == 0, "Leakage between Train & Test"
    assert len(val_pts & test_pts) == 0, "Leakage between Val & Test"

    print("=" * 55)
    print("ZERO-LEAKAGE PATIENT SPLIT SUMMARY:")
    print(f"Train Patients: {len(train_pts):3d} ({len(train_pts)/len(paired_samples['patient_barcode'].unique())*100:.1f}%)")
    print(f"Val Patients:   {len(val_pts):3d} ({len(val_pts)/len(paired_samples['patient_barcode'].unique())*100:.1f}%)")
    print(f"Test Patients:  {len(test_pts):3d} ({len(test_pts)/len(paired_samples['patient_barcode'].unique())*100:.1f}%)")
    print("=" * 55)
    return


@app.cell
def _(PCA, feats, meta, np, plt, sns):
    # 3. PCA visualization of patch feature space
    np.random.seed(42)
    sample_idx = np.random.choice(feats.shape[0], size=min(1200, feats.shape[0]), replace=False)
    sample_feats = np.array(feats[sample_idx])
    sample_meta = meta.iloc[sample_idx].copy()
    pca = PCA(n_components=2)
    coords = pca.fit_transform(sample_feats)
    sample_meta['PC1'] = coords[:, 0]
    sample_meta['PC2'] = coords[:, 1]
    _fig, _ax = plt.subplots(figsize=(9, 6))
    top_slides = sample_meta['slide_id'].value_counts().head(6).index
    sample_meta['Slide'] = sample_meta['slide_id'].apply(lambda x: x if x in top_slides else 'Other')
    sns.scatterplot(data=sample_meta, x='PC1', y='PC2', hue='Slide', palette='tab10', alpha=0.7, s=35, ax=_ax)
    _ax.set_title(f'PCA Feature Space (Explained Variance: {np.sum(pca.explained_variance_ratio_) * 100:.1f}%)', fontsize=11)
    _ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0] * 100:.1f}%)')
    _ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1] * 100:.1f}%)')
    plt.legend(bbox_to_anchor=(1.02, 1), loc='upper left')
    plt.tight_layout()
    plt.show()
    return


@app.cell
def _(meta, plt, sns):
    # 4. Patch bag size distribution
    bag_sizes = meta.groupby('slide_id').size()
    _fig, _ax = plt.subplots(figsize=(8, 4))
    sns.histplot(bag_sizes, bins=15, color='#4A90E2', kde=True, ax=_ax)
    _ax.axvline(bag_sizes.median(), color='red', linestyle='--', label=f'Median: {bag_sizes.median():.0f}')
    _ax.set_title('Distribution of Extracted Patches per Slide Bag', fontsize=11)
    _ax.set_xlabel('Patches per Slide ($N_i$)')
    _ax.set_ylabel('Count')
    _ax.legend()
    plt.tight_layout()
    plt.show()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Summary & Next Steps
    * Patch features are cached as bag-of-instances representations $H_i \in \mathbb{R}^{N_i \times D}$.
    * Strictly enforced 12-character patient barcode stratification preventing optimistic bias.
    * In **Notebook 04**, we evaluate the model zoo from Wolfgang Huber regularized linear baselines to Vision Transformers.
    """)
    return


if __name__ == "__main__":
    app.run()
