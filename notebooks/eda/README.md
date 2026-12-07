# PathoTx-Bench Interactive Marimo EDA Suite

**Author:** Sri Harsha Meghadri

This directory contains interactive **Marimo** exploratory data analysis (EDA) notebooks for **PathoTx-Bench**, complementing the unified 6-tab web explorer (`marimo_app.py`) at the project root.

---

## Applications & Notebooks

| File | Scope | Key Tracked Artifacts Consumed |
| :--- | :--- | :--- |
| [`../../marimo_app.py`](../../marimo_app.py) | Unified 6-tab **PathoTx-Bench** interactive web explorer (COAD model zoo & per-gene explorer, CMS1–CMS4 & PanCanAtlas, Biological Domains A–E + Checkpoint, Epoch Ablation, Phikon vs ResNet-50, Multi-Tissue LUAD & BRCA) | `results/full_cohort_v3/`, `results/epoch_ablation_v3/`, `results/phikon_vs_resnet50_benchmark_v2/`, `results/multitissue_v1/`, `splits/`, `manifests/` |
| [`01_cohort_hygiene_and_cms_eda.py`](./01_cohort_hygiene_and_cms_eda.py) | COAD 458-patient patient-disjoint splits (`320 / 68 / 70`), zero-leakage verification, 25-hospital TSS `GroupKFold` audit, slide preparation (`BS`/`TS`/`MS`/`DX`) & magnification audit, CMS1–CMS4 breakdown, PanCanAtlas MSI/CIN concordance, and held-out CMS1 vs CMS4 contrast | `splits/`, `results/full_cohort_v3/final_benchmark_report.json`, `results/full_cohort_v3/cms_stratification/` |
| [`02_model_zoo_and_epoch_ablation_eda.py`](./02_model_zoo_and_epoch_ablation_eda.py) | 13-model COAD leaderboard (linear baselines vs deep MIL/Transformers/Spatial Graphs), `45 / 100 / 200`-epoch overfitting curves (`train_loss` vs `val_median_r` vs `test_median_r`), Phikon vs ResNet-50 paired gene gains, and interactive 1,000-gene search | `results/full_cohort_v3/`, `results/epoch_ablation_v3/`, `results/phikon_vs_resnet50_benchmark_v2/` |
| [`03_multitissue_and_frozen_vs_ffpe_eda.py`](./03_multitissue_and_frozen_vs_ffpe_eda.py) | Paired TCGA-LUAD (`N=199`) and TCGA-BRCA (`N=200`) across Frozen vs FFPE x ResNet-50 vs Phikon, zero-shot & target-norm cross-modality transfer, `50/50` Frozen+FFPE ensemble boosts, and biological domains A–E + Checkpoint (`composite_q_value` & `CD68` overlap notes) | `results/multitissue_v1/`, `results/full_cohort_v3/hypothesis_validation/`, `manifests/multitissue_manifest_summary.json` |

---

## Running Locally

From the directory containing `marimo_app.py`:

```bash
# Launch the unified 6-tab explorer
.venv/bin/marimo run marimo_app.py

# Or launch any EDA notebook in read-only app mode
.venv/bin/marimo run notebooks/eda/01_cohort_hygiene_and_cms_eda.py
.venv/bin/marimo run notebooks/eda/02_model_zoo_and_epoch_ablation_eda.py
.venv/bin/marimo run notebooks/eda/03_multitissue_and_frozen_vs_ffpe_eda.py

# Or open in interactive notebook editor mode
.venv/bin/marimo edit notebooks/eda/01_cohort_hygiene_and_cms_eda.py
```

---

## Fresh-Clone Safety & Optional Local Binaries

All four Marimo apps resolve their paths dynamically relative to `__file__` (or `PATHOTX_RESULTS_ROOT` / the current working directory if it contains `results/` and `splits/`).

- **Works out of the box on a fresh `git clone`:** Every summary leaderboard, per-gene evaluation CSV, CMS molecular call table, epoch curve, multi-tissue transfer table, and biological domain table runs directly from lightweight tracked JSON and CSV receipts.
- **Graceful handling of gitignored binaries:** Large binary artifacts (`test_predictions.npz`, `attention_heatmaps/*.png`, `.h5` bags, `.pt` checkpoints) are excluded from git. When absent, the apps display informative notices (`mo.callout`) and continue rendering all interactive metrics and coordinate maps without raising errors.
- **Custom results root override:** Set `PATHOTX_RESULTS_ROOT=/path/to/benchmark_output` to point any notebook at a custom benchmark run directory.

---

## Automated Verification

```bash
.venv/bin/marimo check --strict marimo_app.py notebooks/eda/*.py
.venv/bin/pytest -v tests/test_marimo_eda.py
```
