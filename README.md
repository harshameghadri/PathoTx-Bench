# PathoTx-Bench

**A Pan-Cancer, Leakage-Free Benchmarking Toolkit and Nextflow DSL2 Pipeline for Histopathology-to-Transcriptomics Prediction**

[![CI](https://github.com/harshameghadri/PathoTx-Bench/actions/workflows/ci.yml/badge.svg)](https://github.com/harshameghadri/PathoTx-Bench/actions/workflows/ci.yml)
[![Nextflow](https://img.shields.io/badge/Nextflow-DSL2%20%E2%89%A523.10-23aa62.svg)](https://www.nextflow.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

![PathoTx-Bench Visual Abstract](paper/figures/fig1_visual_abstract.png)

---

## Overview

**PathoTx-Bench** is a reproducible computational pathology research benchmark, CLI (`pathotx`), and **Nextflow DSL2** workflow engineered to evaluate how faithfully machine-learning models predict sample-level bulk RNA-seq gene expression from routine Hematoxylin and Eosin (H&E) Whole-Slide Images (WSIs) without patient, tissue-state, normalization, or hospital-site leakage.

Across **857 aligned TCGA patients** (**1,657 matched WSI bags** across **TCGA-COAD**, **TCGA-LUAD**, and **TCGA-BRCA**), PathoTx-Bench systematically measures:
- **Pre-analytical data hygiene**: removing **18.1%** (`219 / 1,209`) same-patient tissue-state mismatches and **39.4%** (`394 / 1,000`) non-protein-coding STAR variance artifacts.
- **Regularized linear anchors**: comparing 13 estimators against fast 25-point Generalized Cross-Validation ridge regression (`RidgeCV`) and temporal early-stopping dynamics across 45/100/200-epoch budgets.
- **Molecular, biological, and spatial interpretability**: testing `CMS1–CMS4` subtype stratification, six pre-specified biological domains under Benjamini–Hochberg FDR (`q < 0.05`), curated 6–8 gene Hallmark subsets, and gene-specific `Input × Grad` spatial attribution rendered with adaptive Gaussian surface smoothing.
- **Multi-tissue preservation & backbone shifts**: benchmarking paired fresh-frozen vs. archival FFPE slides, cross-preservation transfer (`Frozen <-> FFPE`), `50/50` paired modality ensembles, and `ImageNet ResNet-50` vs. self-supervised `Owkin Phikon`.

> **Research Scope:** PathoTx-Bench is strictly a research benchmarking toolkit and exploratory hypothesis-generation aid. Morphological transcriptomic predictions (`r ~ 0.24–0.38`) are not clinically interchangeable with diagnostic RNA-seq, spatial transcriptomics, or immunohistochemistry.

---

## Headline Benchmark Results

| Cohort (`N` Patients / Bags / Hospitals) | Split (`Tr/Va/Te`) | Strongest Baseline (`RidgeCV`) | Top Deep Model | Key Biological / Modality Result |
| :--- | :---: | :---: | :---: | :---: |
| **TCGA-COAD** (`N=458`, `859` bags, `25` TSS, ResNet-50) | `320 / 68 / 70` | `r = 0.3186` (`659` FDR, `1.23 s`) | **`Edge-Aware`** `r = 0.3824` (`780` FDR) | Wins `6/7` hospitals; `GroupKFold` `0.2873 +/- 0.0251`; `Stroma` `r = 0.7184` |
| **TCGA-COAD Parity** (`N=120`, `23,037` matched tiles) | `84 / 18 / 18` | `Phikon` `0.2328` vs. `RN50` `0.1870` | `Phikon + Gated MIL` `0.2319` | `Phikon` beats `RN50` across all tuned/deep arms (`p <= 1.45e-16`) |
| **TCGA-LUAD** (`N=199`, `398` paired Froz/FFPE, `28` TSS) | `139 / 30 / 30` | `Phikon Froz` `0.2671` / `FFPE` `0.2473` | **`Phikon Edge-Aware`** `0.3202` | **`50/50` Frozen+FFPE ensemble** `r = 0.3337` (`425` FDR); `Prolif` `r = 0.7748` |
| **TCGA-BRCA** (`N=200`, `400` paired Froz/FFPE, `25` TSS) | `140 / 30 / 30` | `Phikon Froz` `0.2609` / `FFPE` `0.2109` | **`Phikon Edge-Aware`** `0.2732` | **`50/50` ensemble** `r = 0.3059` (`296` FDR); `RN50 Frozen->FFPE` collapses (`-0.0196`) |

---

## Quickstart: Nextflow DSL2 Workflow (Recommended)

The root repository exposes a full **Nextflow DSL2** pipeline ([main.nf](main.nf), [workflows/pathotx_bench.nf](workflows/pathotx_bench.nf), [nextflow.config](nextflow.config)) backed by 11 modular processes in [modules/local/](modules/local/) and profiles for `test`, `local`, `docker`, `singularity`, and `slurm`.

```bash
# Run directly from GitHub on CPU (deterministic synthetic multi-tissue cohort, ~1 min)
nextflow run harshameghadri/PathoTx-Bench -profile test --outdir results/nf_test
```

Or from a local clone:

```bash
git clone https://github.com/harshameghadri/PathoTx-Bench.git
cd PathoTx-Bench
python -m venv .venv && .venv/bin/pip install -r requirements.txt && .venv/bin/pip install --no-deps -e .
PATH="$PWD/.venv/bin:$PATH" nextflow run main.nf -profile test --outdir results/nf_test
```

For real-cohort execution with universal `samplesheet.csv` manifests, Docker/Singularity containers, `-resume`, and SLURM cluster submissions, see [docs/NEXTFLOW_QUICKSTART.md](docs/NEXTFLOW_QUICKSTART.md).

---

## Standalone `pathotx` CLI & Interactive Marimo EDA

The modular `pathotx` package ([src/pathotx/](src/pathotx/)) exposes 13 independent subcommands (`import-tcga`, `make-synthetic`, `validate`, `split`, `prepare-expr`, `extract`, `bag-stats`, `train-linear`, `train-deep`, `audit`, `biology`, `subtype`, `report`):

```bash
pathotx --help
```

Explore committed hygiene audits, epoch overfitting curves, biological domain validation, and cross-modality benchmarks interactively using **Marimo** (zero raw `.svs` or `.h5` binaries required on fresh clones):

```bash
marimo run marimo_app.py
# Or launch topic-focused reactive notebooks inside notebooks/eda/:
marimo edit notebooks/eda/01_cohort_hygiene_and_cms_eda.py
marimo edit notebooks/eda/02_model_zoo_and_epoch_ablation_eda.py
marimo edit notebooks/eda/03_multitissue_and_frozen_vs_ffpe_eda.py
```

---

## Manuscript & Submission Suite

- **Preprint (bioRxiv / arXiv ready, single compiled PDF with inline figures):** [paper/biorxiv/PathoTx_Bench_bioRxiv_Preprint.pdf](paper/biorxiv/PathoTx_Bench_bioRxiv_Preprint.pdf) ([LaTeX source](paper/biorxiv/manuscript_biorxiv.tex))
- **PLOS ONE Initial Submission Package:**
  - Double-spaced, line-numbered manuscript PDF (text, tables, and figure legends only): [paper/plos_one/PathoTx_Bench_PLOS_ONE_Manuscript.pdf](paper/plos_one/PathoTx_Bench_PLOS_ONE_Manuscript.pdf) ([LaTeX source](paper/plos_one/manuscript_plos_one.tex))
  - Supporting Information PDF (`S1 Text`, `S1–S3 Tables`, `S1 Fig`): [paper/plos_one/S1_Appendix.pdf](paper/plos_one/S1_Appendix.pdf)
  - Separate 300-DPI LZW TIFF figures (`2,250 px` wide): `paper/plos_one/figures/Fig1.tif`–`Fig7.tif` and `S1_Fig.tif`
- **Markdown Mirror, Bibliography & Upload Guide:** [paper/MANUSCRIPT.md](paper/MANUSCRIPT.md), [paper/references.bib](paper/references.bib), [paper/SUBMISSION_CHECKLIST.md](paper/SUBMISSION_CHECKLIST.md)

Reproduce all eight 300-DPI PNG and TIFF publication figures directly from committed benchmark JSON/CSV outputs:

```bash
.venv/bin/python scripts/generate_whitepaper_figures.py
.venv/bin/pytest -v tests/
```

---

## Repository Layout

```text
PathoTx-Bench/
├── main.nf                         # Nextflow DSL2 entrypoint (test, local, docker, singularity, slurm)
├── nextflow.config                 # Resource labels & container/executor profiles
├── workflows/pathotx_bench.nf      # End-to-end 11-process benchmarking DAG
├── modules/local/                  # Modular DSL2 processes (11 stages)
├── conf/                           # test.config & slurm.config profiles
├── src/
│   ├── pathotx/                    # Universal package: io, presets (qc/panels YAML), cli, pipeline
│   └── models/                     # RidgeCV, ElasticNet, RF, MIL, M2OST, CrossModal, Patch-GCN, Edge-Aware
├── scripts/                        # Training, multi-tissue benchmarks, spatial heatmaps & figure scripts
├── notebooks/eda/                  # Three fresh-clone-safe Marimo EDA notebooks
├── marimo_app.py                   # Six-tab interactive benchmark explorer
├── examples/                       # Universal samplesheet.csv & YAML config templates
├── manifests/                      # TCGA COAD, LUAD, and BRCA cohort manifests & paired tables
├── results/                        # Tracked JSON/CSV benchmark, ablation, CMS & biology summaries
├── paper/                          # bioRxiv PDF, PLOS ONE manuscript + TIFFs + S1 Appendix, BibTeX
├── tests/                          # Automated unit, hygiene, Nextflow & figure regression suite
├── Dockerfile / Singularity.def    # Reproducible runtime containers
└── pyproject.toml                  # pathotx-bench v1.0.0 package specification
```

---

## Author & License

- **Author:** Sri Harsha Meghadri
- **License:** [MIT License](LICENSE)
