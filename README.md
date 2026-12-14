# PathoTx-Bench

**A Pan-Cancer, Leakage-Free Benchmarking Toolkit and Nextflow DSL2 Pipeline for Histopathology-to-Transcriptomics Prediction**

[![CI](https://github.com/harshameghadri/PathoTx-Bench/actions/workflows/ci.yml/badge.svg)](https://github.com/harshameghadri/PathoTx-Bench/actions/workflows/ci.yml)
[![Nextflow](https://img.shields.io/badge/Nextflow-DSL2%20%E2%89%A523.10-23aa62.svg)](https://www.nextflow.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

![PathoTx-Bench Pre-Analytical Audit and Workflow](paper/figures/fig1_pipeline_and_cohort_audit.png)

---

## Overview

**PathoTx-Bench** is a reproducible computational pathology research benchmark, CLI (`pathotx`), and **Nextflow DSL2** workflow engineered to evaluate how faithfully machine-learning models predict sample-level bulk RNA-seq gene expression from routine Hematoxylin and Eosin (H&E) Whole-Slide Images (WSIs) without patient, tissue-state, normalization, or hospital-site leakage.

Across **857 aligned TCGA patients** (**1,656 matched $20\times$ WSI bags** across **TCGA-COAD**, **TCGA-LUAD**, and **TCGA-BRCA**), PathoTx-Bench systematically measures:
- **Pre-analytical data hygiene**: removing **18.1%** (`219 / 1,209`) same-patient tissue-state mismatches, **39.4%** (`394 / 1,000`) non-protein-coding STAR variance artifacts, and diagnosing sense-strand `CD68`/`MPDU1` STAR readthrough overlap (`chr17p13.1`).
- **Regularized linear anchors & early-stopping discipline**: benchmarking 13 estimators against fast 25-point Generalized Cross-Validation ridge regression (`RidgeCV`), multi-seed stability, fair `MSELoss` controls, unseen-hospital 5-fold `GroupKFold`, and fixed-`T_max=200` early-stopping dynamics.
- **Molecular, biological, and spatial interpretability**: testing predicted-transcriptome `CMS1–CMS4` NTP concordance, six pre-specified biological domains under BH-FDR (`q < 0.05`), correlation-adjusted **CAMERA-VIF** enrichment, and gene-specific `Input × Grad` spatial attribution verified alongside $20\times$ H&E patch crops and physical scale bars.
- **Non-pathology ViT controls, 5-fold multi-tissue CV, and fair $2\times$-view controls**: benchmarking **ImageNet ResNet-50**, non-pathology **`facebook/dinov2-base`** (`0` TCGA slides), and pathology **`owkin/phikon`** across COAD-120 exact coordinates and 5-fold outer CV in paired Frozen + FFPE **LUAD (`N=199`)** and **BRCA (`N=200`)** cohorts, plus fair same-modality 2-seed vs. `50/50` Frozen+FFPE ensembles.

> **Research Scope:** PathoTx-Bench is strictly a research benchmarking toolkit and exploratory hypothesis-generation aid. Morphological transcriptomic predictions (`r ~ 0.24–0.38`) are not clinically interchangeable with diagnostic RNA-seq, spatial transcriptomics, or immunohistochemistry.

---

## Headline Benchmark Results

| Cohort (`N` Patients / Bags / Hospitals) | Protocol (`Tr/Va/Te`) | Strongest Linear (`RidgeCV`) | Top Deep Spatial Model | Key Biological / Representation Result |
| :--- | :---: | :---: | :---: | :--- |
| **TCGA-COAD $20\times$ (`v4`)** (`N=458`, `858` bags, `25` TSS, RN50) | `320 / 68 / 70` | `r = 0.3086` (`656` FDR, `1.2 s`) | **`Patch-GCN`** `0.3747` (`778` FDR) / **`Edge-Aware`** `0.3641` | Wins `6/7` TSS; 5-fold `GroupKFold` `0.3206`; CMS NTP `62.9%` bal. acc. |
| **TCGA-COAD Parity (`N=120`, `23,037` identical tiles)** | `84 / 18 / 18` + `5-fold GKF` | `Phikon` `0.2381` vs `DINOv2` `0.1961` vs `RN50` `0.1862` | `DINOv2 LoRA` `0.2222` (`88` FDR) / `Phikon Gated MIL` `0.2314` | 5-fold TSS GKF (`Edge-Aware`): `DINOv2` `0.2096`, `Phikon` `0.1998` vs `RN50` `0.1311` |
| **TCGA-LUAD** (`N=199`, `398` paired Frz/FFPE, `28` TSS) | `5-fold outer CV` (`857` genes) | `Phikon` Frz `0.2280` / FFPE `0.2044` | **`DINOv2 Edge-Aware`** Frz `0.2509` / **`Phikon`** FFPE `0.2433` | **`50/50` Frz+FFPE (`Phikon EA`)** `0.2912` (`753` FDR) > 2-seed (`0.2598`) |
| **TCGA-BRCA** (`N=200`, `400` paired Frz/FFPE, `25` TSS) | `5-fold outer CV` (`866` genes) | `Phikon` Frz `0.2987` / FFPE `0.2486` | **`DINOv2 Edge-Aware`** Frz `0.3244` / **`Phikon Patch-GCN`** FFPE `0.2748` | **`50/50` Frz+FFPE (`Phikon EA`)** `0.3550` (`758` FDR) > 2-seed (`0.3298`) |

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

## Author & License

- **Author:** Sri Harsha Meghadri — newGenia (Chrom 1 AB), Hornsbergs Strand 15F, 112 17 Stockholm, Sweden
- **Email / ORCID:** `harsha@newgenia.com` | [0000-0001-8765-5162](https://orcid.org/0000-0001-8765-5162)
- **License:** [MIT License](LICENSE)
