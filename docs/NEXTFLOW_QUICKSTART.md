# PathoTx-Bench Nextflow Quickstart

**PathoTx-Bench** ships a modular Nextflow DSL2 workflow (`main.nf`) that orchestrates the `pathotx` CLI end-to-end: cohort validation, patient-disjoint stratified splitting, zero-leakage gene selection, WSI patch feature extraction, train-only patch normalization, parallel linear and deep MIL/spatial model training, cross-modality and 50/50 ensemble audits, 6-domain biological validation, optional Nearest Template Prediction (NTP) subtyping, and consolidated JSON/Markdown/HTML reporting.

---

## 1. Prerequisites

- **Nextflow**: version `>=23.10.0` (with Java 17+)
- **Execution runtime** (choose one):
  - **Local Python environment** (`-profile local` or `-profile test`): `pathotx` installed and available on `PATH` (for example, inside `.venv/bin`)
  - **Docker** (`-profile docker`): Docker engine + `pathotx-bench:latest` image
  - **Singularity / Apptainer** (`-profile singularity`): Singularity/Apptainer + `.sif` image
  - **SLURM HPC** (`-profile slurm` or `-profile slurm,singularity`): SLURM cluster scheduler

---

## 2. Fast End-to-End Smoke Test (`-profile test`)

Run the built-in deterministic multi-tissue (`lung` + `kidney`, `ffpe` + `frozen`) synthetic cohort smoke test on CPU in under 60 seconds:

```bash
# Run directly from GitHub:
nextflow run harshameghadri/PathoTx-Bench -profile test --outdir results/nf_test

# Or from a local checkout:
PATH="$PWD/.venv/bin:$PATH" nextflow run main.nf \
    -profile test \
    --outdir results/nf_test
```

This generates 12 synthetic patients (24 slides), extracts 64D synthetic image features, trains the canonical linear baselines (`ridge_cv_tuned`, `elastic_net_regression`, `mean_predictor`) and three deep architectures (`gated_attention_mil`, `patch_gcn_network`, `edge_aware_transformer`) in parallel, and writes the final report to `results/nf_test/report/benchmark_report.html`.

---

## 3. Resuming Interrupted Runs (`-resume`)

Nextflow caches every completed process based on its inputs, parameters, and command script. To resume an interrupted run or re-run after changing a downstream step without repeating feature extraction or finished model training, pass `-resume`:

```bash
PATH="$PWD/.venv/bin:$PATH" nextflow run main.nf \
    -profile test \
    --outdir results/nf_test \
    -resume
```

> **Tip:** To capture the Nextflow log at a custom path, place `-log <path>` before `run`:
> `nextflow -log nf_run.log run main.nf -profile test --outdir results/nf_test -resume`

---

## 4. Running on a Custom Cohort (`samplesheet.csv`)

Prepare a universal `samplesheet.csv` (one row per WSI) and optional benchmark config YAML. Reference templates are provided in:

- [samplesheet_example.csv](../examples/samplesheet_example.csv)
- [benchmark_config_example.yaml](../examples/benchmark_config_example.yaml)

Required `samplesheet.csv` columns are `patient_id`, `sample_id`, `slide_id`, and `slide_path` (plus `expr_path` if using per-sample RNA-seq files instead of a cohort `expr_matrix` in YAML). Optional metadata columns (`cohort_id`, `tissue_type`, `specimen_prep`, `tissue_state`, `site_id`, `mpp`, `split`) enable stratified splitting, site audits, and automatic paired `ffpe`/`frozen` cross-modality and 50/50 ensemble evaluation.

Relative `slide_path`, `expr_path`, and `expr_matrix` paths (resolved relative to the directory containing `samplesheet.csv` or `config.yaml`) are staged automatically into task working directories.

Run locally:

```bash
PATH="$PWD/.venv/bin:$PATH" nextflow run main.nf \
    -profile local \
    --samplesheet examples/samplesheet_example.csv \
    --config examples/benchmark_config_example.yaml \
    --backbone phikon \
    --models gated_attention_mil,patch_gcn_network,edge_aware_transformer \
    --template_tsv path/to/subtype_templates.tsv \
    --outdir results/my_cohort
```

### Key Workflow Parameters

| Parameter | Default | Description |
| :--- | :--- | :--- |
| `--samplesheet` | `null` | Path to universal `samplesheet.csv` (required unless `--synthetic_demo true`) |
| `--config` | `null` | Optional PathoTx-Bench YAML config (QC preset, organ panels, training hyperparameters) |
| `--outdir` | `./results/nf_run` | Output directory for published reports, audits, predictions, and checkpoints |
| `--backbone` | `null` | Override feature extraction backbone (`synthetic`, `resnet50`, `phikon`, `uni`, etc.) |
| `--models` | `null` | Comma-separated deep models (`all`, `none`, or subset of canonical architectures) |
| `--template_tsv` | `null` | Optional `(gene_id, subtype_class)` TSV to run Nearest Template Prediction (`EVAL_SUBTYPES`) |
| `--synthetic_demo` | `false` | Auto-generate and run a synthetic multi-tissue cohort |
| `--n_synthetic_patients` | `12` | Number of synthetic patients when `--synthetic_demo true` |

---

## 5. Docker Execution (`-profile docker`)

Build the container image from the repository root:

```bash
docker build -t pathotx-bench:latest .
```

Run the workflow using Docker (GPU-labeled processes `EXTRACT_FEATURES` and `TRAIN_DEEP` automatically pass `--gpus all`):

```bash
nextflow run main.nf \
    -profile docker \
    --samplesheet /path/to/samplesheet.csv \
    --config /path/to/config.yaml \
    --outdir results/docker_run
```

If your `samplesheet.csv` references absolute host paths outside the workflow launch directory, create a small config override (`mount.config` containing `docker.runOptions = '-v /data:/data'`) and pass `-c mount.config`, or use paths relative to `samplesheet.csv`.

---

## 6. Singularity / Apptainer Execution (`-profile singularity`)

Build the Singularity image from `Singularity.def`:

```bash
singularity build pathotx-bench.sif Singularity.def
```

Point `PATHOTX_SIF` to the image (defaults to `pathotx-bench.sif`). Any defined model cache environment variables (`HF_HOME`, `TORCH_HOME`, `TIMM_CACHE_DIR`, `XDG_CACHE_HOME`) are automatically bound into the container, and GPU tasks receive `--nv`:

```bash
export PATHOTX_SIF=/path/to/pathotx-bench.sif
export HF_HOME=/shared/caches/huggingface
export TORCH_HOME=/shared/caches/torch

nextflow run main.nf \
    -profile singularity \
    --samplesheet /path/to/samplesheet.csv \
    --config /path/to/config.yaml \
    --outdir results/singularity_run
```

---

## 7. SLURM HPC Execution (`-profile slurm`)

Combine `-profile slurm` with `-profile singularity` (or run directly against a cluster Conda/venv `PATH`) to submit CPU and GPU tasks to SLURM with automatic retry-on-failure (`maxRetries = 2`, scaling memory with `task.attempt`):

```bash
export PATHOTX_SIF=/shared/containers/pathotx-bench.sif

nextflow run main.nf \
    -profile slurm,singularity \
    --samplesheet /shared/cohort/samplesheet.csv \
    --config /shared/cohort/config.yaml \
    --outdir /shared/results/cohort_run \
    -resume
```

Default queue names in `conf/slurm.config` are `cpu` and `gpu` (`--gres=gpu:1` on `gpu_extract` and `gpu_train` labels). Override cluster-specific partition names by supplying a small site override file with `-c cluster.config`.

---

## 8. Output Directory Layout

```text
<outdir>/
├── validation.json                # Samplesheet & config validation summary
├── splits_out/                    # Patient-disjoint train/val/test splits & split_summary.json
├── prepared_expr/                 # Transformed expression_matrix.tsv & train-selected gene_metadata.csv
├── bags_out/                      # Canonical <slide_id>.h5 patch bags + extraction_summary.json
├── bag_stats.json                 # Train-only patch-level feature mean and std
├── preds/                         # Per-model *_gene_evaluations.csv, *_test_predictions.npz & checkpoints/*.pt
├── audit/                         # audit_summary.json & paired_wilcoxon_tests.csv
├── biology/                       # biology_summary.json, domain_evaluations.csv & hallmark_enrichment.csv
├── subtypes/                      # subtype_summary.json & subtype_calls.csv (when --template_tsv or synthetic)
└── report/                        # Consolidated benchmark_report.{json,md,html}
```
