nextflow.enable.dsl = 2

include { PATHOTX_BENCH } from './workflows/pathotx_bench'

def helpMessage() {
    log.info """
    ==========================================================================
      PathoTx-Bench : Tissue-Agnostic WSI-to-Transcriptomics Workflow
    ==========================================================================
    Usage:
      nextflow run main.nf -profile test --outdir results/test_run
      nextflow run main.nf -profile local --samplesheet cohort.csv --config bench.yaml --outdir results/cohort_run

    Options:
      --samplesheet           Path to universal samplesheet.csv (required unless --synthetic_demo true)
      --config                Path to benchmark config YAML (optional)
      --outdir                Output directory (default: ${params.outdir})
      --backbone              Override feature extractor backbone (e.g. synthetic, resnet50, phikon)
      --models                Comma-separated deep model list (or 'all' / 'none')
      --template_tsv          Optional (gene_id, subtype_class) TSV for NTP subtype evaluation
      --synthetic_demo        Generate and run a deterministic multi-tissue synthetic cohort (default: ${params.synthetic_demo})
      --n_synthetic_patients  Number of synthetic patients when --synthetic_demo true (default: ${params.n_synthetic_patients})
      --help                  Show this message and exit

    Profiles:
      local                   Execute directly using pathotx on PATH
      test                    Fast end-to-end synthetic smoke run (<60s on CPU)
      docker                  Run processes inside Docker container (pathotx-bench:latest)
      singularity             Run processes inside Singularity/Apptainer container (\$PATHOTX_SIF)
      slurm                   Submit CPU/GPU jobs via SLURM executor with automatic retries
    """.stripIndent()
}

workflow {
    if (params.help) {
        helpMessage()
        exit 0
    }

    PATHOTX_BENCH()
}
