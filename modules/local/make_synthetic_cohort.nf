process MAKE_SYNTHETIC_COHORT {
    tag "n=${n_patients}"
    label 'cpu_low'

    publishDir "${params.outdir}/synthetic_cohort",
        mode: 'copy',
        saveAs: { fn -> fn.replaceFirst(/^synthetic_cohort\//, '') }

    input:
    val n_patients
    val seed

    output:
    path "synthetic_cohort/samplesheet.csv",  emit: samplesheet
    path "synthetic_cohort/config.yaml",      emit: config
    path "synthetic_cohort/templates.tsv",    emit: template_tsv
    path "synthetic_cohort/slides",           emit: slides_dir
    path "synthetic_cohort/expression.tsv",   emit: expr_matrix

    script:
    """
    pathotx make-synthetic \\
        --out-dir synthetic_cohort \\
        --n-patients ${n_patients} \\
        --seed ${seed}
    """
}
