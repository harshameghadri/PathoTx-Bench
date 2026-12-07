process PREPARE_EXPRESSION {
    tag "${samplesheet.baseName}"
    label 'cpu_low'

    publishDir "${params.outdir}", mode: 'copy'

    input:
    path samplesheet
    path splits_dir
    path config
    path cohort_assets

    output:
    path "prepared_expr", emit: expr_dir

    script:
    def cfg_flag = config ? "--config ${config}" : ""
    """
    pathotx prepare-expr \\
        --samplesheet ${samplesheet} \\
        --splits-dir ${splits_dir} \\
        ${cfg_flag} \\
        --out-dir prepared_expr
    """
}
