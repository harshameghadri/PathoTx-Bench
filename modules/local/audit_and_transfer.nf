process AUDIT_AND_TRANSFER {
    tag "${samplesheet.baseName}"
    label 'cpu_low'

    publishDir "${params.outdir}", mode: 'copy'

    input:
    path splits_dir
    path expr_dir
    path pred_files, stageAs: 'preds/*'
    path samplesheet

    output:
    path "audit", emit: audit_dir

    script:
    """
    pathotx audit \\
        --splits-dir ${splits_dir} \\
        --expr-dir ${expr_dir} \\
        --preds-dir preds \\
        --samplesheet ${samplesheet} \\
        --out-dir audit
    """
}
