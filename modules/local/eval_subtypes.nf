process EVAL_SUBTYPES {
    tag "ntp"
    label 'cpu_low'

    publishDir "${params.outdir}", mode: 'copy'

    input:
    path expr_dir
    path template_tsv
    path pred_files, stageAs: 'preds/*'
    path audit_dir
    val n_perm
    val seed

    output:
    path "subtypes", emit: subtype_dir

    script:
    """
    pathotx subtype \\
        --expr-dir ${expr_dir} \\
        --template-tsv ${template_tsv} \\
        --preds-dir preds \\
        --n-perm ${n_perm} \\
        --seed ${seed} \\
        --out-dir subtypes
    """
}
