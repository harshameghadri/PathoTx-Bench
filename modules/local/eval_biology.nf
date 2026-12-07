process EVAL_BIOLOGY {
    tag "6_domains"
    label 'cpu_low'

    publishDir "${params.outdir}", mode: 'copy'

    input:
    path expr_dir
    path pred_files, stageAs: 'preds/*'
    path config
    path audit_dir

    output:
    path "biology", emit: biology_dir

    script:
    def cfg_flag = config ? "--config ${config}" : ""
    """
    pathotx biology \\
        --expr-dir ${expr_dir} \\
        --preds-dir preds \\
        ${cfg_flag} \\
        --out-dir biology
    """
}
