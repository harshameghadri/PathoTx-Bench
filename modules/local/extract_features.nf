process EXTRACT_FEATURES {
    tag "${backbone ?: 'config'}"
    label 'gpu_extract'

    publishDir "${params.outdir}", mode: 'copy'

    input:
    path samplesheet
    path config
    val backbone
    path validation_json
    path cohort_assets

    output:
    path "bags_out", emit: bags_dir

    script:
    def cfg_flag = config ? "--config ${config}" : ""
    def bb_flag  = backbone ? "--backbone ${backbone}" : ""
    """
    pathotx extract \\
        --samplesheet ${samplesheet} \\
        ${cfg_flag} \\
        ${bb_flag} \\
        --out-dir bags_out
    """
}
