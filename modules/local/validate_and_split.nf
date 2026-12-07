process VALIDATE_AND_SPLIT {
    tag "${samplesheet.baseName}"
    label 'cpu_low'

    publishDir "${params.outdir}", mode: 'copy'

    input:
    path samplesheet
    path config
    path cohort_assets

    output:
    path "validation.json", emit: validation_json
    path "splits_out",      emit: splits_dir

    script:
    def cfg_flag = config ? "--config ${config}" : ""
    """
    pathotx validate \\
        --samplesheet ${samplesheet} \\
        ${cfg_flag} \\
        --out validation.json

    pathotx split \\
        --samplesheet ${samplesheet} \\
        ${cfg_flag} \\
        --out-dir splits_out
    """
}
