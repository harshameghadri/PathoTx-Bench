process BUILD_REPORT {
    tag "report"
    label 'cpu_low'

    publishDir "${params.outdir}", mode: 'copy'

    input:
    path audit_dir
    path biology_dir
    path subtype_dir

    output:
    path "report", emit: report_dir

    script:
    def sub_flag = subtype_dir ? "--subtype-dir ${subtype_dir}" : ""
    """
    pathotx report \\
        --audit-dir ${audit_dir} \\
        --biology-dir ${biology_dir} \\
        ${sub_flag} \\
        --out-dir report
    """
}
