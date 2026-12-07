process COMPUTE_BAG_STATS {
    tag "${samplesheet.baseName}"
    label 'cpu_low'

    publishDir "${params.outdir}", mode: 'copy'

    input:
    path samplesheet
    path splits_dir
    path bags_dir

    output:
    path "bag_stats.json", emit: bag_stats

    script:
    """
    pathotx bag-stats \\
        --samplesheet ${samplesheet} \\
        --splits-dir ${splits_dir} \\
        --bags-dir ${bags_dir} \\
        --out bag_stats.json
    """
}
