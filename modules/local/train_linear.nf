process TRAIN_LINEAR {
    tag "linear_baselines"
    label 'cpu_high'

    publishDir "${params.outdir}/preds",
        mode: 'copy',
        saveAs: { fn -> fn.replaceFirst(/^preds_linear\//, '') }

    input:
    path splits_dir
    path expr_dir
    path bags_dir
    path bag_stats
    path config

    output:
    path "preds_linear/*_gene_evaluations.csv",       emit: eval_csvs
    path "preds_linear/*_test_predictions.npz",       emit: pred_npzs
    path "preds_linear/linear_baselines_results.json", emit: summary

    script:
    def cfg_flag = config ? "--config ${config}" : ""
    """
    pathotx train-linear \\
        --splits-dir ${splits_dir} \\
        --expr-dir ${expr_dir} \\
        --bags-dir ${bags_dir} \\
        --bag-stats ${bag_stats} \\
        ${cfg_flag} \\
        --out-dir preds_linear
    """
}
