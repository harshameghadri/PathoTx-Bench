process TRAIN_DEEP {
    tag "${model_name}"
    label 'gpu_train'

    publishDir "${params.outdir}/preds",
        mode: 'copy',
        saveAs: { fn -> fn.replaceFirst(/^preds_deep\//, '') }

    input:
    val model_name
    path splits_dir
    path expr_dir
    path bags_dir
    path bag_stats
    path config

    output:
    path "preds_deep/${model_name}*_gene_evaluations.csv", emit: eval_csvs
    path "preds_deep/${model_name}*_test_predictions.npz", emit: pred_npzs
    path "preds_deep/${model_name}_summary.json",          emit: summary
    path "preds_deep/checkpoints/${model_name}.pt",        emit: checkpoint

    script:
    def cfg_flag = config ? "--config ${config}" : ""
    """
    pathotx train-deep \\
        --model ${model_name} \\
        --splits-dir ${splits_dir} \\
        --expr-dir ${expr_dir} \\
        --bags-dir ${bags_dir} \\
        --bag-stats ${bag_stats} \\
        ${cfg_flag} \\
        --out-dir preds_deep
    """
}
