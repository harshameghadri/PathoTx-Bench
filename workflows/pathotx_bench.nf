nextflow.enable.dsl = 2

include { MAKE_SYNTHETIC_COHORT } from '../modules/local/make_synthetic_cohort'
include { VALIDATE_AND_SPLIT    } from '../modules/local/validate_and_split'
include { PREPARE_EXPRESSION    } from '../modules/local/prepare_expression'
include { EXTRACT_FEATURES      } from '../modules/local/extract_features'
include { COMPUTE_BAG_STATS     } from '../modules/local/compute_bag_stats'
include { TRAIN_LINEAR          } from '../modules/local/train_linear'
include { TRAIN_DEEP            } from '../modules/local/train_deep'
include { AUDIT_AND_TRANSFER    } from '../modules/local/audit_and_transfer'
include { EVAL_BIOLOGY          } from '../modules/local/eval_biology'
include { EVAL_SUBTYPES         } from '../modules/local/eval_subtypes'
include { BUILD_REPORT          } from '../modules/local/build_report'

def resolveDeepModels(modelsParam, defaultDeepModels) {
    def allDeep = [
        'gated_attention_mil',
        'foundation_lora_adapter',
        'patch_gcn_network',
        'edge_aware_transformer',
        'm2ost_transformer',
        'cross_modal_transformer',
    ]
    if (modelsParam == null || modelsParam.toString().trim() == '') {
        return (defaultDeepModels ?: []) as List
    }
    def rawList = (modelsParam instanceof List)
        ? modelsParam.collect { it.toString().trim() }.findAll { it }
        : modelsParam.toString().split(',').collect { it.trim() }.findAll { it }
    if (rawList.size() == 1 && rawList[0].toLowerCase() == 'all') {
        return allDeep
    }
    if (rawList.size() == 1 && (rawList[0].toLowerCase() in ['none', 'linear_only'])) {
        return []
    }
    def invalid = rawList.findAll { !(it in allDeep) }
    if (invalid) {
        error "Unsupported deep model(s) in --models: ${invalid}. Valid options: ${allDeep}, 'all', or 'none'."
    }
    return rawList.unique()
}

def parseCsvLine(String line) {
    def fields = []
    def cur = new StringBuilder()
    def inQuotes = false
    line.toList().each { ch ->
        if (ch == '"') {
            inQuotes = !inQuotes
        } else if (ch == ',' && !inQuotes) {
            fields.add(cur.toString().trim())
            cur.setLength(0)
        } else {
            cur.append(ch)
        }
    }
    fields.add(cur.toString().trim())
    return fields
}

def addRelativeAsset(baseDir, String rawPath, assets, seenNames) {
    if (!rawPath) return
    def cleaned = rawPath.trim().replaceFirst(/^\.\//, '')
    if (!cleaned || cleaned.startsWith('/') || cleaned.startsWith('..')) return
    def firstPart = cleaned.split('/')[0]
    if (!firstPart || firstPart == '.' || seenNames.contains(firstPart)) return
    def candidate = baseDir.resolve(firstPart)
    if (java.nio.file.Files.exists(candidate)) {
        assets.add(file(candidate))
        seenNames.add(firstPart)
    }
}

def collectCohortAssets(ssFile, cfgFile) {
    def assets = []
    def seenNames = [
        ssFile.name,
        cfgFile ? cfgFile.name : null,
        'splits_out',
        'prepared_expr',
        'bags_out',
        'validation.json',
        'audit',
        'biology',
        'subtypes',
        'report',
    ].findAll { it != null } as Set

    def lines = ssFile.readLines()
    if (lines.size() > 1) {
        def headers = parseCsvLine(lines[0])
        def slideIdx = headers.indexOf('slide_path')
        def exprIdx = headers.indexOf('expr_path')
        lines.drop(1).each { line ->
            if (line?.trim()) {
                def cols = parseCsvLine(line)
                if (slideIdx >= 0 && slideIdx < cols.size()) {
                    addRelativeAsset(ssFile.parent, cols[slideIdx], assets, seenNames)
                }
                if (exprIdx >= 0 && exprIdx < cols.size()) {
                    addRelativeAsset(ssFile.parent, cols[exprIdx], assets, seenNames)
                }
            }
        }
    }

    if (cfgFile != null) {
        try {
            def yamlCfg = new groovy.yaml.YamlSlurper().parseText(cfgFile.text)
            if (yamlCfg instanceof Map) {
                def exprMat = yamlCfg?.expression?.expr_matrix ?: yamlCfg?.expr_matrix
                if (exprMat instanceof String) {
                    addRelativeAsset(cfgFile.parent, exprMat, assets, seenNames)
                }
            }
        } catch (Exception ignored) {
            // Fall back to direct path resolution if custom YAML cannot be slurped
        }
    }

    return assets.sort { a, b -> a.name <=> b.name }
}

workflow PATHOTX_BENCH {
    main:
    if (params.synthetic_demo) {
        MAKE_SYNTHETIC_COHORT(params.n_synthetic_patients, params.synthetic_seed)
        ch_samplesheet  = MAKE_SYNTHETIC_COHORT.out.samplesheet
        ch_config       = MAKE_SYNTHETIC_COHORT.out.config
        ch_template_tsv = MAKE_SYNTHETIC_COHORT.out.template_tsv
        ch_assets       = MAKE_SYNTHETIC_COHORT.out.slides_dir
            .mix(MAKE_SYNTHETIC_COHORT.out.expr_matrix)
            .toSortedList { a, b -> a.name <=> b.name }
    } else {
        if (!params.samplesheet) {
            error "Missing required parameter: --samplesheet (or pass --synthetic_demo true / -profile test)"
        }
        def ssFile = file(params.samplesheet, checkIfExists: true)
        def cfgFile = params.config ? file(params.config, checkIfExists: true) : null
        ch_samplesheet  = Channel.value(ssFile)
        ch_config       = cfgFile ? Channel.value(cfgFile) : Channel.value([])
        ch_template_tsv = params.template_tsv ? Channel.value(file(params.template_tsv, checkIfExists: true)) : Channel.value([])
        ch_assets       = Channel.value(collectCohortAssets(ssFile, cfgFile))
    }

    VALIDATE_AND_SPLIT(
        ch_samplesheet,
        ch_config,
        ch_assets
    )
    ch_validation_json = VALIDATE_AND_SPLIT.out.validation_json
    ch_splits_dir      = VALIDATE_AND_SPLIT.out.splits_dir

    PREPARE_EXPRESSION(
        ch_samplesheet,
        ch_splits_dir,
        ch_config,
        ch_assets
    )
    ch_expr_dir = PREPARE_EXPRESSION.out.expr_dir

    EXTRACT_FEATURES(
        ch_samplesheet,
        ch_config,
        params.backbone ?: '',
        ch_validation_json,
        ch_assets
    )
    ch_bags_dir = EXTRACT_FEATURES.out.bags_dir

    COMPUTE_BAG_STATS(
        ch_samplesheet,
        ch_splits_dir,
        ch_bags_dir
    )
    ch_bag_stats = COMPUTE_BAG_STATS.out.bag_stats

    TRAIN_LINEAR(
        ch_splits_dir,
        ch_expr_dir,
        ch_bags_dir,
        ch_bag_stats,
        ch_config
    )

    def deepModelsList = resolveDeepModels(params.models, params.deep_models)
    ch_deep_models = Channel.fromList(deepModelsList)

    TRAIN_DEEP(
        ch_deep_models,
        ch_splits_dir,
        ch_expr_dir,
        ch_bags_dir,
        ch_bag_stats,
        ch_config
    )

    ch_all_preds = TRAIN_LINEAR.out.eval_csvs
        .mix(TRAIN_LINEAR.out.pred_npzs)
        .mix(TRAIN_DEEP.out.eval_csvs)
        .mix(TRAIN_DEEP.out.pred_npzs)
        .flatten()
        .toSortedList { a, b -> a.name <=> b.name }

    AUDIT_AND_TRANSFER(
        ch_splits_dir,
        ch_expr_dir,
        ch_all_preds,
        ch_samplesheet
    )
    ch_audit_dir = AUDIT_AND_TRANSFER.out.audit_dir

    EVAL_BIOLOGY(
        ch_expr_dir,
        ch_all_preds,
        ch_config,
        ch_audit_dir
    )
    ch_biology_dir = EVAL_BIOLOGY.out.biology_dir

    if (params.synthetic_demo || params.template_tsv) {
        EVAL_SUBTYPES(
            ch_expr_dir,
            ch_template_tsv,
            ch_all_preds,
            ch_audit_dir,
            params.n_perm,
            params.seed
        )
        ch_subtype_dir = EVAL_SUBTYPES.out.subtype_dir
    } else {
        ch_subtype_dir = Channel.value([])
    }

    BUILD_REPORT(
        ch_audit_dir,
        ch_biology_dir,
        ch_subtype_dir
    )

    emit:
    report_dir = BUILD_REPORT.out.report_dir
}
