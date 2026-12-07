"""
Command-line interface for PathoTx-Bench (13 modular tissue-agnostic subcommands).
"""

from __future__ import annotations

import argparse
import json
import logging
from typing import Optional, Sequence

from pathotx import __version__
from pathotx._constants import DEEP_MODEL_NAMES


def build_parser() -> argparse.ArgumentParser:
    """Construct the top-level ``pathotx`` CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="pathotx",
        description="PathoTx-Bench: Tissue-agnostic computational pathology to transcriptomics benchmark.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("--verbose", action="store_true", help="Enable verbose debug logging.")

    sub = parser.add_subparsers(dest="command", required=True)

    # 1. validate
    p_val = sub.add_parser("validate", help="Validate universal samplesheet.csv and config YAML.")
    p_val.add_argument("--samplesheet", required=True, help="Path to samplesheet.csv.")
    p_val.add_argument("--config", default=None, help="Path to benchmark config YAML.")
    p_val.add_argument("--out", required=True, help="Output validation JSON path.")

    # 2. split
    p_spl = sub.add_parser("split", help="Create patient-disjoint stratified train/val/test splits.")
    p_spl.add_argument("--samplesheet", required=True, help="Path to samplesheet.csv.")
    p_spl.add_argument("--config", default=None, help="Path to benchmark config YAML.")
    p_spl.add_argument("--out-dir", required=True, help="Output splits directory.")

    # 3. prepare-expr
    p_exp = sub.add_parser("prepare-expr", help="Ingest, transform, and select train-only variable genes.")
    p_exp.add_argument("--samplesheet", required=True, help="Path to samplesheet.csv.")
    p_exp.add_argument("--splits-dir", required=True, help="Directory with split outputs.")
    p_exp.add_argument("--config", default=None, help="Path to benchmark config YAML.")
    p_exp.add_argument("--out-dir", required=True, help="Output prepared expression directory.")

    # 4. extract
    p_ext = sub.add_parser("extract", help="Extract canonical HDF5 patch feature bags from WSIs.")
    p_ext.add_argument("--samplesheet", required=True, help="Path to samplesheet.csv.")
    p_ext.add_argument("--config", default=None, help="Path to benchmark config YAML.")
    p_ext.add_argument("--out-dir", required=True, help="Output directory for .h5 bags.")
    p_ext.add_argument("--backbone", default=None, help="Feature backbone (synthetic, resnet50, phikon, ...).")
    p_ext.add_argument("--slide-ids", nargs="+", default=None, help="Optional subset of slide_ids or path to list.")

    # 5. bag-stats
    p_bs = sub.add_parser("bag-stats", help="Compute train-only patch-level feature mean and std.")
    p_bs.add_argument("--samplesheet", required=True, help="Path to samplesheet.csv.")
    p_bs.add_argument("--splits-dir", required=True, help="Directory with split outputs.")
    p_bs.add_argument("--bags-dir", required=True, help="Directory containing .h5 slide bags.")
    p_bs.add_argument("--out", required=True, help="Output JSON path for train bag statistics.")

    # 6. train-linear
    p_tl = sub.add_parser("train-linear", help="Train and evaluate canonical linear baselines.")
    p_tl.add_argument("--splits-dir", required=True, help="Directory with split outputs.")
    p_tl.add_argument("--expr-dir", required=True, help="Directory with prepared expression matrix.")
    p_tl.add_argument("--bags-dir", required=True, help="Directory containing .h5 slide bags.")
    p_tl.add_argument("--bag-stats", required=True, help="Path to train bag-stats JSON.")
    p_tl.add_argument("--config", default=None, help="Path to benchmark config YAML.")
    p_tl.add_argument("--out-dir", required=True, help="Output predictions & evaluations directory.")

    # 7. train-deep
    p_td = sub.add_parser("train-deep", help="Train and evaluate a canonical deep MIL/Spatial model.")
    p_td.add_argument("--model", required=True, choices=list(DEEP_MODEL_NAMES), help="Deep architecture name.")
    p_td.add_argument("--splits-dir", required=True, help="Directory with split outputs.")
    p_td.add_argument("--expr-dir", required=True, help="Directory with prepared expression matrix.")
    p_td.add_argument("--bags-dir", required=True, help="Directory containing .h5 slide bags.")
    p_td.add_argument("--bag-stats", required=True, help="Path to train bag-stats JSON.")
    p_td.add_argument("--config", default=None, help="Path to benchmark config YAML.")
    p_td.add_argument("--out-dir", required=True, help="Output predictions & checkpoints directory.")

    # 8. audit
    p_aud = sub.add_parser("audit", help="Run Wilcoxon, site, cross-modality, and 50/50 ensemble audits.")
    p_aud.add_argument("--splits-dir", required=True, help="Directory with split outputs.")
    p_aud.add_argument("--expr-dir", required=True, help="Directory with prepared expression matrix.")
    p_aud.add_argument("--preds-dir", required=True, help="Directory with model predictions & CSVs.")
    p_aud.add_argument("--samplesheet", required=True, help="Path to samplesheet.csv.")
    p_aud.add_argument("--out-dir", required=True, help="Output audit directory.")

    # 9. biology
    p_bio = sub.add_parser("biology", help="Evaluate 6-domain biological composites with BH-FDR & Hallmarks.")
    p_bio.add_argument("--expr-dir", required=True, help="Directory with prepared expression matrix.")
    p_bio.add_argument("--preds-dir", required=True, help="Directory with model predictions & CSVs.")
    p_bio.add_argument("--config", default=None, help="Path to benchmark config YAML.")
    p_bio.add_argument("--out-dir", required=True, help="Output biology summary directory.")

    # 10. subtype
    p_sub = sub.add_parser("subtype", help="Run generic multi-hot Nearest Template Prediction (NTP).")
    p_sub.add_argument("--expr-dir", required=True, help="Directory with prepared expression matrix.")
    p_sub.add_argument("--template-tsv", required=True, help="Path to (gene_id, subtype_class) template TSV.")
    p_sub.add_argument("--out-dir", required=True, help="Output subtype directory.")
    p_sub.add_argument("--preds-dir", default=None, help="Optional directory with predicted test expressions.")
    p_sub.add_argument("--n-perm", type=int, default=1000, help="Number of NTP row permutations.")
    p_sub.add_argument("--fdr-threshold", type=float, default=0.05, help="FDR threshold for subtype calling.")
    p_sub.add_argument("--seed", type=int, default=42, help="Random seed.")

    # 11. report
    p_rep = sub.add_parser("report", help="Generate consolidated JSON, Markdown, and HTML benchmark reports.")
    p_rep.add_argument("--audit-dir", required=True, help="Directory with audit_summary.json.")
    p_rep.add_argument("--biology-dir", required=True, help="Directory with biology_summary.json.")
    p_rep.add_argument("--out-dir", required=True, help="Output report directory.")
    p_rep.add_argument("--subtype-dir", default=None, help="Optional directory with subtype_summary.json.")

    # 12. import-tcga
    p_tcga = sub.add_parser("import-tcga", help="Convert TCGA/GDC mapping CSV to universal samplesheet.csv.")
    p_tcga.add_argument("--mapping-csv", required=True, help="Path to TCGA/GDC mapping CSV.")
    p_tcga.add_argument("--wsi-dir", required=True, help="Directory containing TCGA WSI files.")
    p_tcga.add_argument("--expr-dir", required=True, help="Directory containing TCGA RNA-seq TSV files.")
    p_tcga.add_argument("--out", required=True, help="Output universal samplesheet.csv path.")
    p_tcga.add_argument("--cohort-id", default="tcga", help="Cohort identifier tag.")
    p_tcga.add_argument("--tissue-type", default="tcga", help="Tissue type tag.")
    p_tcga.add_argument("--skip-missing", action="store_true", help="Skip missing files instead of failing fast.")

    # 13. make-synthetic
    p_syn = sub.add_parser("make-synthetic", help="Generate a fast deterministic multi-tissue synthetic cohort.")
    p_syn.add_argument("--out-dir", required=True, help="Output directory for synthetic dataset.")
    p_syn.add_argument("--n-patients", type=int, default=12, help="Number of synthetic patients.")
    p_syn.add_argument("--seed", type=int, default=42, help="Random seed.")

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Entry point for the ``pathotx`` CLI."""
    parser = build_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s - [%(levelname)s] - %(message)s",
    )

    # Deferred import keeps `--help` / `--version` instantaneous and dependency-light
    from pathotx import pipeline

    cmd = args.command
    if cmd == "validate":
        res = pipeline.run_validate(args.samplesheet, args.config, args.out)
    elif cmd == "split":
        res = pipeline.run_split(args.samplesheet, args.config, args.out_dir)
    elif cmd == "prepare-expr":
        res = pipeline.run_prepare_expr(args.samplesheet, args.splits_dir, args.config, args.out_dir)
    elif cmd == "extract":
        res = pipeline.run_extract(
            args.samplesheet, args.config, args.out_dir, backbone=args.backbone, slide_ids=args.slide_ids
        )
    elif cmd == "bag-stats":
        res = pipeline.run_bag_stats(args.samplesheet, args.splits_dir, args.bags_dir, args.out)
    elif cmd == "train-linear":
        res = pipeline.run_train_linear(
            args.splits_dir, args.expr_dir, args.bags_dir, args.bag_stats, args.config, args.out_dir
        )
    elif cmd == "train-deep":
        res = pipeline.run_train_deep(
            args.model, args.splits_dir, args.expr_dir, args.bags_dir, args.bag_stats, args.config, args.out_dir
        )
    elif cmd == "audit":
        res = pipeline.run_audit(args.splits_dir, args.expr_dir, args.preds_dir, args.samplesheet, args.out_dir)
    elif cmd == "biology":
        res = pipeline.run_biology(args.expr_dir, args.preds_dir, args.config, args.out_dir)
    elif cmd == "subtype":
        res = pipeline.run_subtype(
            args.expr_dir,
            args.template_tsv,
            args.out_dir,
            preds_dir=args.preds_dir,
            n_perm=args.n_perm,
            fdr_threshold=args.fdr_threshold,
            seed=args.seed,
        )
    elif cmd == "report":
        res = pipeline.run_report(args.audit_dir, args.biology_dir, args.out_dir, subtype_dir=args.subtype_dir)
    elif cmd == "import-tcga":
        df = pipeline.run_import_tcga(
            args.mapping_csv,
            args.wsi_dir,
            args.expr_dir,
            args.out,
            cohort_id=args.cohort_id,
            tissue_type=args.tissue_type,
            skip_missing=args.skip_missing,
        )
        res = {"out": str(args.out), "n_rows": int(len(df))}
    elif cmd == "make-synthetic":
        res = pipeline.run_make_synthetic(args.out_dir, n_patients=args.n_patients, seed=args.seed)
    else:
        parser.error(f"Unknown command: {cmd}")
        return 2

    if args.verbose:
        print(json.dumps(res, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
