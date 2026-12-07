#!/usr/bin/env python3
"""
Pair WSI images with expression data based on TCGA barcodes.

Usage:
  python pair_samples.py --wsi-manifests manifests/*_wsi_manifest.csv --expr-manifests manifests/*_expr_manifest.json --out data/paired_samples.csv
"""

import argparse
import pandas as pd
import json
import os
import logging
from pathlib import Path
import glob

try:
    from .utils import get_tcga_barcode
except ImportError:
    try:
        from utils import get_tcga_barcode
    except ImportError:
        import sys
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from utils import get_tcga_barcode

def setup_logging():
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    return logging.getLogger(__name__)

def extract_tcga_barcode(identifier, logger=None):
    """Extract standardized 12-char TCGA patient barcode (TCGA-XX-XXXX) without fabricating from UUIDs."""
    return get_tcga_barcode(identifier)

def _extract_row_wsi_barcode(row):
    """Extract standardized TCGA patient barcode from WSI manifest row safely."""
    for col in ('barcode', 'patient_id', 'patient_barcode', 'wsi_sample_barcode', 'submitter_id', 'wsi_filename', 'file_name'):
        if col in row.index:
            val = row[col]
            if pd.notna(val) and str(val).strip():
                bc = get_tcga_barcode(val)
                if bc:
                    return bc
    return None

def load_wsi_manifest(path, logger):
    """Load WSI manifest CSV file."""
    try:
        df = pd.read_csv(path)
        logger.info(f"Loaded WSI manifest: {path} ({len(df)} entries)")
        
        # Standardize barcode using canonical 12-char TCGA-XX-XXXX extractor
        df['standard_barcode'] = df.apply(_extract_row_wsi_barcode, axis=1)
        
        # Remove entries without valid barcodes
        df = df.dropna(subset=['standard_barcode'])
        df = df[df['standard_barcode'] != '']
        
        logger.info(f"After barcode standardization: {len(df)} entries")
        return df
        
    except Exception as e:
        logger.error(f"Error loading WSI manifest {path}: {e}")
        return pd.DataFrame()

def load_expr_manifest(path, logger):
    """Load expression manifest JSON file."""
    try:
        with open(path, 'r') as f:
            data = json.load(f)
        
        files = data.get('files', [])
        logger.info(f"Loaded expression manifest: {path} ({len(files)} files)")
        
        # Convert to DataFrame
        records = []
        for file_info in files:
            # Extract barcode from filename (returns None for UUID filenames)
            filename = file_info.get('file_name', '')
            barcode = extract_tcga_barcode(filename, logger)
            sample_type = ''
            case_id = ''
            
            cases = file_info.get('cases') or []
            if cases:
                case = cases[0]
                case_id = case.get('case_id', '')
                samples = case.get('samples') or []
                if samples:
                    sample = samples[0]
                    sample_type = sample.get('sample_type', '') or ''
                    if not barcode:
                        barcode = extract_tcga_barcode(sample.get('submitter_id', ''), logger)
                if not barcode:
                    barcode = extract_tcga_barcode(case.get('submitter_id', ''), logger)
            
            if barcode:
                records.append({
                    'file_id': file_info.get('file_id', ''),
                    'file_name': filename,
                    'file_size': file_info.get('file_size', 0),
                    'md5sum': file_info.get('md5sum', ''),
                    'standard_barcode': barcode,
                    'sample_type_rna': sample_type,
                    'case_id': case_id
                })
        
        df = pd.DataFrame(records)
        logger.info(f"After barcode extraction: {len(df)} expression files")
        return df
        
    except Exception as e:
        logger.error(f"Error loading expression manifest {path}: {e}")
        return pd.DataFrame()

def pair_samples(wsi_df, expr_df, logger):
    """Pair WSI and expression data based on TCGA barcodes and matching sample types."""
    logger.info("Pairing WSI and expression data...")
    
    wsi_work = wsi_df.copy()
    expr_work = expr_df.copy()
    
    # Normalize sample type column names when present
    if 'sample_type_wsi' not in wsi_work.columns and 'sample_type' in wsi_work.columns:
        wsi_work['sample_type_wsi'] = wsi_work['sample_type']
    if 'sample_type_rna' not in expr_work.columns and 'sample_type' in expr_work.columns:
        expr_work['sample_type_rna'] = expr_work['sample_type']
    
    logger.info(f"Unique WSI patients: {wsi_work['standard_barcode'].nunique()}")
    logger.info(f"Unique expression patients: {expr_work['standard_barcode'].nunique()}")
    
    # Inner join on patient barcode before filtering sample types so tumor WSI isn't shadowed by normal WSI
    paired = pd.merge(
        wsi_work, expr_work,
        on='standard_barcode',
        how='inner',
        suffixes=('_wsi', '_expr')
    )
    
    # Enforce sample_type_wsi == sample_type_rna when sample types exist
    if 'sample_type_wsi' in paired.columns and 'sample_type_rna' in paired.columns:
        wsi_st = paired['sample_type_wsi'].fillna('').astype(str).str.strip()
        rna_st = paired['sample_type_rna'].fillna('').astype(str).str.strip()
        both_present = (wsi_st != '') & (rna_st != '')
        if both_present.any():
            paired = paired[(~both_present) | (wsi_st == rna_st)]
    
    paired = paired.drop_duplicates(subset=['standard_barcode']).reset_index(drop=True)
    
    logger.info(f"Successfully paired: {len(paired)} samples")
    
    if len(paired) == 0:
        logger.warning("No samples could be paired!")
        logger.info("Sample WSI barcodes:")
        logger.info(list(wsi_df['standard_barcode'].head(10)))
        logger.info("Sample expression barcodes:")
        logger.info(list(expr_df['standard_barcode'].head(10)))
    
    return paired

def validate_paired_data(paired_df, logger):
    """Validate the paired data quality."""
    logger.info("Validating paired data...")
    
    # Check for missing files
    missing_wsi = 0
    missing_expr = 0
    
    for _, row in paired_df.iterrows():
        # Check if WSI file exists (if we have file paths)
        if 'wsi_file_path' in row and row['wsi_file_path']:
            if not os.path.exists(row['wsi_file_path']):
                missing_wsi += 1
        
        # Check if expression file exists (if we have file paths)
        if 'expr_file_path' in row and row['expr_file_path']:
            if not os.path.exists(row['expr_file_path']):
                missing_expr += 1
    
    if missing_wsi > 0:
        logger.warning(f"{missing_wsi} WSI files are missing from disk")
    
    if missing_expr > 0:
        logger.warning(f"{missing_expr} expression files are missing from disk")
    
    # Check barcode format consistency
    barcode_lengths = paired_df['standard_barcode'].str.len()
    if barcode_lengths.nunique() > 1:
        logger.warning(f"Inconsistent barcode lengths: {barcode_lengths.unique()}")
    
    logger.info("Validation completed")

def main():
    parser = argparse.ArgumentParser(description="Pair WSI and expression data")
    parser.add_argument("--wsi-manifests", nargs='+', required=True, 
                        help="WSI manifest CSV files")
    parser.add_argument("--expr-manifests", nargs='+', required=True,
                        help="Expression manifest JSON files")
    parser.add_argument("--out", required=True, help="Output paired CSV file")
    parser.add_argument("--validate", action="store_true", 
                        help="Validate file existence")
    
    args = parser.parse_args()
    logger = setup_logging()
    
    # Load all WSI manifests
    wsi_dfs = []
    for manifest_path in args.wsi_manifests:
        # Handle glob patterns
        if '*' in manifest_path:
            files = glob.glob(manifest_path)
            for file_path in files:
                df = load_wsi_manifest(file_path, logger)
                if not df.empty:
                    wsi_dfs.append(df)
        else:
            df = load_wsi_manifest(manifest_path, logger)
            if not df.empty:
                wsi_dfs.append(df)
    
    if not wsi_dfs:
        logger.error("No WSI manifests loaded successfully")
        return 1
    
    wsi_df = pd.concat(wsi_dfs, ignore_index=True)
    
    # Load all expression manifests
    expr_dfs = []
    for manifest_path in args.expr_manifests:
        # Handle glob patterns
        if '*' in manifest_path:
            files = glob.glob(manifest_path)
            for file_path in files:
                df = load_expr_manifest(file_path, logger)
                if not df.empty:
                    expr_dfs.append(df)
        else:
            df = load_expr_manifest(manifest_path, logger)
            if not df.empty:
                expr_dfs.append(df)
    
    if not expr_dfs:
        logger.error("No expression manifests loaded successfully")
        return 1
    
    expr_df = pd.concat(expr_dfs, ignore_index=True)
    
    # Pair samples
    paired_df = pair_samples(wsi_df, expr_df, logger)
    
    if paired_df.empty:
        logger.error("No samples could be paired")
        return 1
    
    # Validate if requested
    if args.validate:
        validate_paired_data(paired_df, logger)
    
    # Save paired data
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    paired_df.to_csv(args.out, index=False)
    
    logger.info(f"Saved paired data: {args.out}")
    logger.info(f"Total paired samples: {len(paired_df)}")
    
    # Print summary statistics
    logger.info("\nSummary:")
    logger.info(f"- WSI samples: {len(wsi_df)}")
    logger.info(f"- Expression samples: {len(expr_df)}")
    logger.info(f"- Paired samples: {len(paired_df)}")
    logger.info(f"- Pairing efficiency: {len(paired_df) / min(len(wsi_df), len(expr_df)) * 100:.1f}%")
    
    return 0

if __name__ == "__main__":
    exit(main())