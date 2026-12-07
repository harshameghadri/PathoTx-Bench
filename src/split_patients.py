#!/usr/bin/env python3
"""
Create patient-wise train/validation/test splits.

Usage:
  python split_patients.py --paired-csv data/paired_samples.csv --out splits/ --seed 42
"""

import argparse
import os
import json
import logging
import pandas as pd
import sys
from pathlib import Path

# Add src directory to path for imports
current_dir = Path(__file__).parent
if str(current_dir) not in sys.path:
    sys.path.insert(0, str(current_dir))
if str(current_dir.parent) not in sys.path:
    sys.path.insert(0, str(current_dir.parent))

# Import utilities with fallback
try:
    from utils import create_patient_splits, save_json, set_random_seeds
except ImportError:
    try:
        from src.utils import create_patient_splits, save_json, set_random_seeds
    except ImportError:
        print("Error: Could not import required modules. Please run from project root or install package.")
        sys.exit(1)

def setup_logging():
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    return logging.getLogger(__name__)

def main():
    parser = argparse.ArgumentParser(description="Create patient-wise data splits")
    parser.add_argument("--paired-csv", required=True, help="Paired samples CSV file")
    parser.add_argument("--out", required=True, help="Output directory for splits")
    parser.add_argument("--train-ratio", type=float, default=0.7, help="Training set ratio")
    parser.add_argument("--val-ratio", type=float, default=0.15, help="Validation set ratio")
    parser.add_argument("--test-ratio", type=float, default=0.15, help="Test set ratio")
    parser.add_argument("--stratify-col", help="Column to stratify by (e.g., 'tumor_stage')")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    
    args = parser.parse_args()
    logger = setup_logging()
    
    # Set random seed
    set_random_seeds(args.seed)
    
    # Load paired data
    if not os.path.exists(args.paired_csv):
        logger.error(f"Paired CSV file not found: {args.paired_csv}")
        return 1
    
    try:
        paired_df = pd.read_csv(args.paired_csv)
        logger.info(f"Loaded paired data: {len(paired_df)} samples")
    except Exception as e:
        logger.error(f"Error loading paired CSV: {e}")
        return 1
    
    # Validate required columns
    if 'standard_barcode' not in paired_df.columns:
        if 'patient_barcode' in paired_df.columns:
            paired_df['standard_barcode'] = paired_df['patient_barcode']
        else:
            logger.error("paired CSV must contain 'standard_barcode' or 'patient_barcode' column")
            return 1
    
    # Create splits
    try:
        splits = create_patient_splits(
            paired_df=paired_df,
            train_ratio=args.train_ratio,
            val_ratio=args.val_ratio,
            test_ratio=args.test_ratio,
            stratify_col=args.stratify_col,
            random_seed=args.seed
        )
    except Exception as e:
        logger.error(f"Error creating splits: {e}")
        return 1
    
    # Create output directory
    os.makedirs(args.out, exist_ok=True)
    
    # Save splits
    for split_name, patient_list in splits.items():
        split_file = os.path.join(args.out, f"{split_name}_patients.json")
        if not save_json(patient_list, split_file):
            logger.error(f"Failed to save {split_name} split")
            return 1
        logger.info(f"Saved {split_name} split: {len(patient_list)} patients -> {split_file}")
    
    # Save split metadata
    split_metadata = {
        'seed': args.seed,
        'train_ratio': args.train_ratio,
        'val_ratio': args.val_ratio,
        'test_ratio': args.test_ratio,
        'stratify_col': args.stratify_col,
        'total_patients': len(paired_df['standard_barcode'].unique()),
        'split_counts': {k: len(v) for k, v in splits.items()},
        'source_file': args.paired_csv
    }
    
    metadata_file = os.path.join(args.out, "split_metadata.json")
    if not save_json(split_metadata, metadata_file):
        logger.error("Failed to save split metadata")
        return 1
    
    # Save sample-level splits for convenience
    for split_name, patient_list in splits.items():
        split_samples = paired_df[paired_df['standard_barcode'].isin(patient_list)]
        split_csv_file = os.path.join(args.out, f"{split_name}_samples.csv")
        split_samples.to_csv(split_csv_file, index=False)
        logger.info(f"Saved {split_name} samples: {len(split_samples)} samples -> {split_csv_file}")
    
    logger.info("Patient splitting completed successfully")
    logger.info(f"Split summary: {json.dumps(split_metadata['split_counts'], indent=2)}")
    
    return 0

if __name__ == "__main__":
    exit(main())