#!/usr/bin/env python3
"""
Simple patient splits creation without heavy dependencies
"""

import pandas as pd
import numpy as np
import json
import os
from pathlib import Path

def create_patient_splits(paired_df, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15, seed=42):
    """Create patient-wise splits ensuring no patient leakage"""
    
    np.random.seed(seed)
    
    # Extract unique patient IDs from barcodes
    patients = []
    for barcode in paired_df['standard_barcode']:
        # TCGA barcode format: TCGA-XX-XXXX (first 12 characters is patient ID)
        patient_id = barcode[:12]
        patients.append(patient_id)
    
    paired_df = paired_df.copy()
    paired_df['patient_id'] = patients
    
    # Get unique patients
    unique_patients = list(set(patients))
    n_patients = len(unique_patients)
    
    # Shuffle patients
    np.random.shuffle(unique_patients)
    
    # Calculate split sizes
    n_train = int(n_patients * train_ratio)
    n_val = int(n_patients * val_ratio) 
    n_test = n_patients - n_train - n_val
    
    # Create splits
    train_patients = unique_patients[:n_train]
    val_patients = unique_patients[n_train:n_train + n_val]
    test_patients = unique_patients[n_train + n_val:]
    
    # Create sample-level splits
    train_samples = paired_df[paired_df['patient_id'].isin(train_patients)]
    val_samples = paired_df[paired_df['patient_id'].isin(val_patients)]
    test_samples = paired_df[paired_df['patient_id'].isin(test_patients)]
    
    splits = {
        'train': train_samples,
        'val': val_samples,
        'test': test_samples
    }
    
    # Print summary
    print(f"Dataset split summary:")
    print(f"  Total patients: {n_patients}")
    print(f"  Total samples: {len(paired_df)}")
    print(f"  Train: {len(train_samples)} samples ({len(train_patients)} patients)")
    print(f"  Val: {len(val_samples)} samples ({len(val_patients)} patients)")
    print(f"  Test: {len(test_samples)} samples ({len(test_patients)} patients)")
    
    return splits

def main():
    print("🎯 Creating Simple Patient Splits")
    print("=" * 40)
    
    # Load paired samples
    paired_df = pd.read_csv('data/paired_samples.csv')
    print(f"Loaded {len(paired_df)} paired samples")
    
    # Create splits
    splits = create_patient_splits(paired_df, seed=42)
    
    # Create output directory
    splits_dir = Path('splits')
    splits_dir.mkdir(exist_ok=True)
    
    # Save splits
    for split_name, split_df in splits.items():
        # Save CSV
        csv_file = splits_dir / f'{split_name}_samples.csv'
        split_df.to_csv(csv_file, index=False)
        
        # Create sample list for easy loading
        sample_ids = split_df['standard_barcode'].tolist()
        json_file = splits_dir / f'{split_name}_sample_ids.json'
        with open(json_file, 'w') as f:
            json.dump(sample_ids, f, indent=2)
        
        print(f"  ✅ Saved {split_name}: {csv_file}")
    
    # Save split metadata
    split_info = {
        'total_samples': len(paired_df),
        'train_samples': len(splits['train']),
        'val_samples': len(splits['val']),
        'test_samples': len(splits['test']),
        'train_patients': len(splits['train']['patient_id'].unique()),
        'val_patients': len(splits['val']['patient_id'].unique()),
        'test_patients': len(splits['test']['patient_id'].unique()),
        'split_ratios': {'train': 0.7, 'val': 0.15, 'test': 0.15},
        'seed': 42
    }
    
    with open(splits_dir / 'split_info.json', 'w') as f:
        json.dump(split_info, f, indent=2)
    
    print(f"  ✅ Split info saved: splits/split_info.json")
    print(f"\n🎉 Patient splits created successfully!")
    print(f"   Ready for training with no patient leakage")

if __name__ == "__main__":
    main()