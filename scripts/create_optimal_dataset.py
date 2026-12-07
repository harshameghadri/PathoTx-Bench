#!/usr/bin/env python3
"""
Create Optimal Balanced Dataset for PathoTx-Bench Training

Based on system analysis:
- M1 Mac: 64GB RAM, 152GB storage, MPS GPU
- Full dataset: 151.9GB (983 SVS + 524 TSV)
- Sample types: 845 Primary Tumor + 109 Normal Adjacent + others

Creates stratified train/validation/test splits with controls.
"""

import pandas as pd
import numpy as np
import json
import re
from pathlib import Path
from collections import defaultdict, Counter
from sklearn.model_selection import train_test_split
import argparse

def analyze_manifest(manifest_path):
    """Analyze GDC manifest for sample composition"""
    
    df = pd.read_csv(manifest_path, sep='\t')
    print(f"📊 Manifest Analysis: {len(df)} files")
    
    # Separate file types
    svs_files = df[df['filename'].str.endswith('.svs')]
    tsv_files = df[df['filename'].str.endswith('.tsv')]
    
    print(f"   SVS files: {len(svs_files)}")
    print(f"   TSV files: {len(tsv_files)}")
    
    # Extract sample information
    samples = []
    
    for _, row in svs_files.iterrows():
        filename = row['filename']
        
        # Extract TCGA barcode components
        pattern = r'(TCGA-[A-Z0-9]{2}-[A-Z0-9]{4})-(\d{2}[A-Z])-(\d{2})-([A-Z0-9]{2,3})'
        match = re.search(pattern, filename)
        
        if match:
            patient_barcode = match.group(1)
            sample_type_code = match.group(2)
            vial = match.group(3)
            portion = match.group(4)
            
            # Classify sample type
            sample_type_desc = {
                '01A': 'Primary Tumor',
                '01B': 'Primary Tumor (additional)',
                '01C': 'Primary Tumor (additional)',
                '11A': 'Normal Adjacent',
                '06A': 'Metastatic',
                '02A': 'Recurrent Tumor',
                '10A': 'Blood Normal'
            }.get(sample_type_code, f'Other ({sample_type_code})')
            
            samples.append({
                'file_id': row['id'],
                'filename': filename,
                'patient_barcode': patient_barcode,
                'sample_type_code': sample_type_code,
                'sample_type_desc': sample_type_desc,
                'file_size_mb': row['size'] / 1024 / 1024,
                'is_control': sample_type_code in ['11A', '10A'],  # Normal samples
                'is_primary_tumor': sample_type_code in ['01A', '01B', '01C']
            })
    
    samples_df = pd.DataFrame(samples)
    return samples_df, tsv_files

def create_balanced_subset(samples_df, target_size_gb=50, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15):
    """Create balanced subset with train/val/test splits"""
    
    print(f"\n🎯 Creating balanced subset (target: {target_size_gb}GB)")
    
    # Calculate average file sizes by type
    tumor_samples = samples_df[samples_df['is_primary_tumor']].copy()
    control_samples = samples_df[samples_df['is_control']].copy()
    
    print(f"   Available samples:")
    print(f"     Primary tumor: {len(tumor_samples)} ({tumor_samples['file_size_mb'].sum()/1024:.1f}GB)")
    print(f"     Control (normal): {len(control_samples)} ({control_samples['file_size_mb'].sum()/1024:.1f}GB)")
    
    # Target sizes
    target_size_mb = target_size_gb * 1024
    
    # Allocate 80% to tumor, 20% to controls for balanced learning
    tumor_budget_mb = target_size_mb * 0.8
    control_budget_mb = target_size_mb * 0.2
    
    # Select samples within budget
    tumor_samples = tumor_samples.sort_values('file_size_mb')  # Start with smaller files
    control_samples = control_samples.sort_values('file_size_mb')
    
    # Select tumor samples
    tumor_cumsize = tumor_samples['file_size_mb'].cumsum()
    tumor_subset = tumor_samples[tumor_cumsize <= tumor_budget_mb]
    
    # Select control samples
    control_cumsize = control_samples['file_size_mb'].cumsum()
    control_subset = control_samples[control_cumsize <= control_budget_mb]
    
    print(f"   Selected samples:")
    print(f"     Primary tumor: {len(tumor_subset)} ({tumor_subset['file_size_mb'].sum()/1024:.1f}GB)")
    print(f"     Control (normal): {len(control_subset)} ({control_subset['file_size_mb'].sum()/1024:.1f}GB)")
    
    # Combine selected samples
    selected_samples = pd.concat([tumor_subset, control_subset], ignore_index=True)
    
    # Create patient-level grouping for proper splits (no patient leakage)
    patient_groups = selected_samples.groupby('patient_barcode').agg({
        'file_size_mb': 'sum',
        'is_primary_tumor': 'any',
        'is_control': 'any'
    }).reset_index()
    
    # Split patients (not samples) to avoid data leakage
    patients_train, patients_temp = train_test_split(
        patient_groups, test_size=(val_ratio + test_ratio), random_state=42,
        stratify=patient_groups['is_primary_tumor']
    )
    
    patients_val, patients_test = train_test_split(
        patients_temp, test_size=test_ratio/(val_ratio + test_ratio), random_state=42,
        stratify=patients_temp['is_primary_tumor'] 
    )
    
    # Map back to samples
    train_samples = selected_samples[selected_samples['patient_barcode'].isin(patients_train['patient_barcode'])]
    val_samples = selected_samples[selected_samples['patient_barcode'].isin(patients_val['patient_barcode'])]
    test_samples = selected_samples[selected_samples['patient_barcode'].isin(patients_test['patient_barcode'])]
    
    print(f"\n📊 Dataset Splits (patient-level, no leakage):")
    for name, split_df in [('Train', train_samples), ('Validation', val_samples), ('Test', test_samples)]:
        n_patients = split_df['patient_barcode'].nunique()
        n_samples = len(split_df)
        size_gb = split_df['file_size_mb'].sum() / 1024
        n_tumor = split_df['is_primary_tumor'].sum()
        n_control = split_df['is_control'].sum()
        
        print(f"   {name:10s}: {n_patients:3d} patients, {n_samples:3d} samples, {size_gb:5.1f}GB")
        print(f"              {n_tumor:3d} tumor, {n_control:3d} control")
    
    return {
        'train': train_samples,
        'validation': val_samples, 
        'test': test_samples,
        'all_selected': selected_samples
    }

def create_download_manifests(splits, tsv_files, output_dir="manifests"):
    """Create GDC download manifests for each split"""
    
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)
    
    print(f"\n📝 Creating download manifests in {output_dir}/")
    
    # GDC manifest header
    gdc_header = "id\tfilename\tmd5\tsize\tstate"
    
    manifests_created = {}
    
    for split_name, samples_df in splits.items():
        if split_name == 'all_selected':
            continue
            
        # Create SVS manifest
        svs_manifest_path = output_path / f"optimal_dataset_{split_name}_slides.txt"
        with open(svs_manifest_path, 'w') as f:
            f.write(gdc_header + '\n')
            for _, row in samples_df.iterrows():
                f.write(f"{row['file_id']}\t{row['filename']}\t\t{int(row['file_size_mb']*1024*1024)}\treleased\n")
        
        print(f"   {split_name:10s} slides: {len(samples_df):3d} files → {svs_manifest_path}")
        manifests_created[f"{split_name}_slides"] = str(svs_manifest_path)
    
    # Create combined manifest for all selected samples
    all_manifest_path = output_path / "optimal_dataset_complete.txt"
    all_samples = splits['all_selected']
    
    with open(all_manifest_path, 'w') as f:
        f.write(gdc_header + '\n')
        for _, row in all_samples.iterrows():
            f.write(f"{row['file_id']}\t{row['filename']}\t\t{int(row['file_size_mb']*1024*1024)}\treleased\n")
    
    print(f"   {'complete':10s} slides: {len(all_samples):3d} files → {all_manifest_path}")
    manifests_created["complete_slides"] = str(all_manifest_path)
    
    # Create patient mapping file
    mapping_path = output_path / "optimal_dataset_patient_mapping.csv"
    patient_mapping = []
    
    for split_name, samples_df in splits.items():
        if split_name == 'all_selected':
            continue
        for _, row in samples_df.iterrows():
            patient_mapping.append({
                'split': split_name,
                'patient_barcode': row['patient_barcode'],
                'file_id': row['file_id'],
                'filename': row['filename'],
                'sample_type': row['sample_type_desc'],
                'is_control': row['is_control'],
                'file_size_mb': row['file_size_mb']
            })
    
    mapping_df = pd.DataFrame(patient_mapping)
    mapping_df.to_csv(mapping_path, index=False)
    print(f"   patient mapping: {len(mapping_df):3d} entries → {mapping_path}")
    
    return manifests_created

def main():
    parser = argparse.ArgumentParser(description='Create optimal balanced dataset for PathoTx-Bench')
    parser.add_argument('--manifest', default='manifests/GDCManifestTotalDataCOAD.txt',
                       help='Path to GDC manifest file')
    parser.add_argument('--target-size', type=int, default=50,
                       help='Target dataset size in GB (default: 50)')
    parser.add_argument('--output-dir', default='manifests',
                       help='Output directory for manifests')
    
    args = parser.parse_args()
    
    print("🧬 PathoTx-Bench Optimal Dataset Creator")
    print("=" * 50)
    
    # Analyze manifest
    samples_df, tsv_files = analyze_manifest(args.manifest)
    
    # Create balanced subset
    splits = create_balanced_subset(samples_df, target_size_gb=args.target_size)
    
    # Create download manifests
    manifests = create_download_manifests(splits, tsv_files, args.output_dir)
    
    # Save summary
    summary = {
        'creation_date': pd.Timestamp.now().isoformat(),
        'source_manifest': args.manifest,
        'target_size_gb': args.target_size,
        'total_patients': len(samples_df['patient_barcode'].unique()),
        'selected_patients': len(splits['all_selected']['patient_barcode'].unique()),
        'selected_samples': len(splits['all_selected']),
        'actual_size_gb': round(splits['all_selected']['file_size_mb'].sum() / 1024, 2),
        'splits': {
            split_name: {
                'patients': int(split_df['patient_barcode'].nunique()),
                'samples': len(split_df),
                'size_gb': round(split_df['file_size_mb'].sum() / 1024, 2),
                'tumor_samples': int(split_df['is_primary_tumor'].sum()),
                'control_samples': int(split_df['is_control'].sum())
            }
            for split_name, split_df in splits.items() if split_name != 'all_selected'
        },
        'manifests_created': manifests
    }
    
    summary_path = Path(args.output_dir) / "optimal_dataset_summary.json"
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    
    print(f"\n✅ Dataset creation complete!")
    print(f"   Summary saved to: {summary_path}")
    print(f"   Total size: {summary['actual_size_gb']}GB")
    print(f"   Selected: {summary['selected_patients']} patients, {summary['selected_samples']} samples")
    
    print(f"\n🚀 Next steps:")
    print(f"   1. Download slides:")
    print(f"      gdc-client download -m {manifests['complete_slides']} -d data/optimal_download/")
    print(f"   2. Process data:")
    print(f"      python scripts/process_tcga_downloads.py --download-dir data/optimal_download/")
    print(f"   3. Train with controls:")
    print(f"      python src/train_mil.py --config config.yaml --use-controls --splits-from-manifest")

if __name__ == "__main__":
    main()