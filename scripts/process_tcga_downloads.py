#!/usr/bin/env python3
"""
Process TCGA Downloads for PathoTx-Bench Pipeline

This script organizes GDC-downloaded files into the expected pipeline structure:
- Moves .svs files to data/wsi/
- Moves .tsv files to data/expression/  
- Creates paired_samples.csv mapping files to patients
- Extracts TCGA barcodes for proper patient matching
"""

import pandas as pd
import numpy as np
import shutil
import json
import re
from pathlib import Path
from collections import defaultdict
import argparse

def extract_tcga_barcode(filename):
    """Extract TCGA barcode from filename"""
    
    # First check if this is an RNA-seq file with UUID filename
    if filename.endswith('.rna_seq.augmented_star_gene_counts.tsv'):
        # Load the filename mapping for RNA-seq files
        try:
            mapping_path = Path('data/rna_filename_to_tcga_mapping.json')
            if mapping_path.exists():
                with open(mapping_path) as f:
                    filename_mapping = json.load(f)
                
                if filename in filename_mapping:
                    full_tcga_barcode = filename_mapping[filename]
                    # Parse the full TCGA barcode
                    pattern = r'(TCGA-[A-Z0-9]{2}-[A-Z0-9]{4})-(\d{2}[A-Z])-(\d{2})-([A-Z0-9]{2,3})'
                    match = re.search(pattern, full_tcga_barcode)
                    if match:
                        project = match.group(1)  # e.g., TCGA-AA-3527
                        sample_type = match.group(2)  # e.g., 01A (Primary Tumor)
                        vial = match.group(3)  # e.g., 01
                        portion = match.group(4)  # e.g., TS1, BS1
                        
                        # Create standard barcode (patient level)
                        patient_barcode = project
                        # Create sample barcode (sample level)  
                        sample_barcode = f"{project}-{sample_type}"
                        
                        return {
                            'patient_barcode': patient_barcode,
                            'sample_barcode': sample_barcode,
                            'sample_type': sample_type,
                            'vial': vial,
                            'portion': portion,
                            'full_barcode': full_tcga_barcode
                        }
        except Exception as e:
            pass  # Fall through to original logic
    
    # Original logic for SVS files and other formats
    # Pattern: TCGA-XX-XXXX-XXX-XX-XXX.extension
    pattern = r'(TCGA-[A-Z0-9]{2}-[A-Z0-9]{4})-(\d{2}[A-Z])-(\d{2})-([A-Z0-9]{2,3})'
    match = re.search(pattern, filename)
    
    if match:
        project = match.group(1)  # e.g., TCGA-AA-3527
        sample_type = match.group(2)  # e.g., 01A (Primary Tumor)
        vial = match.group(3)  # e.g., 01
        portion = match.group(4)  # e.g., TS1, BS1
        
        # Create standard barcode (patient level)
        patient_barcode = project
        # Create sample barcode (sample level)  
        sample_barcode = f"{project}-{sample_type}"
        
        return {
            'patient_barcode': patient_barcode,
            'sample_barcode': sample_barcode,
            'sample_type': sample_type,
            'vial': vial,
            'portion': portion
        }
    
    return None

def process_gdc_downloads(download_dir, output_base="data"):
    """Process GDC downloaded files and organize for pipeline"""
    
    download_path = Path(download_dir)
    if not download_path.exists():
        raise FileNotFoundError(f"Download directory not found: {download_dir}")
    
    print(f"🔄 Processing GDC downloads from: {download_dir}")
    
    # Create output directories
    wsi_dir = Path(output_base) / "wsi"
    expression_dir = Path(output_base) / "expression"
    
    wsi_dir.mkdir(parents=True, exist_ok=True)
    expression_dir.mkdir(parents=True, exist_ok=True)
    
    # Track processed files
    processed_files = []
    patient_data = defaultdict(dict)
    
    # Process each UUID directory
    for uuid_dir in download_path.iterdir():
        if not uuid_dir.is_dir():
            continue
            
        print(f"  Processing UUID: {uuid_dir.name}")
        
        # Find data files (skip logs, annotations, etc.)
        data_files = []
        for file_path in uuid_dir.rglob("*"):
            if file_path.is_file() and file_path.suffix in ['.svs', '.tsv']:
                if '.partial' not in file_path.name and 'logs' not in str(file_path):
                    data_files.append(file_path)
        
        for file_path in data_files:
            filename = file_path.name
            print(f"    Found: {filename}")
            
            # Extract TCGA information
            tcga_info = extract_tcga_barcode(filename)
            if not tcga_info:
                print(f"    ⚠️  Could not extract TCGA barcode from: {filename}")
                continue
            
            patient_barcode = tcga_info['patient_barcode']
            sample_barcode = tcga_info['sample_barcode']
            
            # Determine file type and copy to appropriate directory
            if file_path.suffix == '.svs':
                # Histopathology slide
                target_path = wsi_dir / filename
                file_type = 'wsi'
                print(f"    → WSI: {target_path}")
                
            elif file_path.suffix == '.tsv':
                # RNA-seq expression data
                target_path = expression_dir / filename  
                file_type = 'expression'
                print(f"    → Expression: {target_path}")
            
            else:
                continue
            
            # Copy file to target location
            if not target_path.exists():
                shutil.copy2(file_path, target_path)
                print(f"    ✓ Copied to: {target_path}")
            else:
                print(f"    ○ Already exists: {target_path}")
            
            # Track file information
            file_info = {
                'uuid': uuid_dir.name,
                'filename': filename,
                'file_type': file_type,
                'target_path': str(target_path),
                'patient_barcode': patient_barcode,
                'sample_barcode': sample_barcode,
                'sample_type': tcga_info['sample_type'],
                'file_size_bytes': file_path.stat().st_size,
                'file_size_mb': round(file_path.stat().st_size / 1024 / 1024, 2)
            }
            
            processed_files.append(file_info)
            
            # Group by patient for pairing
            if file_type == 'wsi':
                patient_data[patient_barcode]['wsi'] = file_info
            elif file_type == 'expression':  
                patient_data[patient_barcode]['expression'] = file_info
    
    print(f"\n📊 Processing Summary:")
    print(f"  Total files processed: {len(processed_files)}")
    
    # Count by type
    wsi_files = [f for f in processed_files if f['file_type'] == 'wsi']
    expr_files = [f for f in processed_files if f['file_type'] == 'expression']
    
    print(f"  WSI files: {len(wsi_files)}")
    print(f"  Expression files: {len(expr_files)}")
    print(f"  Patients with data: {len(patient_data)}")
    
    # Create paired samples CSV
    paired_samples = []
    
    for patient_barcode, data in patient_data.items():
        if 'wsi' in data and 'expression' in data:
            wsi_info = data['wsi'] 
            expr_info = data['expression']
            
            paired_samples.append({
                'patient_barcode': patient_barcode,
                'wsi_uuid': wsi_info['uuid'],
                'wsi_filename': wsi_info['filename'],
                'wsi_path': wsi_info['target_path'],
                'wsi_size_mb': wsi_info['file_size_mb'],
                'expression_uuid': expr_info['uuid'],
                'expression_filename': expr_info['filename'], 
                'expression_path': expr_info['target_path'],
                'expression_size_mb': expr_info['file_size_mb'],
                'sample_type': wsi_info['sample_type'],
                'total_size_mb': wsi_info['file_size_mb'] + expr_info['file_size_mb']
            })
    
    # Save paired samples
    if paired_samples:
        paired_df = pd.DataFrame(paired_samples)
        paired_csv_path = Path(output_base) / "paired_samples.csv"
        paired_df.to_csv(paired_csv_path, index=False)
        print(f"\n✓ Created paired samples file: {paired_csv_path}")
        print(f"  Paired patients: {len(paired_samples)}")
        
        # Show sample of pairs
        print(f"\n📝 Sample paired data:")
        for _, row in paired_df.head(3).iterrows():
            print(f"  {row['patient_barcode']}: {row['wsi_filename']} + {row['expression_filename']}")
    
    # Save processing summary
    summary = {
        'processing_date': pd.Timestamp.now().isoformat(),
        'download_directory': str(download_dir),
        'output_directory': output_base,
        'total_files_processed': len(processed_files),
        'wsi_files': len(wsi_files),
        'expression_files': len(expr_files),
        'patients_with_data': len(patient_data),
        'paired_patients': len(paired_samples),
        'files_detail': processed_files
    }
    
    summary_path = Path(output_base) / "processing_summary.json"
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    
    print(f"\n✓ Saved processing summary: {summary_path}")
    
    return summary

def main():
    parser = argparse.ArgumentParser(description='Process TCGA GDC downloads for PathoTx-Bench pipeline')
    parser.add_argument('--download-dir', default='data/tcga_download', 
                       help='Directory containing GDC downloads (default: data/tcga_download)')
    parser.add_argument('--output-base', default='data',
                       help='Base output directory (default: data)')
    parser.add_argument('--test', action='store_true',
                       help='Process test download directory')
    
    args = parser.parse_args()
    
    if args.test:
        download_dir = 'data/test_download'
    else:
        download_dir = args.download_dir
    
    try:
        summary = process_gdc_downloads(download_dir, args.output_base)
        
        print(f"\n🎉 Processing completed successfully!")
        print(f"\nNext steps:")
        print(f"1. Check data organization:")
        print(f"   ls -la {args.output_base}/wsi/")
        print(f"   ls -la {args.output_base}/expression/")
        print(f"2. Review paired samples:")
        print(f"   head -5 {args.output_base}/paired_samples.csv")
        print(f"3. Start pipeline:")
        print(f"   python src/tile_wsi.py --wsi-dir {args.output_base}/wsi --config config.yaml")
        
    except Exception as e:
        print(f"❌ Error processing downloads: {e}")
        return 1
    
    return 0

if __name__ == "__main__":
    exit(main())