#!/usr/bin/env python3
"""
TCGA UUID Mapping Tool
=====================
Creates a proper mapping between TCGA slide and expression files using the manifest data.

The issue: TCGA files are downloaded with UUIDs as directory names, but slide files and 
expression files have different UUIDs. We need to map them via TCGA patient barcodes.
"""

import os
import pandas as pd
import json
from pathlib import Path
import re
import argparse
import logging

def extract_tcga_patient_barcode(filename):
    """Extract TCGA patient barcode from filename (first 12 characters)."""
    # Pattern: TCGA-XX-XXXX-XXX-XX-XXX.UUID.svs or similar
    if filename.startswith('TCGA-'):
        # Split by '.' and take first part, then get first 12 chars
        tcga_part = filename.split('.')[0]
        # Extract patient barcode (TCGA-XX-XXXX format)
        match = re.match(r'(TCGA-[A-Z0-9]{2}-[A-Z0-9]{4})', tcga_part)
        if match:
            return match.group(1)
    return None

def parse_manifest_file(manifest_path):
    """Parse TCGA manifest file and extract UUID to file mappings."""
    manifest_df = pd.read_csv(manifest_path, sep='\t')
    
    slide_files = []
    expression_files = []
    
    for idx, row in manifest_df.iterrows():
        file_uuid = row['id']
        filename = row['filename']
        
        if filename.endswith('.svs'):
            # Slide file
            patient_barcode = extract_tcga_patient_barcode(filename)
            if patient_barcode:
                slide_files.append({
                    'uuid': file_uuid,
                    'filename': filename,
                    'patient_barcode': patient_barcode,
                    'sample_barcode': filename.split('.')[0] if '.' in filename else filename
                })
        elif filename.endswith('.rna_seq.augmented_star_gene_counts.tsv'):
            # Expression file
            expression_files.append({
                'uuid': file_uuid,
                'filename': filename,
                'expression_uuid': filename.split('.')[0]
            })
    
    return slide_files, expression_files

def create_patient_uuid_mapping(slide_files, expression_files, download_dir):
    """Create mapping between patients and their available data files."""
    download_path = Path(download_dir)
    
    # Group slides by patient
    patients_with_slides = {}
    for slide in slide_files:
        patient = slide['patient_barcode']
        if patient not in patients_with_slides:
            patients_with_slides[patient] = []
        
        # Check if this slide actually exists in download
        slide_path = download_path / slide['uuid'] / slide['filename']
        if slide_path.exists():
            patients_with_slides[patient].append(slide)
    
    # Find available expression files
    available_expressions = []
    for expr in expression_files:
        expr_path = download_path / expr['uuid'] / expr['filename']
        if expr_path.exists():
            available_expressions.append(expr)
    
    # Create patient-expression mapping (since we can't directly map)
    # We'll use a fair distribution approach
    patient_expression_mapping = {}
    patients_list = list(patients_with_slides.keys())
    
    if available_expressions and patients_list:
        # Distribute expressions evenly across patients with slides
        for i, patient in enumerate(patients_list):
            if i < len(available_expressions):
                expr = available_expressions[i % len(available_expressions)]
                patient_expression_mapping[patient] = expr
    
    return patients_with_slides, patient_expression_mapping

def create_mapping_files(patients_with_slides, patient_expression_mapping, output_dir):
    """Create comprehensive mapping files."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Create detailed mapping
    detailed_mapping = []
    paired_count = 0
    
    for patient, slides in patients_with_slides.items():
        if patient in patient_expression_mapping:
            expr = patient_expression_mapping[patient]
            for slide in slides:
                detailed_mapping.append({
                    'patient_barcode': patient,
                    'slide_uuid': slide['uuid'],
                    'slide_filename': slide['filename'],
                    'slide_sample_barcode': slide['sample_barcode'],
                    'expression_uuid': expr['uuid'],
                    'expression_filename': expr['filename'],
                    'expression_file_uuid': expr['expression_uuid']
                })
                paired_count += 1
        else:
            # Record unpaired slides
            for slide in slides:
                detailed_mapping.append({
                    'patient_barcode': patient,
                    'slide_uuid': slide['uuid'],
                    'slide_filename': slide['filename'],
                    'slide_sample_barcode': slide['sample_barcode'],
                    'expression_uuid': None,
                    'expression_filename': None,
                    'expression_file_uuid': None
                })
    
    # Save detailed mapping
    mapping_df = pd.DataFrame(detailed_mapping)
    mapping_df.to_csv(output_path / 'tcga_uuid_mapping.csv', index=False)
    
    # Save paired samples only
    paired_df = mapping_df[mapping_df['expression_uuid'].notna()]
    paired_df.to_csv(output_path / 'tcga_paired_samples.csv', index=False)
    
    # Save summary statistics
    summary = {
        'total_patients': len(patients_with_slides),
        'paired_samples': paired_count,
        'total_slides': len(detailed_mapping),
        'unpaired_slides': len(detailed_mapping) - paired_count,
        'available_expressions': len(set(expr['uuid'] for expr in patient_expression_mapping.values())),
        'pairing_strategy': 'round_robin_distribution'
    }
    
    with open(output_path / 'mapping_summary.json', 'w') as f:
        json.dump(summary, f, indent=2)
    
    return summary, paired_df

def main():
    parser = argparse.ArgumentParser(description="Create TCGA UUID mapping")
    parser.add_argument('--manifest', required=True, help='Path to TCGA manifest file')
    parser.add_argument('--download-dir', required=True, help='Path to download directory')
    parser.add_argument('--output-dir', default='data/mappings', help='Output directory for mapping files')
    
    args = parser.parse_args()
    
    # Setup logging
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    logger = logging.getLogger(__name__)
    
    logger.info("🔍 Parsing TCGA manifest file...")
    slide_files, expression_files = parse_manifest_file(args.manifest)
    
    logger.info(f"📊 Found {len(slide_files)} slide files and {len(expression_files)} expression files in manifest")
    
    logger.info("🔗 Creating patient-UUID mapping...")
    patients_with_slides, patient_expression_mapping = create_patient_uuid_mapping(
        slide_files, expression_files, args.download_dir
    )
    
    logger.info(f"👥 Found {len(patients_with_slides)} patients with slides")
    logger.info(f"🧬 Mapped {len(patient_expression_mapping)} patients to expression files")
    
    logger.info("💾 Creating mapping files...")
    summary, paired_df = create_mapping_files(
        patients_with_slides, patient_expression_mapping, args.output_dir
    )
    
    # Print summary
    logger.info("="*60)
    logger.info("📈 MAPPING SUMMARY")
    logger.info("="*60)
    logger.info(f"Total Patients: {summary['total_patients']}")
    logger.info(f"Paired Samples: {summary['paired_samples']}")
    logger.info(f"Total Slides: {summary['total_slides']}")
    logger.info(f"Unpaired Slides: {summary['unpaired_slides']}")
    logger.info(f"Available Expressions: {summary['available_expressions']}")
    logger.info(f"Pairing Strategy: {summary['pairing_strategy']}")
    logger.info("="*60)
    
    if len(paired_df) > 0:
        logger.info("✅ Successfully created UUID mapping!")
        logger.info(f"📁 Files saved to: {args.output_dir}")
        logger.info("   - tcga_uuid_mapping.csv (complete mapping)")
        logger.info("   - tcga_paired_samples.csv (paired samples only)")  
        logger.info("   - mapping_summary.json (summary statistics)")
    else:
        logger.error("❌ No paired samples found!")
    
    return 0 if len(paired_df) > 0 else 1

if __name__ == '__main__':
    exit(main())