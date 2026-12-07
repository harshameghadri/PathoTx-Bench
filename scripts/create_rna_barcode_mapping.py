#!/usr/bin/env python3

import json
import pandas as pd
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def create_rna_barcode_mapping():
    """Create UUID-to-TCGA barcode mapping for RNA-seq files"""
    
    # Load our subset summary with the mappings
    summary_path = Path("data/meticulous_subset/subset_summary.json")
    if not summary_path.exists():
        logger.error(f"Subset summary not found: {summary_path}")
        return
    
    with open(summary_path) as f:
        summary = json.load(f)
    
    # Extract RNA-seq UUID to TCGA barcode mappings
    uuid_to_tcga = {}
    
    for sample in summary['selected_samples']:
        rna_uuid = sample['rna_uuid']
        tcga_barcode = sample['tcga_barcode']
        uuid_to_tcga[rna_uuid] = tcga_barcode
    
    logger.info(f"Created mappings for {len(uuid_to_tcga)} RNA-seq files")
    
    # Create mapping files in different formats
    
    # 1. JSON format for Python scripts
    json_mapping_path = Path("data/rna_uuid_to_tcga_mapping.json")
    with open(json_mapping_path, 'w') as f:
        json.dump(uuid_to_tcga, f, indent=2)
    logger.info(f"Created JSON mapping: {json_mapping_path}")
    
    # 2. TSV format for easy inspection
    tsv_mapping_path = Path("data/rna_uuid_to_tcga_mapping.tsv")
    mapping_df = pd.DataFrame([
        {'rna_uuid': uuid, 'tcga_barcode': tcga}
        for uuid, tcga in uuid_to_tcga.items()
    ])
    mapping_df.to_csv(tsv_mapping_path, sep='\t', index=False)
    logger.info(f"Created TSV mapping: {tsv_mapping_path}")
    
    # 3. Create filename-based mapping for the pipeline
    # Map actual RNA-seq filenames to TCGA barcodes
    filename_to_tcga = {}
    
    for rna_uuid, tcga_barcode in uuid_to_tcga.items():
        rna_dir = Path(f"data/complete_download/{rna_uuid}")
        if rna_dir.exists():
            # Find the RNA-seq file in this directory
            rna_files = list(rna_dir.glob("*.rna_seq.augmented_star_gene_counts.tsv"))
            if rna_files:
                rna_filename = rna_files[0].name
                filename_to_tcga[rna_filename] = tcga_barcode
    
    # Save filename mapping
    filename_mapping_path = Path("data/rna_filename_to_tcga_mapping.json")
    with open(filename_mapping_path, 'w') as f:
        json.dump(filename_to_tcga, f, indent=2)
    logger.info(f"Created filename mapping: {filename_mapping_path}")
    
    # Summary
    logger.info("=" * 60)
    logger.info("RNA-SEQ BARCODE MAPPING COMPLETE")
    logger.info("=" * 60)
    logger.info(f"UUID mappings: {len(uuid_to_tcga)}")
    logger.info(f"Filename mappings: {len(filename_to_tcga)}")
    logger.info(f"JSON mapping: {json_mapping_path}")
    logger.info(f"TSV mapping: {tsv_mapping_path}")
    logger.info(f"Filename mapping: {filename_mapping_path}")
    logger.info("=" * 60)
    
    return uuid_to_tcga, filename_to_tcga

if __name__ == "__main__":
    create_rna_barcode_mapping()