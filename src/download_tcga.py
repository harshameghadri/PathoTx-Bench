#!/usr/bin/env python3
"""
Download TCGA gene expression data from GDC API.

Usage:
  python download_tcga.py --project TCGA-COAD --workflow "STAR - Counts" --out manifests/COAD_manifest.json
"""

import requests
import json
import argparse
import time
import os
from pathlib import Path
import logging

BASE_URL = 'https://api.gdc.cancer.gov/files'

def setup_logging():
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    return logging.getLogger(__name__)

def query_gdc_files(project, workflow, logger):
    """Query GDC API for files matching project and workflow."""
    params = {
        "filters": json.dumps({
            "op": "and",
            "content": [
                {"op": "in", "content": {"field": "cases.project.project_id", "value": [project]}},
                {"op": "in", "content": {"field": "files.analysis.workflow_type", "value": [workflow]}},
                {"op": "in", "content": {"field": "files.data_category", "value": ["Transcriptome Profiling"]}},
                {"op": "in", "content": {"field": "files.data_type", "value": ["Gene Expression Quantification"]}}
            ]
        }),
        "fields": "file_id,file_name,file_size,md5sum,cases.case_id,cases.samples.sample_type,cases.samples.submitter_id",
        "size": "10000"
    }
    
    logger.info(f"Querying GDC for project {project}, workflow {workflow}")
    
    try:
        response = requests.get(BASE_URL, params=params, timeout=30)
        response.raise_for_status()
        data = response.json()
        
        if 'data' not in data:
            logger.error("No data field in GDC response")
            return []

        raw_data = data['data']
        if isinstance(raw_data, dict):
            files = raw_data.get('hits', [])
        elif isinstance(raw_data, list):
            files = raw_data
        else:
            logger.error(f"Unexpected GDC data payload type: {type(raw_data)}")
            return []
        logger.info(f"Found {len(files)} files")
        
        # Filter for primary tumor samples
        filtered_files = []
        for file_info in files:
            if 'cases' in file_info and file_info['cases']:
                case = file_info['cases'][0]
                if 'samples' in case and case['samples']:
                    # Check if any sample is primary tumor (sample_type contains "Primary")
                    for sample in case['samples']:
                        if sample.get('sample_type', '').startswith('Primary'):
                            filtered_files.append(file_info)
                            break
        
        logger.info(f"Filtered to {len(filtered_files)} primary tumor samples")
        return filtered_files
        
    except requests.RequestException as e:
        logger.error(f"Error querying GDC: {e}")
        return []

def create_gdc_manifest(files, output_path, logger):
    """Create GDC download manifest file."""
    manifest_lines = ["id\tfilename\tmd5\tsize\tstate"]
    
    for file_info in files:
        line = f"{file_info['file_id']}\t{file_info['file_name']}\t{file_info['md5sum']}\t{file_info['file_size']}\tlive"
        manifest_lines.append(line)
    
    manifest_path = output_path.replace('.json', '_gdc_manifest.txt')
    with open(manifest_path, 'w') as f:
        f.write('\n'.join(manifest_lines))
    
    logger.info(f"Created GDC manifest: {manifest_path}")
    return manifest_path

def save_metadata(files, output_path, logger):
    """Save detailed metadata as JSON."""
    metadata = {
        "total_files": len(files),
        "files": files,
        "download_date": time.strftime("%Y-%m-%d %H:%M:%S"),
        "source": "GDC API"
    }
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    with open(output_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    
    logger.info(f"Saved metadata to {output_path}")

def download_with_gdc_client(manifest_path, download_dir, logger):
    """Download files using gdc-client if available."""
    import subprocess
    
    if not download_dir:
        download_dir = "data/expression"
    
    os.makedirs(download_dir, exist_ok=True)
    
    try:
        # Check if gdc-client is available
        subprocess.run(["gdc-client", "--version"], check=True, capture_output=True)
        
        cmd = ["gdc-client", "download", "-m", manifest_path, "-d", download_dir]
        logger.info(f"Running: {' '.join(cmd)}")
        
        result = subprocess.run(cmd, check=True, capture_output=True, text=True)
        logger.info("Download completed successfully")
        return True
        
    except (subprocess.CalledProcessError, FileNotFoundError) as e:
        logger.warning(f"gdc-client not available or failed: {e}")
        logger.info("To download files manually:")
        logger.info(f"1. Install gdc-client from https://gdc.cancer.gov/access-data/gdc-data-transfer-tool")
        logger.info(f"2. Run: gdc-client download -m {manifest_path} -d {download_dir}")
        return False

def main():
    parser = argparse.ArgumentParser(description="Download TCGA expression data from GDC")
    parser.add_argument("--project", required=True, help="TCGA project ID (e.g., TCGA-COAD)")
    parser.add_argument("--workflow", default="STAR - Counts", help="Analysis workflow type")
    parser.add_argument("--out", required=True, help="Output JSON file path")
    parser.add_argument("--download-dir", help="Directory to download files (default: data/expression)")
    parser.add_argument("--no-download", action="store_true", help="Only create manifest, don't download")
    
    args = parser.parse_args()
    logger = setup_logging()
    
    # Query GDC API
    files = query_gdc_files(args.project, args.workflow, logger)
    
    if not files:
        logger.error("No files found matching criteria")
        return 1
    
    # Save metadata
    save_metadata(files, args.out, logger)
    
    # Create GDC manifest
    manifest_path = create_gdc_manifest(files, args.out, logger)
    
    # Download files unless --no-download is specified
    if not args.no_download:
        success = download_with_gdc_client(manifest_path, args.download_dir, logger)
        if not success:
            return 1
    
    logger.info("TCGA download process completed")
    return 0

if __name__ == "__main__":
    exit(main())