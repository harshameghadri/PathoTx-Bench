#!/usr/bin/env python3
"""
Download TCGA WSI images from TCIA.

Usage:
  python download_tcia_wsi.py --collection TCGA-COAD --out manifests/wsi_manifest_coad.csv
"""

import requests
import pandas as pd
import argparse
import os
import logging
from pathlib import Path
import time
from urllib.parse import urljoin

def setup_logging():
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    return logging.getLogger(__name__)

def query_tcia_collection(collection_name, logger):
    """Query TCIA for available series in a collection."""
    base_url = "https://services.cancerimagingarchive.net/services/v4/TCIA/query/"
    
    # Get series information
    series_url = urljoin(base_url, "getSeries")
    params = {
        "Collection": collection_name,
        "format": "json"
    }
    
    logger.info(f"Querying TCIA for collection: {collection_name}")
    
    try:
        response = requests.get(series_url, params=params, timeout=30)
        response.raise_for_status()
        
        series_data = response.json()
        logger.info(f"Found {len(series_data)} series")
        
        # Filter for pathology/histology images
        histology_series = []
        for series in series_data:
            modality = series.get('Modality', '').upper()
            body_part = series.get('BodyPartExamined', '').upper()
            description = series.get('SeriesDescription', '').upper()
            
            # Look for histology/pathology indicators
            if (modality == 'SM' or  # Slide Microscopy
                'HISTOL' in description or 'PATH' in description or
                'H&E' in description or 'HE' in description or
                'SLIDE' in description):
                histology_series.append(series)
        
        logger.info(f"Filtered to {len(histology_series)} histology series")
        return histology_series
        
    except requests.RequestException as e:
        logger.error(f"Error querying TCIA: {e}")
        return []

def get_series_images(series_uid, logger):
    """Get image information for a specific series."""
    base_url = "https://services.cancerimagingarchive.net/services/v4/TCIA/query/"
    images_url = urljoin(base_url, "getImage")
    
    params = {
        "SeriesInstanceUID": series_uid,
        "format": "json"
    }
    
    try:
        response = requests.get(images_url, params=params, timeout=30)
        response.raise_for_status()
        return response.json()
        
    except requests.RequestException as e:
        logger.warning(f"Error getting images for series {series_uid}: {e}")
        return []

def create_wsi_manifest(series_list, output_path, logger):
    """Create WSI download manifest."""
    manifest_data = []
    
    logger.info("Creating WSI manifest...")
    
    for series in series_list:
        # Extract patient/case ID from series data
        patient_id = series.get('PatientID', '')
        study_uid = series.get('StudyInstanceUID', '')
        series_uid = series.get('SeriesInstanceUID', '')
        
        # Try to map to TCGA barcode format
        barcode = patient_id
        if patient_id and 'TCGA' in patient_id.upper():
            # Extract TCGA barcode (first 12 characters typically)
            barcode = patient_id[:12] if len(patient_id) >= 12 else patient_id
        
        manifest_data.append({
            'patient_id': patient_id,
            'barcode': barcode,
            'study_uid': study_uid,
            'series_uid': series_uid,
            'series_description': series.get('SeriesDescription', ''),
            'modality': series.get('Modality', ''),
            'series_date': series.get('SeriesDate', ''),
            'series_time': series.get('SeriesTime', ''),
            'manufacturer': series.get('Manufacturer', ''),
            'body_part': series.get('BodyPartExamined', '')
        })
    
    # Create DataFrame and save
    df = pd.DataFrame(manifest_data)
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    
    logger.info(f"Created WSI manifest with {len(df)} entries: {output_path}")
    return df

def download_series_images(series_uid, download_dir, patient_id, logger):
    """Download images for a specific series using TCIA download service."""
    base_url = "https://services.cancerimagingarchive.net/services/v4/TCIA/query/"
    download_url = urljoin(base_url, "getImage")
    
    params = {
        "SeriesInstanceUID": series_uid
    }
    
    os.makedirs(download_dir, exist_ok=True)
    
    try:
        logger.info(f"Downloading series {series_uid} for patient {patient_id}")
        
        response = requests.get(download_url, params=params, stream=True, timeout=300)
        response.raise_for_status()
        
        # Save as zip file
        zip_filename = f"{patient_id}_{series_uid}.zip"
        zip_path = os.path.join(download_dir, zip_filename)
        
        with open(zip_path, 'wb') as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
        
        logger.info(f"Downloaded: {zip_path}")
        return zip_path
        
    except requests.RequestException as e:
        logger.error(f"Error downloading series {series_uid}: {e}")
        return None

def download_all_series(manifest_df, download_dir, logger, max_downloads=None):
    """Download all series in the manifest."""
    if not download_dir:
        download_dir = "data/wsi"
    
    os.makedirs(download_dir, exist_ok=True)
    
    downloaded = []
    failed = []
    
    for idx, row in manifest_df.iterrows():
        if max_downloads and len(downloaded) >= max_downloads:
            logger.info(f"Reached download limit of {max_downloads}")
            break
        
        series_uid = row['series_uid']
        patient_id = row['patient_id']
        
        zip_path = download_series_images(series_uid, download_dir, patient_id, logger)
        
        if zip_path:
            downloaded.append(zip_path)
        else:
            failed.append(series_uid)
        
        # Be nice to the server
        time.sleep(1)
    
    logger.info(f"Downloaded {len(downloaded)} series successfully")
    if failed:
        logger.warning(f"Failed to download {len(failed)} series")
    
    return downloaded, failed

def main():
    parser = argparse.ArgumentParser(description="Download TCGA WSI data from TCIA")
    parser.add_argument("--collection", required=True, help="TCIA collection name (e.g., TCGA-COAD)")
    parser.add_argument("--out", required=True, help="Output CSV manifest file path")
    parser.add_argument("--download-dir", help="Directory to download files (default: data/wsi)")
    parser.add_argument("--no-download", action="store_true", help="Only create manifest, don't download")
    parser.add_argument("--max-downloads", type=int, help="Maximum number of series to download (for testing)")
    
    args = parser.parse_args()
    logger = setup_logging()
    
    # Query TCIA for series
    series_list = query_tcia_collection(args.collection, logger)
    
    if not series_list:
        logger.error("No histology series found")
        return 1
    
    # Create manifest
    manifest_df = create_wsi_manifest(series_list, args.out, logger)
    
    # Download series unless --no-download is specified
    if not args.no_download:
        downloaded, failed = download_all_series(
            manifest_df, args.download_dir, logger, args.max_downloads
        )
        
        if failed:
            logger.error(f"Some downloads failed. Check logs for details.")
            return 1
    
    logger.info("TCIA WSI download process completed")
    
    # Print summary
    logger.info("Next steps:")
    logger.info("1. Extract downloaded zip files")
    logger.info("2. Convert DICOM to standard image formats if needed")
    logger.info("3. Pair with expression data using patient barcodes")
    
    return 0

if __name__ == "__main__":
    exit(main())