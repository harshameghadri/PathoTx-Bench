#!/usr/bin/env python3
"""
🎯 Expert Coach: Verify Matching and Get Required Metadata
Verify slide-RNA matches and identify required metadata files.
"""

import pandas as pd
import numpy as np
import requests
import json
import re
from pathlib import Path

def load_balanced_pairs():
    """Load the balanced pairs we created"""
    
    pairs_file = 'manifests/tcga_coad_balanced_pairs.csv'
    
    if not Path(pairs_file).exists():
        print("❌ Run create_simple_balanced_subset.py first to create pairs")
        return None
    
    pairs_df = pd.read_csv(pairs_file)
    print(f"📋 Loaded {len(pairs_df)} balanced pairs")
    
    return pairs_df

def verify_patient_matching(pairs_df):
    """Verify that our patient matching logic is sound"""
    
    print(f"\\n🔍 Verifying Patient Matching...")
    
    # Check for duplicate patients
    patient_counts = pairs_df['patient_barcode'].value_counts()
    duplicates = patient_counts[patient_counts > 1]
    
    if len(duplicates) > 0:
        print(f"   ⚠️  Found {len(duplicates)} patients with multiple entries:")
        for patient, count in duplicates.head().items():
            print(f"      • {patient}: {count} entries")
    else:
        print(f"   ✅ No duplicate patients - each patient appears exactly once")
    
    # Verify slide filenames contain patient barcodes
    mismatched = 0
    for _, pair in pairs_df.iterrows():
        if pair['patient_barcode'] not in pair['slide_filename']:
            mismatched += 1
    
    print(f"   ✅ Slide-patient matching: {len(pairs_df) - mismatched}/{len(pairs_df)} correct")
    
    if mismatched > 0:
        print(f"   ⚠️  {mismatched} slides don't match patient barcodes")
    
    return len(duplicates) == 0 and mismatched == 0

def query_gdc_for_case_metadata(file_ids, data_type="slide"):
    """Query GDC API to get case information for files"""
    
    print(f"\\n🌐 Querying GDC for {data_type} metadata...")
    
    # Split into batches of 50 (GDC API limit)
    batch_size = 50
    all_cases = []
    
    for i in range(0, len(file_ids), batch_size):
        batch = file_ids[i:i+batch_size]
        
        filters = {
            "op": "in",
            "content": {
                "field": "files.submitter_id" if data_type == "slide" else "files.file_id",
                "value": batch
            }
        }
        
        params = {
            "filters": json.dumps(filters),
            "fields": "submitter_id,files.file_id,files.file_name,files.data_type,files.data_format",
            "size": "2000"
        }
        
        try:
            response = requests.get("https://api.gdc.cancer.gov/cases", params=params)
            if response.status_code == 200:
                data = response.json()
                all_cases.extend(data.get('data', []))
            else:
                print(f"   ⚠️  API request failed for batch {i//batch_size + 1}: {response.status_code}")
        except Exception as e:
            print(f"   ⚠️  API error for batch {i//batch_size + 1}: {e}")
    
    print(f"   ✅ Retrieved metadata for {len(all_cases)} cases")
    return all_cases

def identify_required_metadata(pairs_df):
    """Identify what metadata files we need for complete analysis"""
    
    print(f"\\n📋 Identifying Required Metadata...")
    
    required_metadata = {
        'clinical_data': {
            'description': 'Patient clinical information (age, stage, survival)',
            'data_types': ['Clinical Supplement', 'Biospecimen Supplement'],
            'priority': 'HIGH',
            'needed_for': 'Patient stratification and outcome prediction'
        },
        'sample_metadata': {
            'description': 'Sample preparation and processing details',
            'data_types': ['Biospecimen Supplement', 'Sample Sheet'],
            'priority': 'MEDIUM',
            'needed_for': 'Quality control and batch effect correction'
        },
        'mutation_data': {
            'description': 'Somatic mutations for molecular subtyping',
            'data_types': ['Masked Somatic Mutation', 'Aggregated Somatic Mutation'],
            'priority': 'MEDIUM',
            'needed_for': 'Molecular subtype analysis (MSI, CIN, etc.)'
        },
        'copy_number': {
            'description': 'Copy number alterations',
            'data_types': ['Copy Number Segment', 'Gene Level Copy Number'],
            'priority': 'LOW',
            'needed_for': 'Genomic instability analysis'
        }
    }
    
    print(f"   📊 Required metadata types:")
    for meta_type, info in required_metadata.items():
        print(f"      • {meta_type}: {info['description']} [{info['priority']} priority]")
    
    return required_metadata

def create_metadata_query_manifest(pairs_df):
    """Create manifest to query for additional metadata"""
    
    print(f"\\n📝 Creating Metadata Query...")
    
    # Extract patient barcodes
    patient_barcodes = pairs_df['patient_barcode'].unique().tolist()
    
    # Create GDC query for clinical data
    clinical_query = {
        "filters": {
            "op": "and",
            "content": [
                {
                    "op": "in",
                    "content": {
                        "field": "submitter_id",
                        "value": patient_barcodes
                    }
                }
            ]
        },
        "fields": "submitter_id,project.project_id,demographic,diagnoses,exposures,family_histories,follow_ups,molecular_tests,pathology_details,treatments",
        "size": "2000"
    }
    
    # Save query for manual execution
    query_file = Path('manifests/clinical_data_query.json')
    with open(query_file, 'w') as f:
        json.dump(clinical_query, f, indent=2)
    
    print(f"   ✅ Clinical data query: {query_file}")
    
    # Create file query for additional data types
    additional_files_query = {
        "filters": {
            "op": "and", 
            "content": [
                {
                    "op": "in",
                    "content": {
                        "field": "cases.submitter_id",
                        "value": patient_barcodes
                    }
                },
                {
                    "op": "in",
                    "content": {
                        "field": "data_category",
                        "value": ["Clinical", "Biospecimen", "Simple Nucleotide Variation"]
                    }
                }
            ]
        },
        "fields": "file_id,file_name,data_category,data_type,file_size,cases.submitter_id",
        "size": "5000"
    }
    
    files_query_file = Path('manifests/additional_files_query.json')
    with open(files_query_file, 'w') as f:
        json.dump(additional_files_query, f, indent=2)
    
    print(f"   ✅ Additional files query: {files_query_file}")
    
    return clinical_query, additional_files_query

def create_complete_download_plan(pairs_df, required_metadata):
    """Create complete download plan with priorities"""
    
    print(f"\\n📋 Creating Complete Download Plan...")
    
    total_slide_size = pairs_df['slide_size_mb'].sum() / 1024
    total_rna_size = pairs_df['rna_size_mb'].sum() / 1024
    
    download_plan = {
        'phase_1_essential': {
            'description': 'Core data for PathoTx-Bench training',
            'files': [
                'manifests/tcga_coad_balanced_complete.txt'
            ],
            'size_gb': round(total_slide_size + total_rna_size, 2),
            'priority': 'IMMEDIATE',
            'contains': f'{len(pairs_df)} slides + {len(pairs_df)} RNA-seq files'
        },
        'phase_2_clinical': {
            'description': 'Clinical metadata for stratification',
            'files': [
                'Query GDC using manifests/clinical_data_query.json',
                'Download clinical supplement files'
            ],
            'size_gb': 0.1,  # Estimate
            'priority': 'HIGH',
            'contains': 'Patient demographics, diagnoses, treatments'
        },
        'phase_3_molecular': {
            'description': 'Additional molecular data',
            'files': [
                'Query GDC using manifests/additional_files_query.json',
                'Download mutation and copy number files'
            ],
            'size_gb': 0.5,  # Estimate
            'priority': 'MEDIUM',
            'contains': 'Mutations, copy number, molecular subtypes'
        }
    }
    
    plan_file = Path('manifests/complete_download_plan.json')
    with open(plan_file, 'w') as f:
        json.dump(download_plan, f, indent=2)
    
    print(f"   ✅ Download plan: {plan_file}")
    
    return download_plan

def main():
    print("🎯 TCGA Metadata Verification & Planning")
    print("=" * 50)
    
    # Create 50-patient balanced subset
    print("Creating 50-patient balanced subset...")
    import subprocess
    result = subprocess.run(['python', 'scripts/create_simple_balanced_subset.py'], 
                          capture_output=True, text=True)
    if result.returncode != 0:
        print(f"❌ Failed to create balanced subset: {result.stderr}")
        return
    
    # Load the created pairs
    pairs_df = load_balanced_pairs()
    if pairs_df is None:
        return
    
    # Verify patient matching
    matching_valid = verify_patient_matching(pairs_df)
    
    # Identify required metadata
    required_metadata = identify_required_metadata(pairs_df)
    
    # Create metadata queries
    clinical_query, files_query = create_metadata_query_manifest(pairs_df)
    
    # Create complete download plan
    download_plan = create_complete_download_plan(pairs_df, required_metadata)
    
    # Final summary and recommendations
    print(f"\\n🎉 Verification & Planning Complete!")
    print("=" * 40)
    print(f"📊 Dataset Summary:")
    print(f"   • Patients: {len(pairs_df)}")
    print(f"   • Total core files: {len(pairs_df) * 2}")
    print(f"   • Core data size: {download_plan['phase_1_essential']['size_gb']} GB")
    print(f"   • Matching validation: {'✅ PASSED' if matching_valid else '❌ ISSUES FOUND'}")
    
    print(f"\\n🚀 Ready to Download!")
    print(f"   Phase 1 (Essential): gdc-client download -m manifests/tcga_coad_balanced_complete.txt -d data/")
    
    print(f"\\n📋 Additional Metadata:")
    print(f"   • Clinical data query: manifests/clinical_data_query.json")
    print(f"   • Additional files query: manifests/additional_files_query.json")
    print(f"   • Complete plan: manifests/complete_download_plan.json")
    
    print(f"\\n💡 Recommendation:")
    print(f"   1. Start with Phase 1 download (core histopathology + RNA-seq)")
    print(f"   2. Query GDC for clinical metadata while downloading")
    print(f"   3. Integrate clinical data for enhanced analysis")

if __name__ == "__main__":
    main()