#!/usr/bin/env python3
"""
Expert Coach: Comprehensive TCGA COAD Data Download Script
This script will guide you through downloading the complete colorectal cancer dataset.
"""

import requests
import json
import os
import sys
from pathlib import Path
import pandas as pd

def setup_imports():
    """Setup imports from src directory"""
    current_dir = Path(__file__).parent
    src_dir = current_dir.parent / 'src'
    sys.path.insert(0, str(src_dir))

setup_imports()

def query_tcga_projects():
    """Get available TCGA projects"""
    url = "https://api.gdc.cancer.gov/projects"
    params = {
        "filters": json.dumps({
            "op": "in",
            "content": {
                "field": "program.name",
                "value": ["TCGA"]
            }
        }),
        "fields": "submitter_id,name,primary_site,disease_type",
        "size": "1000"
    }
    
    response = requests.get(url, params=params)
    return response.json()

def query_expression_files(project_id, max_files=None):
    """Query expression files for a specific project"""
    url = "https://api.gdc.cancer.gov/files"
    
    filters = {
        "op": "and",
        "content": [
            {
                "op": "in",
                "content": {
                    "field": "cases.project.submitter_id",
                    "value": [project_id]
                }
            },
            {
                "op": "in", 
                "content": {
                    "field": "data_category",
                    "value": ["Transcriptome Profiling"]
                }
            },
            {
                "op": "in",
                "content": {
                    "field": "data_type", 
                    "value": ["Gene Expression Quantification"]
                }
            },
            {
                "op": "in",
                "content": {
                    "field": "analysis.workflow_type",
                    "value": ["HTSeq - FPKM-UQ", "HTSeq - Counts"]
                }
            }
        ]
    }
    
    params = {
        "filters": json.dumps(filters),
        "fields": "file_id,file_name,file_size,cases.submitter_id,cases.samples.sample_type,analysis.workflow_type",
        "size": str(max_files) if max_files else "2000"
    }
    
    response = requests.get(url, params=params)
    if response.status_code == 200:
        return response.json()
    else:
        print(f"Error querying files: {response.status_code}")
        return None

def main():
    print("🎯 TCGA Colorectal Cancer Data Discovery")
    print("=" * 50)
    
    # Step 1: Check available projects
    print("\n1. Checking available TCGA projects...")
    projects = query_tcga_projects()
    
    colorectal_projects = []
    for project in projects['data']:
        if 'colon' in project['primary_site'].lower() or 'rectum' in project['primary_site'].lower():
            colorectal_projects.append(project)
            print(f"   ✓ {project['submitter_id']}: {project['name']}")
            print(f"     Primary site: {project['primary_site']}")
    
    if not colorectal_projects:
        print("   ❌ No colorectal projects found")
        return
    
    # Step 2: Query expression files for each project
    print("\n2. Querying expression data availability...")
    
    all_files_info = []
    
    for project in colorectal_projects:
        project_id = project['submitter_id']
        print(f"\n   Checking {project_id}...")
        
        files_data = query_expression_files(project_id)
        if files_data and 'data' in files_data:
            files = files_data['data']
            
            # Filter for primary tumor samples
            primary_tumor_files = []
            for file_info in files:
                if 'cases' in file_info:
                    for case in file_info['cases']:
                        if 'samples' in case:
                            for sample in case['samples']:
                                if sample.get('sample_type', '').startswith('Primary'):
                                    primary_tumor_files.append({
                                        'project': project_id,
                                        'file_id': file_info['file_id'],
                                        'file_name': file_info['file_name'],
                                        'file_size_mb': round(file_info['file_size'] / 1024 / 1024, 2),
                                        'case_id': case['submitter_id'],
                                        'workflow': file_info.get('analysis', [{}])[0].get('workflow_type', 'Unknown'),
                                        'sample_type': sample['sample_type']
                                    })
                                    break
            
            print(f"   ✓ Found {len(primary_tumor_files)} primary tumor samples")
            all_files_info.extend(primary_tumor_files)
        else:
            print(f"   ❌ No expression data found for {project_id}")
    
    # Step 3: Summarize findings
    print("\n3. Summary of available data:")
    print("-" * 30)
    
    if all_files_info:
        df = pd.DataFrame(all_files_info)
        
        print(f"Total samples found: {len(df)}")
        print(f"Total data size: {df['file_size_mb'].sum():.1f} MB")
        
        print("\nBy project:")
        for project in df['project'].unique():
            project_files = df[df['project'] == project]
            print(f"  {project}: {len(project_files)} samples ({project_files['file_size_mb'].sum():.1f} MB)")
        
        print("\nBy workflow:")
        for workflow in df['workflow'].unique():
            workflow_files = df[df['workflow'] == workflow]
            print(f"  {workflow}: {len(workflow_files)} samples")
        
        # Save detailed manifest
        manifest_file = "manifests/tcga_colorectal_detailed_manifest.csv"
        os.makedirs("manifests", exist_ok=True)
        df.to_csv(manifest_file, index=False)
        print(f"\nDetailed manifest saved to: {manifest_file}")
        
        # Create GDC download manifests
        print("\n4. Creating download manifests...")
        
        for project in df['project'].unique():
            project_files = df[df['project'] == project]
            
            # Create GDC manifest format
            gdc_manifest_lines = ["id\tfilename\tmd5\tsize\tstate"]
            for _, row in project_files.iterrows():
                gdc_manifest_lines.append(f"{row['file_id']}\t{row['file_name']}\t\t{int(row['file_size_mb']*1024*1024)}\tlive")
            
            gdc_manifest_file = f"manifests/{project.lower()}_gdc_manifest.txt"
            with open(gdc_manifest_file, 'w') as f:
                f.write('\n'.join(gdc_manifest_lines))
            
            print(f"   ✓ {project} GDC manifest: {gdc_manifest_file}")
        
        print("\n🎉 Data discovery completed!")
        print("\nNext steps:")
        print("1. Install gdc-client: https://gdc.cancer.gov/access-data/gdc-data-transfer-tool")
        print("2. Download data using: gdc-client download -m manifests/tcga-coad_gdc_manifest.txt")
        print("3. Run the full pipeline with real data")
        
    else:
        print("❌ No data found. Check your internet connection and try again.")

if __name__ == "__main__":
    main()