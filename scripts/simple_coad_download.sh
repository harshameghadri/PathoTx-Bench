#!/bin/bash

# 🎯 Expert Coach: Simple TCGA COAD Data Download
# This script will guide you through downloading colorectal cancer data

set -e

echo "🎯 TCGA Colorectal Cancer Data Download"
echo "========================================"

# Colors for output
GREEN='\033[0;32m'
BLUE='\033[0;34m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m' # No Color

# Create directories
mkdir -p manifests data/expression

echo -e "${BLUE}Step 1: Querying TCGA-COAD expression data...${NC}"

# Query COAD expression data using our Python script with better error handling
python3 - <<'EOF'
import requests
import json
import os
import pandas as pd

def query_coad_expression():
    """Query COAD expression files from GDC"""
    
    filters = {
        "op": "and",
        "content": [
            {"op": "in", "content": {"field": "cases.project.submitter_id", "value": ["TCGA-COAD"]}},
            {"op": "in", "content": {"field": "data_category", "value": ["Transcriptome Profiling"]}},
            {"op": "in", "content": {"field": "data_type", "value": ["Gene Expression Quantification"]}},
            {"op": "in", "content": {"field": "analysis.workflow_type", "value": ["HTSeq - FPKM-UQ"]}}
        ]
    }
    
    params = {
        "filters": json.dumps(filters),
        "fields": "file_id,file_name,file_size,cases.submitter_id,cases.samples.sample_type,analysis.workflow_type",
        "size": "2000"
    }
    
    response = requests.get("https://api.gdc.cancer.gov/files", params=params)
    
    if response.status_code == 200:
        data = response.json()
        print(f"Total files found: {len(data['data'])}")
        
        # Filter for primary tumor samples
        primary_files = []
        for file_info in data['data']:
            if 'cases' in file_info:
                for case in file_info['cases']:
                    if 'samples' in case and case['samples']:
                        # Check if any sample is primary tumor
                        has_primary = any(
                            sample.get('sample_type', '').startswith('Primary')
                            for sample in case['samples']
                        )
                        if has_primary:
                            primary_files.append({
                                'file_id': file_info['file_id'],
                                'file_name': file_info['file_name'],
                                'file_size': file_info['file_size'],
                                'case_id': case['submitter_id']
                            })
                            break
        
        print(f"Primary tumor files: {len(primary_files)}")
        
        if primary_files:
            # Create GDC manifest
            manifest_lines = ["id\tfilename\tmd5\tsize\tstate"]
            for f in primary_files:
                manifest_lines.append(f"{f['file_id']}\t{f['file_name']}\t\t{f['file_size']}\tlive")
            
            with open("manifests/tcga_coad_expression_manifest.txt", "w") as manifest_file:
                manifest_file.write("\n".join(manifest_lines))
            
            print("✓ Manifest created: manifests/tcga_coad_expression_manifest.txt")
            
            # Save detailed info
            df = pd.DataFrame(primary_files)
            df.to_csv("manifests/tcga_coad_expression_details.csv", index=False)
            
            total_size_gb = sum(f['file_size'] for f in primary_files) / (1024**3)
            print(f"✓ Total data size: {total_size_gb:.2f} GB")
            print(f"✓ Details saved: manifests/tcga_coad_expression_details.csv")
            
            return len(primary_files)
        else:
            print("❌ No primary tumor samples found")
            return 0
    else:
        print(f"❌ API request failed: {response.status_code}")
        return 0

# Run the query
file_count = query_coad_expression()
print(f"\n📊 Summary: Found {file_count} COAD expression files")

EOF

echo -e "\n${BLUE}Step 2: Querying TCGA-READ expression data...${NC}"

# Query READ expression data
python3 - <<'EOF'
import requests
import json
import pandas as pd

def query_read_expression():
    """Query READ expression files from GDC"""
    
    filters = {
        "op": "and",
        "content": [
            {"op": "in", "content": {"field": "cases.project.submitter_id", "value": ["TCGA-READ"]}},
            {"op": "in", "content": {"field": "data_category", "value": ["Transcriptome Profiling"]}},
            {"op": "in", "content": {"field": "data_type", "value": ["Gene Expression Quantification"]}},
            {"op": "in", "content": {"field": "analysis.workflow_type", "value": ["HTSeq - FPKM-UQ"]}}
        ]
    }
    
    params = {
        "filters": json.dumps(filters),
        "fields": "file_id,file_name,file_size,cases.submitter_id,cases.samples.sample_type",
        "size": "2000"
    }
    
    response = requests.get("https://api.gdc.cancer.gov/files", params=params)
    
    if response.status_code == 200:
        data = response.json()
        print(f"Total READ files found: {len(data['data'])}")
        
        # Filter for primary tumor samples
        primary_files = []
        for file_info in data['data']:
            if 'cases' in file_info:
                for case in file_info['cases']:
                    if 'samples' in case and case['samples']:
                        has_primary = any(
                            sample.get('sample_type', '').startswith('Primary')
                            for sample in case['samples']
                        )
                        if has_primary:
                            primary_files.append({
                                'file_id': file_info['file_id'],
                                'file_name': file_info['file_name'],
                                'file_size': file_info['file_size'],
                                'case_id': case['submitter_id']
                            })
                            break
        
        print(f"READ primary tumor files: {len(primary_files)}")
        
        if primary_files:
            # Create READ manifest
            manifest_lines = ["id\tfilename\tmd5\tsize\tstate"]
            for f in primary_files:
                manifest_lines.append(f"{f['file_id']}\t{f['file_name']}\t\t{f['file_size']}\tlive")
            
            with open("manifests/tcga_read_expression_manifest.txt", "w") as manifest_file:
                manifest_file.write("\n".join(manifest_lines))
            
            print("✓ READ Manifest created: manifests/tcga_read_expression_manifest.txt")
            
            # Save detailed info  
            df = pd.DataFrame(primary_files)
            df.to_csv("manifests/tcga_read_expression_details.csv", index=False)
            
            total_size_gb = sum(f['file_size'] for f in primary_files) / (1024**3)
            print(f"✓ READ Total data size: {total_size_gb:.2f} GB")
            
            return len(primary_files)
        else:
            print("❌ No READ primary tumor samples found")
            return 0
    else:
        print(f"❌ READ API request failed: {response.status_code}")
        return 0

# Run READ query
read_count = query_read_expression()
print(f"\n📊 READ Summary: Found {read_count} READ expression files")

EOF

echo -e "\n${GREEN}Step 3: Data Discovery Complete!${NC}"
echo "================================"

if [ -f "manifests/tcga_coad_expression_manifest.txt" ] || [ -f "manifests/tcga_read_expression_manifest.txt" ]; then
    echo "✅ Manifests created successfully!"
    echo ""
    echo "📁 Files created:"
    [ -f "manifests/tcga_coad_expression_manifest.txt" ] && echo "   • manifests/tcga_coad_expression_manifest.txt"
    [ -f "manifests/tcga_read_expression_manifest.txt" ] && echo "   • manifests/tcga_read_expression_manifest.txt"
    [ -f "manifests/tcga_coad_expression_details.csv" ] && echo "   • manifests/tcga_coad_expression_details.csv"
    [ -f "manifests/tcga_read_expression_details.csv" ] && echo "   • manifests/tcga_read_expression_details.csv"
    
    echo ""
    echo -e "${YELLOW}🚀 Next Steps:${NC}"
    echo "1. Install GDC Data Transfer Tool:"
    echo "   wget https://gdc.cancer.gov/files/public/file/gdc-client_v1.6.1_Ubuntu_x64.zip"
    echo "   # Or for Mac: gdc-client_v1.6.1_OSX_x64.tar.gz"
    echo ""
    echo "2. Download COAD data:"
    echo "   gdc-client download -m manifests/tcga_coad_expression_manifest.txt -d data/expression/"
    echo ""
    echo "3. Download READ data:"
    echo "   gdc-client download -m manifests/tcga_read_expression_manifest.txt -d data/expression/"
    echo ""
    echo "4. Continue with WSI data download:"
    echo "   bash scripts/download_wsi_data.sh"
    
else
    echo -e "${RED}❌ No manifests created. Check your internet connection.${NC}"
fi