#!/usr/bin/env python3
"""
Check what tissue slide images are available in GDC for TCGA-COAD
"""

import requests
import json

def query_gdc_tissue_slides():
    """Query GDC for tissue slide images in TCGA-COAD"""
    
    print("🔬 Checking GDC for TCGA-COAD Tissue Slides...")
    
    # Query for tissue slide images
    filters = {
        "op": "and",
        "content": [
            {"op": "in", "content": {"field": "cases.project.submitter_id", "value": ["TCGA-COAD"]}},
            {"op": "in", "content": {"field": "data_category", "value": ["Biospecimen"]}},
            {"op": "in", "content": {"field": "data_type", "value": ["Tissue Slide Image", "Slide Image"]}},
            {"op": "in", "content": {"field": "data_format", "value": ["SVS"]}}
        ]
    }
    
    params = {
        "filters": json.dumps(filters),
        "fields": "file_id,file_name,file_size,data_format,experimental_strategy",
        "size": "2000"
    }
    
    response = requests.get("https://api.gdc.cancer.gov/files", params=params)
    
    if response.status_code == 200:
        data = response.json()
        files = data.get('data', [])
        
        print(f"   ✅ Found {len(files)} tissue slide files")
        
        if files:
            total_size_gb = sum(f.get('file_size', 0) if isinstance(f, dict) else 0 for f in files) / (1024**3)
            
            print(f"   📊 Total size: {total_size_gb:.1f} GB")
            print(f"   📁 File formats: {set(f.get('data_format', '') if isinstance(f, dict) else '' for f in files)}")
            
            # Show sample files
            print(f"\n   📝 Sample files:")
            for i, file_info in enumerate(files[:5]):
                if isinstance(file_info, dict):
                    size_mb = file_info.get('file_size', 0) / (1024*1024)
                    print(f"      {i+1}. {file_info.get('file_name', 'unknown')} ({size_mb:.1f} MB)")
                else:
                    print(f"      {i+1}. {file_info}")
        
        return len(files) > 0, files
    
    else:
        print(f"   ❌ GDC query failed: {response.status_code}")
        return False, []

def check_alternative_formats():
    """Check for other histopathology image formats"""
    
    print(f"\n🔍 Checking Alternative Formats...")
    
    formats_to_check = ["SVS", "TIFF", "JPEG", "PNG"]
    
    for format_type in formats_to_check:
        filters = {
            "op": "and",
            "content": [
                {"op": "in", "content": {"field": "cases.project.submitter_id", "value": ["TCGA-COAD"]}},
                {"op": "in", "content": {"field": "data_format", "value": [format_type]}},
                {"op": "in", "content": {"field": "data_category", "value": ["Biospecimen"]}}
            ]
        }
        
        params = {
            "filters": json.dumps(filters),
            "fields": "file_id",
            "size": "1"
        }
        
        response = requests.get("https://api.gdc.cancer.gov/files", params=params)
        
        if response.status_code == 200:
            data = response.json()
            count = data.get('data', {}).get('pagination', {}).get('total', 0)
            print(f"   {format_type}: {count} files")

def main():
    print("🎯 GDC Tissue Slide Availability Check")
    print("=" * 50)
    
    # Check for tissue slides
    has_slides, files = query_gdc_tissue_slides()
    
    # Check alternative formats
    check_alternative_formats()
    
    print(f"\n💡 Recommendation:")
    
    if has_slides:
        print("   ✅ Tissue slides ARE available in GDC!")
        print("   ✅ Use GDC Data Transfer Tool to download .svs files")
        print("   ✅ These will work perfectly with PathoTx-Bench")
        
        print(f"\n🚀 Next Steps:")
        print("   1. Get GDC Data Transfer Tool")
        print("   2. Create manifest for tissue slide images")
        print("   3. Download .svs files to data/wsi/")
        print("   4. Update pipeline to use real tissue slides")
        
    else:
        print("   ⚠️  No tissue slides found in GDC for TCGA-COAD")
        print("   ⚠️  May be access-controlled or in different category")
        print("   ✅ Continue with your working demo pipeline")
        
        print(f"\n🔄 Alternatives:")
        print("   1. Check TCGA Data Portal directly")
        print("   2. Apply for controlled access data")
        print("   3. Use demo pipeline for development")
        print("   4. Look for publicly available histopathology datasets")

if __name__ == "__main__":
    main()