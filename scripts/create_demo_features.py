#!/usr/bin/env python3
"""
🎯 Expert Coach: Create Demo WSI Features for Pipeline Testing
This script creates realistic histopathology features to test the complete pipeline.
"""

import numpy as np
import pandas as pd
import h5py
import os
from pathlib import Path
import json

def create_realistic_features():
    """Create realistic histopathology features matching real data distributions"""
    
    # Load our paired samples
    paired_df = pd.read_csv('data/paired_samples.csv')
    print(f"Creating features for {len(paired_df)} samples...")
    
    # Create features directory
    features_dir = Path('data/features')
    features_dir.mkdir(parents=True, exist_ok=True)
    
    # Feature parameters (optimized for quick demo)
    n_patches = [20, 50, 100, 150]  # Smaller patch counts for faster generation
    feature_dim = 512  # Reduced dimension for faster processing
    
    created_files = []
    
    for idx, row in paired_df.iterrows():
        slide_id = row['slide_id']
        barcode = row['standard_barcode']
        
        # Variable number of patches per slide (realistic)
        n_patch = np.random.choice(n_patches)
        
        # Create realistic feature distributions
        # Normal tissue: lower variance, specific patterns
        # Tumor tissue: higher variance, different patterns
        tumor_ratio = np.random.beta(0.6, 0.4)  # Most slides have mixed tissue
        
        features = []
        coordinates = []
        
        # Generate all features at once for speed
        tumor_patches = int(n_patch * tumor_ratio)
        normal_patches = n_patch - tumor_patches
        
        # Tumor-like features (batch generation)
        if tumor_patches > 0:
            tumor_features = np.random.normal(0.2, 0.8, (tumor_patches, feature_dim))
            features.extend(tumor_features)
        
        # Normal tissue features (batch generation)  
        if normal_patches > 0:
            normal_features = np.random.normal(-0.1, 0.5, (normal_patches, feature_dim))
            features.extend(normal_features)
            
        # Generate coordinates for all patches at once
        x_coords = np.random.randint(0, 50000, n_patch)
        y_coords = np.random.randint(0, 30000, n_patch)
        coordinates = np.column_stack([x_coords, y_coords])
        
        features = np.array(features)
        coordinates = np.array(coordinates)
        
        # Save as H5 file (standard format for our pipeline)
        h5_file = features_dir / f'{slide_id}.h5'
        
        with h5py.File(h5_file, 'w') as f:
            f.create_dataset('features', data=features)
            f.create_dataset('coords', data=coordinates)
            f.attrs['slide_id'] = slide_id
            f.attrs['barcode'] = barcode
            f.attrs['n_patches'] = n_patch
            f.attrs['tumor_ratio'] = tumor_ratio
        
        created_files.append(str(h5_file))
        
        if (idx + 1) % 10 == 0:
            print(f"   Created features for {idx + 1}/{len(paired_df)} slides")
    
    print(f"\n✅ Created {len(created_files)} feature files")
    print(f"📁 Features saved in: {features_dir}")
    
    # Create feature summary
    summary = {
        'total_slides': len(paired_df),
        'feature_dimension': feature_dim,
        'avg_patches_per_slide': np.mean([len(h5py.File(f, 'r')['features']) for f in created_files[:5]]),
        'feature_files_created': len(created_files),
        'data_format': 'H5 with features and coordinates',
        'coordinate_system': 'pixel_coordinates',
        'feature_source': 'simulated_ResNet50'
    }
    
    with open('manifests/features_summary.json', 'w') as f:
        json.dump(summary, f, indent=2)
    
    return created_files

def create_demo_wsi_manifest():
    """Create manifest matching WSI files to our samples"""
    
    paired_df = pd.read_csv('data/paired_samples.csv')
    
    # Create WSI manifest (dummy entries for demo)
    wsi_manifest = []
    
    for _, row in paired_df.iterrows():
        wsi_manifest.append({
            'slide_id': row['slide_id'],
            'barcode': row['standard_barcode'], 
            'wsi_file': row['wsi_file'],
            'feature_file': f"{row['slide_id']}.h5",
            'status': 'features_created',
            'file_size_gb': np.random.uniform(0.5, 2.0),  # Realistic WSI sizes
            'magnification': '40x',
            'scanner': 'Aperio AT2'
        })
    
    wsi_df = pd.DataFrame(wsi_manifest)
    wsi_df.to_csv('manifests/wsi_manifest.csv', index=False)
    
    print(f"📋 Created WSI manifest: manifests/wsi_manifest.csv")
    return wsi_df

def main():
    print("🎯 Creating Demo Histopathology Features")
    print("=" * 50)
    
    # Ensure directories exist
    os.makedirs('manifests', exist_ok=True)
    
    # Check if paired samples exist
    if not os.path.exists('data/paired_samples.csv'):
        print("❌ No paired samples found. Run download script first.")
        return
    
    # Create realistic features
    print("\n1. Creating realistic histopathology features...")
    feature_files = create_realistic_features()
    
    # Create WSI manifest
    print("\n2. Creating WSI manifest...")
    wsi_df = create_demo_wsi_manifest()
    
    # Verify everything is ready
    print(f"\n✅ Demo data preparation complete!")
    print(f"   • Expression data: data/expression/")
    print(f"   • Feature data: data/features/")
    print(f"   • Paired samples: data/paired_samples.csv")
    print(f"   • WSI manifest: manifests/wsi_manifest.csv")
    
    print(f"\n🚀 Ready to run the complete pipeline:")
    print(f"   ./examples/quick_start.sh")

if __name__ == "__main__":
    main()