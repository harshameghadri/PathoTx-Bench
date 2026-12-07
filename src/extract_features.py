#!/usr/bin/env python3
"""
Extract features from tiled images using pretrained CNN backbone.

Usage:
  python extract_features.py --tiles-dir data/tiles --out-dir data/features --backbone resnet18 --batch-size 64
"""

import argparse
import os
import json
import logging
from pathlib import Path
import pandas as pd
import numpy as np
from PIL import Image
import yaml

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
import timm

def setup_logging():
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    return logging.getLogger(__name__)

def load_config(config_path):
    """Load configuration from YAML file."""
    try:
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        return config
    except Exception as e:
        logging.error(f"Error loading config: {e}")
        return {}

def get_device():
    """Get the best available device."""
    if torch.cuda.is_available():
        device = torch.device('cuda')
        print(f"Using CUDA: {torch.cuda.get_device_name()}")
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        device = torch.device('mps')
        print("Using Apple Metal Performance Shaders (MPS)")
    else:
        device = torch.device('cpu')
        print("Using CPU")
    
    return device

class TileDataset(Dataset):
    """Dataset for loading image tiles."""
    
    def __init__(self, tile_paths, transform=None, input_size=224):
        self.tile_paths = tile_paths
        self.transform = transform
        self.input_size = input_size
        self.logger = logging.getLogger(__name__)
    
    def __len__(self):
        return len(self.tile_paths)
    
    def __getitem__(self, idx):
        tile_path = self.tile_paths[idx]

        if not os.path.exists(tile_path):
            raise FileNotFoundError(f"Tile image not found: {tile_path}")

        try:
            image = Image.open(tile_path).convert('RGB')
        except Exception as e:
            raise ValueError(f"Error loading image {tile_path}: {e}") from e

        if self.transform:
            image = self.transform(image)

        return image, tile_path

class FeatureExtractor:
    """Feature extractor using pretrained CNN backbone."""
    
    def __init__(self, backbone='resnet18', input_size=224, device='auto'):
        self.backbone_name = backbone
        self.input_size = input_size
        self.device = torch.device(device) if device != 'auto' else get_device()
        self.logger = logging.getLogger(__name__)
        
        # Load model
        self.model = self.load_model()
        
        # Define transforms
        self.transform = self.get_transforms()
    
    def load_model(self):
        """Load pretrained model and modify for feature extraction."""
        try:
            # Load pretrained model from timm
            model = timm.create_model(self.backbone_name, pretrained=True)
            
            # Remove classification head to get features
            if hasattr(model, 'classifier'):
                feature_dim = model.classifier.in_features
                model.classifier = nn.Identity()
            elif hasattr(model, 'head'):
                feature_dim = model.head.in_features
                model.head = nn.Identity()
            elif hasattr(model, 'fc'):
                feature_dim = model.fc.in_features
                model.fc = nn.Identity()
            else:
                # For models without clear classifier attribute
                feature_dim = None
                self.logger.warning(f"Could not determine feature dimension for {self.backbone_name}")
            
            self.feature_dim = feature_dim
            
            # Move to device and set to eval mode
            model = model.to(self.device)
            model.eval()
            
            self.logger.info(f"Loaded {self.backbone_name} with {feature_dim} features on {self.device}")
            return model
            
        except Exception as e:
            self.logger.error(f"Error loading model {self.backbone_name}: {e}")
            raise
    
    def get_transforms(self):
        """Get image preprocessing transforms."""
        return transforms.Compose([
            transforms.Resize((self.input_size, self.input_size)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])
    
    def extract_features_batch(self, images):
        """Extract features from a batch of images."""
        with torch.no_grad():
            images = images.to(self.device)
            features = self.model(images)
            
            # Ensure features are 2D (batch_size, feature_dim)
            if len(features.shape) > 2:
                features = features.view(features.size(0), -1)
            
            return features.cpu().numpy()
    
    def extract_features_from_tiles(self, tile_paths, batch_size=64):
        """Extract features from a list of tile paths."""
        # Create dataset and dataloader
        dataset = TileDataset(tile_paths, transform=self.transform, input_size=self.input_size)
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=0,  # Set to 0 for Mac compatibility
            pin_memory=self.device.type == 'cuda'
        )
        
        all_features = []
        all_paths = []
        
        self.logger.info(f"Extracting features from {len(tile_paths)} tiles...")
        
        for batch_idx, (images, paths) in enumerate(dataloader):
            # Extract features
            features = self.extract_features_batch(images)
            
            all_features.append(features)
            all_paths.extend(paths)
            
            if (batch_idx + 1) % 10 == 0:
                self.logger.info(f"Processed {(batch_idx + 1) * batch_size} tiles")
        
        # Concatenate all features
        if all_features:
            all_features = np.vstack(all_features)
            self.logger.info(f"Extracted features shape: {all_features.shape}")
        else:
            all_features = np.array([])
        
        return all_features, all_paths

def load_tiles_metadata(tiles_dir):
    """Load tiles metadata from CSV file."""
    metadata_path = os.path.join(tiles_dir, "tiles_metadata.csv")
    
    if os.path.exists(metadata_path):
        df = pd.read_csv(metadata_path)
        logging.info(f"Loaded tiles metadata: {len(df)} tiles")
        return df
    else:
        # Fallback: scan directory for tile files
        logging.warning("No tiles_metadata.csv found, scanning directory...")
        
        tile_extensions = ['.png', '.jpg', '.jpeg', '.tiff', '.tif']
        tile_paths = []
        
        for ext in tile_extensions:
            tile_paths.extend(Path(tiles_dir).rglob(f"*{ext}"))
            tile_paths.extend(Path(tiles_dir).rglob(f"*{ext.upper()}"))
        
        # Deduplicate and sort deterministically
        tile_paths = sorted(set(tile_paths), key=lambda p: str(p))
        
        # Create basic metadata
        metadata = []
        for tile_path in tile_paths:
            metadata.append({
                'tile_name': tile_path.name,
                'tile_path': str(tile_path),
                'slide_id': tile_path.parent.name
            })
        
        df = pd.DataFrame(metadata)
        logging.info(f"Found {len(df)} tile files")
        return df

def save_features_zarr(features, metadata_df, output_path):
    """Save features in Zarr format for efficient access."""
    try:
        import zarr
        
        # Create zarr group
        root = zarr.open(output_path, mode='w')
        
        # Save features
        root.create_dataset('features', data=features, chunks=True, compression='lz4')
        
        # Save metadata
        for col in metadata_df.columns:
            if metadata_df[col].dtype == 'object':
                root.attrs[f'metadata_{col}'] = metadata_df[col].tolist()
            else:
                root.create_dataset(f'metadata_{col}', data=metadata_df[col].values)
        
        logging.info(f"Saved features to Zarr: {output_path}")
        return True
        
    except ImportError:
        logging.warning("Zarr not available, falling back to numpy")
        return False
    except Exception as e:
        logging.error(f"Error saving to Zarr: {e}")
        return False

def save_features_hdf5(features, metadata_df, output_path):
    """Save features in HDF5 format."""
    try:
        import h5py
        
        with h5py.File(output_path, 'w') as f:
            # Save features
            f.create_dataset('features', data=features, compression='gzip')
            
            # Save metadata
            for col in metadata_df.columns:
                if metadata_df[col].dtype == 'object':
                    # String data
                    dt = h5py.special_dtype(vlen=str)
                    f.create_dataset(f'metadata_{col}', data=metadata_df[col].values, dtype=dt)
                else:
                    # Numeric data
                    f.create_dataset(f'metadata_{col}', data=metadata_df[col].values)
        
        logging.info(f"Saved features to HDF5: {output_path}")
        return True
        
    except ImportError:
        logging.warning("h5py not available, falling back to numpy")
        return False
    except Exception as e:
        logging.error(f"Error saving to HDF5: {e}")
        return False

def save_features_numpy(features, metadata_df, output_dir):
    """Save features as numpy arrays with separate metadata."""
    try:
        # Save features
        features_path = os.path.join(output_dir, "features.npy")
        np.save(features_path, features)
        
        # Save metadata
        metadata_path = os.path.join(output_dir, "features_metadata.csv")
        metadata_df.to_csv(metadata_path, index=False)
        
        logging.info(f"Saved features to: {features_path}")
        logging.info(f"Saved metadata to: {metadata_path}")
        return True
        
    except Exception as e:
        logging.error(f"Error saving features: {e}")
        return False

def create_slide_level_features(features, metadata_df, output_path, aggregation='mean'):
    """Create slide-level feature aggregations."""
    if aggregation not in ('mean', 'stats'):
        raise ValueError(f"Unsupported aggregation '{aggregation}'. Expected 'mean' or 'stats'.")

    try:
        slide_features = []
        
        for slide_id in metadata_df['slide_id'].unique():
            # Get features for this slide
            slide_mask = (metadata_df['slide_id'] == slide_id).to_numpy()
            slide_feat = features[slide_mask]
            
            if len(slide_feat) == 0:
                continue
            
            if aggregation == 'mean':
                slide_agg = np.mean(slide_feat, axis=0)
            else:
                # Aggregate features (mean, std, max, min) -> 4 * D
                feat_mean = np.mean(slide_feat, axis=0)
                feat_std = np.std(slide_feat, axis=0)
                feat_max = np.max(slide_feat, axis=0)
                feat_min = np.min(slide_feat, axis=0)
                slide_agg = np.concatenate([feat_mean, feat_std, feat_max, feat_min])
            
            slide_features.append({
                'slide_id': slide_id,
                'num_tiles': len(slide_feat),
                'features': slide_agg
            })
        
        if not slide_features:
            logging.warning("No slide features could be aggregated")
            return False
        
        # Convert to arrays
        slide_ids = [s['slide_id'] for s in slide_features]
        num_tiles = [s['num_tiles'] for s in slide_features]
        slide_feat_array = np.vstack([s['features'] for s in slide_features])
        
        # Save slide-level features
        slide_df = pd.DataFrame({
            'slide_id': slide_ids,
            'num_tiles': num_tiles
        })
        
        # Resolve output directory vs explicit .npy file path
        output_path_str = str(output_path)
        if output_path_str.endswith('.npy'):
            output_dir = os.path.dirname(output_path_str) or '.'
            slide_feat_path = output_path_str
        else:
            output_dir = output_path_str
            slide_feat_path = os.path.join(output_dir, "slide_features.npy")
        
        os.makedirs(output_dir, exist_ok=True)
        slide_meta_path = os.path.join(output_dir, "slide_features_metadata.csv")
        
        np.save(slide_feat_path, slide_feat_array)
        slide_df.to_csv(slide_meta_path, index=False)
        
        logging.info(f"Created slide-level features: {slide_feat_path}")
        return True
        
    except Exception as e:
        logging.error(f"Error creating slide features: {e}")
        return False

def main():
    parser = argparse.ArgumentParser(description="Extract features from tiles")
    parser.add_argument("--tiles-dir", required=True, help="Directory containing tiles")
    parser.add_argument("--out-dir", required=True, help="Output directory for features")
    parser.add_argument("--config", help="Configuration YAML file")
    parser.add_argument("--backbone", default="resnet18", help="CNN backbone model")
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size for feature extraction")
    parser.add_argument("--input-size", type=int, default=224, help="Input image size")
    parser.add_argument("--device", default="auto", help="Device to use (cuda/mps/cpu/auto)")
    parser.add_argument("--format", default="numpy", choices=["numpy", "hdf5", "zarr"],
                        help="Output format for features")
    parser.add_argument("--slide-features", action="store_true", 
                        help="Create slide-level aggregated features")
    parser.add_argument("--max-tiles", type=int, help="Maximum number of tiles to process (for testing)")
    
    args = parser.parse_args()
    logger = setup_logging()
    
    # Load config if provided
    if args.config:
        config = load_config(args.config)
        features_config = config.get('features', {})
        
        # Override with config values if not specified
        if args.backbone == "resnet18":
            args.backbone = features_config.get('backbone', 'resnet18')
        if args.batch_size == 64:
            args.batch_size = features_config.get('batch_size', 64)
        if args.input_size == 224:
            args.input_size = features_config.get('input_size', 224)
        if args.device == "auto":
            args.device = features_config.get('device', 'auto')
    
    # Check input directory
    if not os.path.exists(args.tiles_dir):
        logger.error(f"Tiles directory not found: {args.tiles_dir}")
        return 1
    
    # Create output directory
    os.makedirs(args.out_dir, exist_ok=True)
    
    # Load tiles metadata
    metadata_df = load_tiles_metadata(args.tiles_dir)
    if metadata_df.empty:
        logger.error("No tiles found")
        return 1
    
    # Limit tiles for testing
    if args.max_tiles:
        metadata_df = metadata_df.head(args.max_tiles)
        logger.info(f"Limited to {len(metadata_df)} tiles for testing")
    
    # Get tile paths
    tile_paths = metadata_df['tile_path'].tolist()
    
    # Verify tile files exist
    existing_paths = []
    existing_indices = []
    for i, path in enumerate(tile_paths):
        if os.path.exists(path):
            existing_paths.append(path)
            existing_indices.append(i)
        else:
            logger.warning(f"Tile file not found: {path}")
    
    if not existing_paths:
        logger.error("No tile files found on disk")
        return 1
    
    # Filter metadata to existing files
    metadata_df = metadata_df.iloc[existing_indices].reset_index(drop=True)
    logger.info(f"Processing {len(existing_paths)} existing tile files")
    
    # Initialize feature extractor
    try:
        extractor = FeatureExtractor(
            backbone=args.backbone,
            input_size=args.input_size,
            device=args.device
        )
    except Exception as e:
        logger.error(f"Failed to initialize feature extractor: {e}")
        return 1
    
    # Extract features
    try:
        features, processed_paths = extractor.extract_features_from_tiles(
            existing_paths, batch_size=args.batch_size
        )
        
        if features.size == 0:
            logger.error("No features extracted")
            return 1
        
    except Exception as e:
        logger.error(f"Feature extraction failed: {e}")
        return 1
    
    # Save features
    success = False
    
    if args.format == "zarr":
        zarr_path = os.path.join(args.out_dir, "features.zarr")
        success = save_features_zarr(features, metadata_df, zarr_path)
    elif args.format == "hdf5":
        hdf5_path = os.path.join(args.out_dir, "features.h5")
        success = save_features_hdf5(features, metadata_df, hdf5_path)
    
    if not success or args.format == "numpy":
        success = save_features_numpy(features, metadata_df, args.out_dir)
    
    if not success:
        logger.error("Failed to save features")
        return 1
    
    # Create slide-level features if requested
    if args.slide_features:
        create_slide_level_features(features, metadata_df, args.out_dir)
    
    # Save extraction summary
    summary = {
        'total_tiles_processed': len(features),
        'feature_dimension': features.shape[1],
        'backbone': args.backbone,
        'input_size': args.input_size,
        'batch_size': args.batch_size,
        'device': str(extractor.device),
        'output_format': args.format
    }
    
    summary_path = os.path.join(args.out_dir, "extraction_summary.json")
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    
    logger.info(f"Feature extraction completed successfully")
    logger.info(f"Features shape: {features.shape}")
    logger.info(f"Summary saved to: {summary_path}")
    
    return 0

if __name__ == "__main__":
    exit(main())