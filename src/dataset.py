#!/usr/bin/env python3
"""
Dataset classes for MIL training on histopathology images.
"""

import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
import logging
from pathlib import Path

class MILDataset(Dataset):
    """
    Multi-Instance Learning dataset for histopathology.
    Each sample is a slide with multiple patches and corresponding gene expression.
    """
    
    def __init__(self, paired_df, features_dir, expression_data, 
                 patches_per_slide=128, max_patches_cached=1000, transform=None):
        """
        Args:
            paired_df: DataFrame with paired slide-expression data
            features_dir: Directory containing extracted features
            expression_data: DataFrame with gene expression data (genes x samples)
            patches_per_slide: Number of patches to sample per slide per epoch
            max_patches_cached: Maximum number of patches to cache in memory
            transform: Optional transforms for features
        """
        self.paired_df = paired_df
        self.features_dir = features_dir
        self.expression_data = expression_data
        self.patches_per_slide = patches_per_slide
        self.max_patches_cached = max_patches_cached
        self.transform = transform
        
        self.logger = logging.getLogger(__name__)
        
        # Validate data alignment
        self._validate_data()
        
        # Cache for features and memory-mapped array
        self._feature_cache = {}
        self._cache_order = []
        self._mmap_features = None
        
        # Load features metadata and infer feature dimension dynamically
        self._load_features_metadata()
        self.feature_dim = self._infer_feature_dim()
    
    def _validate_data(self):
        """Validate that paired data aligns with expression data and filter non-gene STAR header rows."""
        # Enforce universal filtering of non-gene STAR count header rows (e.g., N_unmapped, N_multimapping)
        if isinstance(self.expression_data, pd.DataFrame):
            if 'gene_id' in self.expression_data.columns:
                self.expression_data = self.expression_data[~self.expression_data['gene_id'].astype(str).str.startswith('N_')].copy()
            if self.expression_data.index is not None:
                self.expression_data = self.expression_data[~self.expression_data.index.astype(str).str.startswith('N_')].copy()
                
        paired_barcodes = set(self.paired_df['standard_barcode'])
        expr_samples = set(self.expression_data.columns)
        
        # Find deterministic sorted intersection
        common_samples = sorted(paired_barcodes.intersection(expr_samples))
        
        if len(common_samples) == 0:
            raise ValueError("No common samples between paired data and expression data")
        
        # Filter to common samples (create copies to avoid modifying originals)
        self.paired_df = self.paired_df[self.paired_df['standard_barcode'].isin(common_samples)].copy()
        self.expression_data = self.expression_data[common_samples].copy()
        
        self.logger.info(f"Dataset initialized with {len(common_samples)} samples and {len(self.expression_data)} genes")
    
    def _load_features_metadata(self):
        """Load features metadata for mapping slides to patches."""
        metadata_path = os.path.join(self.features_dir, "features_metadata.csv")
        
        if os.path.exists(metadata_path):
            self.features_metadata = pd.read_csv(metadata_path)
            self.logger.info(f"Loaded features metadata: {len(self.features_metadata)} patches")
        else:
            # Fallback 1: check if per-slide HDF5 directory exists
            slide_h5_dir = os.path.join(self.features_dir, "slide_features")
            if os.path.exists(slide_h5_dir) and len(os.listdir(slide_h5_dir)) > 0:
                h5_files = [f for f in os.listdir(slide_h5_dir) if f.endswith('.h5')]
                self.features_metadata = pd.DataFrame({'slide_id': [Path(f).stem for f in h5_files]})
                self.logger.info(f"Using per-slide HDF5 feature bags: {len(self.features_metadata)} slides found")
            else:
                slide_feat_path = os.path.join(self.features_dir, "slide_features_metadata.csv")
                if os.path.exists(slide_feat_path):
                    self.features_metadata = pd.read_csv(slide_feat_path)
                    self.logger.info(f"Using slide-level features: {len(self.features_metadata)} slides")
                    self.patches_per_slide = 1  # Only one feature vector per slide
                else:
                    self.features_metadata = pd.DataFrame()

    def _infer_feature_dim(self):
        """Infer embedding dimension from HDF5 bags, slide_features.npy, or features.npy."""
        h5_dirs = [
            os.path.join(self.features_dir, "slide_features"),
            self.features_dir,
        ]
        for h5_dir in h5_dirs:
            if os.path.isdir(h5_dir):
                h5_files = sorted(f for f in os.listdir(h5_dir) if f.endswith('.h5'))
                for h5_name in h5_files:
                    try:
                        import h5py
                        with h5py.File(os.path.join(h5_dir, h5_name), "r") as hf:
                            if "features" in hf and hf["features"].ndim == 2:
                                return int(hf["features"].shape[1])
                            if "feature_dim" in hf.attrs:
                                return int(hf.attrs["feature_dim"])
                    except Exception:
                        continue

        for npy_name in ("slide_features.npy", "features.npy"):
            npy_path = os.path.join(self.features_dir, npy_name)
            if os.path.exists(npy_path):
                try:
                    arr = np.load(npy_path, mmap_mode='r')
                    if arr.ndim == 2:
                        return int(arr.shape[1])
                    if arr.ndim == 1:
                        return int(arr.shape[0])
                except Exception:
                    continue

        return 512
    
    def _load_features(self, slide_id):
        """Load features for a specific slide."""
        # Check cache first
        if slide_id in self._feature_cache:
            # Move to end of cache order (LRU)
            self._cache_order.remove(slide_id)
            self._cache_order.append(slide_id)
            return self._feature_cache[slide_id]
        
        # Load from disk
        slide_features = self._load_features_from_disk(slide_id)
        
        if slide_features is not None:
            # Add to cache
            self._add_to_cache(slide_id, slide_features)
        
        return slide_features
    
    def _load_features_from_disk(self, slide_id):
        """Load features for a slide from disk (HDF5 bag or monolithic npy)."""
        # Check if per-slide HDF5 bag exists
        for h5_cand in [
            os.path.join(self.features_dir, "slide_features", f"{slide_id}.h5"),
            os.path.join(self.features_dir, f"{slide_id}.h5"),
            os.path.join(self.features_dir, "slide_features", f"{Path(slide_id).stem}.h5"),
            os.path.join(self.features_dir, f"{Path(slide_id).stem}.h5")
        ]:
            if os.path.exists(h5_cand):
                try:
                    import h5py
                    with h5py.File(h5_cand, "r") as hf:
                        return hf["features"][:]
                except Exception as e:
                    self.logger.warning(f"Error reading HDF5 {h5_cand}: {e}")
                    
        # Check if we have slide-level aggregated features
        slide_feat_path = os.path.join(self.features_dir, "slide_features.npy")
        if os.path.exists(slide_feat_path):
            return self._load_slide_level_features(slide_id)
        
        # Load patch-level features
        return self._load_patch_level_features(slide_id)
    
    def _load_slide_level_features(self, slide_id):
        """Load pre-aggregated slide-level features."""
        try:
            # Load features and metadata
            features = np.load(os.path.join(self.features_dir, "slide_features.npy"))
            metadata = pd.read_csv(os.path.join(self.features_dir, "slide_features_metadata.csv"))
            
            # Find slide index
            slide_idx = metadata[metadata['slide_id'] == slide_id].index
            
            if len(slide_idx) == 0:
                self.logger.warning(f"No features found for slide: {slide_id}")
                return None
            
            return features[slide_idx[0]].reshape(1, -1)  # Shape: (1, feature_dim)
            
        except Exception as e:
            self.logger.error(f"Error loading slide-level features for {slide_id}: {e}")
            return None
    
    def _load_patch_level_features(self, slide_id):
        """Load patch-level features for a slide."""
        try:
            # Get patches for this slide
            slide_patches = self.features_metadata[
                self.features_metadata['slide_id'] == slide_id
            ]
            
            if len(slide_patches) == 0:
                self.logger.warning(f"No patches found for slide: {slide_id}")
                return None
            
            # Cache memory-mapped features array instead of re-reading from disk per slide
            if self._mmap_features is None:
                features_path = os.path.join(self.features_dir, "features.npy")
                self._mmap_features = np.load(features_path, mmap_mode='r')
            
            # Get indices for this slide's patches
            patch_indices = slide_patches.index.tolist()
            slide_features = np.array(self._mmap_features[patch_indices], copy=True)
            
            return slide_features
            
        except Exception as e:
            self.logger.error(f"Error loading patch-level features for {slide_id}: {e}")
            return None
    
    def _add_to_cache(self, slide_id, features):
        """Add features to cache with LRU eviction."""
        # Remove oldest entries if cache is full
        while len(self._feature_cache) >= self.max_patches_cached:
            oldest_slide = self._cache_order.pop(0)
            del self._feature_cache[oldest_slide]
        
        # Add new features
        self._feature_cache[slide_id] = features
        self._cache_order.append(slide_id)
    
    def _sample_patches(self, features, n_patches):
        """Sample patches from slide features."""
        if len(features) <= n_patches:
            # If we have fewer patches than requested, use all
            return features
        else:
            # Randomly sample patches
            indices = np.random.choice(len(features), size=n_patches, replace=False)
            return features[indices]
    
    def __len__(self):
        return len(self.paired_df)
    
    def __getitem__(self, idx):
        """Get a sample (slide features + expression)."""
        # Get slide info with robust ID extraction
        sample_info = self.paired_df.iloc[idx]
        
        # Try multiple column names for slide ID
        slide_id = None
        for col in ['slide_id', 'wsi_filename', 'filename', 'barcode']:
            if col in sample_info and sample_info[col]:
                slide_id = sample_info[col]
                # Extract base filename without extension
                if isinstance(slide_id, str) and '.' in slide_id:
                    slide_id = os.path.splitext(os.path.basename(slide_id))[0]
                break
        
        if slide_id is None:
            slide_id = f"slide_{idx}"
        barcode = sample_info['standard_barcode']
        
        # Load slide features (fail fast on missing feature files — never silent torch.zeros)
        slide_features = self._load_features(slide_id)
        if slide_features is None or len(slide_features) == 0:
            raise FileNotFoundError(
                f"Features not found or empty for slide '{slide_id}' in '{self.features_dir}'"
            )

        # Sample patches
        sampled_features = self._sample_patches(slide_features, self.patches_per_slide)

        # Convert to tensor (copy avoids non-writable numpy warning)
        features = torch.FloatTensor(np.array(sampled_features, copy=True))

        # Get expression data (fail fast if barcode missing)
        if barcode not in self.expression_data.columns:
            raise ValueError(f"Expression data missing for sample barcode '{barcode}'")

        expression = self.expression_data[barcode].values.copy()
        expression = torch.FloatTensor(expression)
        
        # Apply transforms if specified
        if self.transform:
            features = self.transform(features)
        
        return {
            'features': features,
            'expression': expression,
            'slide_id': slide_id,
            'barcode': barcode,
            'n_patches': len(features)
        }


class PatchDataset(Dataset):
    """Dataset for patch-level feature extraction."""
    
    def __init__(self, tile_paths, slide_ids=None, transform=None, input_size=224):
        self.tile_paths = tile_paths
        self.slide_ids = slide_ids or [None] * len(tile_paths)
        self.transform = transform
        self.input_size = input_size
    
    def __len__(self):
        return len(self.tile_paths)
    
    def __getitem__(self, idx):
        tile_path = self.tile_paths[idx]
        slide_id = self.slide_ids[idx]

        if not os.path.exists(tile_path):
            raise FileNotFoundError(f"Tile image not found: {tile_path}")

        from PIL import Image
        try:
            image = Image.open(tile_path).convert('RGB')
        except Exception as e:
            raise ValueError(f"Error loading tile image {tile_path}: {e}") from e

        if self.transform:
            image = self.transform(image)

        return image, tile_path, slide_id


def collate_mil(batch):
    """Custom collate function for MIL batches."""
    features = [item['features'] for item in batch]
    expressions = [item['expression'] for item in batch]
    slide_ids = [item['slide_id'] for item in batch]
    barcodes = [item['barcode'] for item in batch]
    n_patches = [item['n_patches'] for item in batch]
    
    # Stack expressions (these should all be the same size)
    expressions = torch.stack(expressions)
    
    # Features can have different numbers of patches, so we need to pad or pack them
    # For now, we'll pack them in a list (attention mechanisms can handle variable lengths)
    
    return {
        'features': features,  # List of tensors with shape (n_patches_i, feature_dim)
        'expression': expressions,  # Tensor with shape (batch_size, n_genes)
        'slide_ids': slide_ids,
        'barcodes': barcodes,
        'n_patches': n_patches
    }


def create_data_loaders(paired_df, features_dir, expression_data, splits,
                       batch_size=8, patches_per_slide=128, num_workers=0):
    """Create data loaders for train/val/test splits."""
    from torch.utils.data import DataLoader
    
    # Import with fallback mechanism
    try:
        from .import_utils import safe_import_from_src
        utils_funcs = safe_import_from_src('utils', ['get_samples_for_split'])
        get_samples_for_split = utils_funcs['get_samples_for_split']
    except ImportError:
        # Fallback for when utils is available directly
        try:
            from .utils import get_samples_for_split
        except ImportError:
            from utils import get_samples_for_split
    
    data_loaders = {}
    
    for split_name, patient_list in splits.items():
        # Get samples for this split
        split_df = get_samples_for_split(paired_df, patient_list)
        
        if len(split_df) == 0:
            logging.warning(f"No samples found for split: {split_name}")
            data_loaders[split_name] = None
            continue
        
        # Create dataset
        dataset = MILDataset(
            paired_df=split_df,
            features_dir=features_dir,
            expression_data=expression_data,
            patches_per_slide=patches_per_slide
        )
        
        # Create data loader
        shuffle = (split_name == 'train')
        data_loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            collate_fn=collate_mil,
            pin_memory=torch.cuda.is_available()
        )
        
        data_loaders[split_name] = data_loader
        logging.info(f"Created {split_name} loader: {len(dataset)} samples")
    
    return data_loaders