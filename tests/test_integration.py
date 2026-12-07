#!/usr/bin/env python3
"""
Integration tests for the pathotx-bench pipeline.
"""

import unittest
import os
import tempfile
import shutil
import pandas as pd
import numpy as np
import torch
from pathlib import Path

# Setup imports with path handling
current_dir = Path(__file__).parent
src_dir = current_dir.parent / 'src'
import sys
sys.path.insert(0, str(src_dir))

from utils import (
    get_tcga_barcode, create_patient_splits, 
    load_config, get_device, set_random_seeds
)


class TestPipelineIntegration(unittest.TestCase):
    """Integration tests for the complete pipeline."""
    
    def setUp(self):
        """Set up test environment."""
        self.test_dir = tempfile.mkdtemp()
        self.config = {
            'data': {
                'tile_size': 224,
                'step': 112,
                'tissue_threshold': 0.1,
                'features_dir': os.path.join(self.test_dir, 'features')
            },
            'training': {
                'model': {'fdim': 512, 'hidden': 256, 'out_dim': 100},
                'optimization': {'lr': 1e-4, 'epochs': 2, 'batch_size_slides': 2},
                'sampling': {'patches_per_slide': 4}
            },
            'expression': {
                'transform': 'log2_tpm_plus1',
                'filter_top_genes': 100
            }
        }
        
        # Create test data structure
        os.makedirs(os.path.join(self.test_dir, 'features'), exist_ok=True)
        
        # Set random seed for reproducibility
        set_random_seeds(42)
    
    def tearDown(self):
        """Clean up test environment."""
        shutil.rmtree(self.test_dir, ignore_errors=True)
    
    def create_dummy_paired_data(self, n_samples=5):
        """Create dummy paired data for testing."""
        barcodes = [f"A6-{i:04d}-01A" for i in range(n_samples)]
        
        paired_df = pd.DataFrame({
            'standard_barcode': barcodes,
            'slide_id': [f"slide_{i:03d}" for i in range(n_samples)],
            'wsi_file': [f"slide_{i:03d}.svs" for i in range(n_samples)],
            'expr_file': [f"expr_{i:03d}.txt.gz" for i in range(n_samples)]
        })
        
        return paired_df
    
    def create_dummy_expression_data(self, n_genes=100, n_samples=5):
        """Create dummy expression data."""
        barcodes = [f"A6-{i:04d}-01A" for i in range(n_samples)]
        
        # Create realistic-looking expression data
        np.random.seed(42)
        expr_data = np.random.lognormal(mean=2.0, sigma=1.0, size=(n_genes, n_samples))
        
        expression_df = pd.DataFrame(
            expr_data,
            columns=barcodes,
            index=[f"GENE_{i:05d}" for i in range(n_genes)]
        )
        
        return expression_df
    
    def create_dummy_features(self, n_samples=5, feature_dim=512):
        """Create dummy feature data."""
        # Create slide-level features
        features = np.random.randn(n_samples, feature_dim)
        feature_path = os.path.join(self.test_dir, 'features', 'slide_features.npy')
        np.save(feature_path, features)
        
        # Create metadata
        metadata = pd.DataFrame({
            'slide_id': [f"slide_{i:03d}" for i in range(n_samples)],
            'num_tiles': np.random.randint(10, 100, n_samples)
        })
        metadata_path = os.path.join(self.test_dir, 'features', 'slide_features_metadata.csv')
        metadata.to_csv(metadata_path, index=False)
        
        return feature_path, metadata_path
    
    def test_barcode_extraction(self):
        """Test TCGA barcode extraction from various formats."""
        test_cases = [
            ("TCGA-A6-2671-01A-02R-0821-07", "TCGA-A6-2671"),
            ("A6-2671-01A", "TCGA-A6-2671"),
            ("TCGA-A6-2671", "TCGA-A6-2671"),
            ("", None),
            (None, None)
        ]
        
        for input_id, expected in test_cases:
            with self.subTest(input_id=input_id):
                result = get_tcga_barcode(input_id)
                self.assertEqual(result, expected)
    
    def test_patient_splits(self):
        """Test patient-wise data splitting."""
        paired_df = self.create_dummy_paired_data(n_samples=20)
        
        splits = create_patient_splits(
            paired_df=paired_df,
            train_ratio=0.6,
            val_ratio=0.2,
            test_ratio=0.2,
            random_seed=42
        )
        
        # Check split sizes
        self.assertEqual(len(splits['train']), 12)
        self.assertEqual(len(splits['val']), 4)
        self.assertEqual(len(splits['test']), 4)
        
        # Check no overlap between splits
        all_patients = set(splits['train'] + splits['val'] + splits['test'])
        self.assertEqual(len(all_patients), 20)
        
        # Check no patient appears in multiple splits
        train_set = set(splits['train'])
        val_set = set(splits['val'])
        test_set = set(splits['test'])
        
        self.assertEqual(len(train_set.intersection(val_set)), 0)
        self.assertEqual(len(train_set.intersection(test_set)), 0)
        self.assertEqual(len(val_set.intersection(test_set)), 0)
    
    def test_config_loading(self):
        """Test configuration loading and validation."""
        # Test valid config
        device = get_device('cpu')
        self.assertEqual(device.type, 'cpu')
        
        # Test auto device detection
        device_auto = get_device('auto')
        self.assertIsInstance(device_auto, torch.device)
    
    def test_feature_data_creation(self):
        """Test creation of dummy feature data for testing."""
        n_samples = 3
        feature_dim = 256
        
        feature_path, metadata_path = self.create_dummy_features(n_samples, feature_dim)
        
        # Check files exist
        self.assertTrue(os.path.exists(feature_path))
        self.assertTrue(os.path.exists(metadata_path))
        
        # Check feature data
        features = np.load(feature_path)
        self.assertEqual(features.shape, (n_samples, feature_dim))
        
        # Check metadata
        metadata = pd.read_csv(metadata_path)
        self.assertEqual(len(metadata), n_samples)
        self.assertIn('slide_id', metadata.columns)
        self.assertIn('num_tiles', metadata.columns)
    
    def test_expression_data_creation(self):
        """Test creation of dummy expression data."""
        n_genes = 50
        n_samples = 3
        
        expr_df = self.create_dummy_expression_data(n_genes, n_samples)
        
        # Check shape
        self.assertEqual(expr_df.shape, (n_genes, n_samples))
        
        # Check that data looks reasonable (positive values after log transform)
        log_expr = np.log2(expr_df + 1)
        self.assertTrue(np.all(log_expr >= 0))
        self.assertTrue(np.all(log_expr < 20))  # Reasonable range for log2 expression
    
    def test_mil_dataset_compatibility(self):
        """Test that our dummy data works with MIL dataset."""
        from dataset import MILDataset

        # Create test data
        paired_df = self.create_dummy_paired_data(n_samples=3)
        expression_data = self.create_dummy_expression_data(n_genes=50, n_samples=3)
        feature_path, metadata_path = self.create_dummy_features(n_samples=3, feature_dim=256)

        # Create dataset
        dataset = MILDataset(
            paired_df=paired_df,
            features_dir=os.path.dirname(feature_path),
            expression_data=expression_data,
            patches_per_slide=1  # Use slide-level features
        )

        # Test dataset length
        self.assertEqual(len(dataset), 3)

        # Test getting an item
        sample = dataset[0]
        self.assertIn('features', sample)
        self.assertIn('expression', sample)
        self.assertIn('slide_id', sample)
        self.assertIn('barcode', sample)

        # Check tensor types
        self.assertIsInstance(sample['features'], torch.Tensor)
        self.assertIsInstance(sample['expression'], torch.Tensor)

        # Check shapes
        self.assertEqual(sample['features'].shape[1], 256)  # feature dimension
        self.assertEqual(sample['expression'].shape[0], 50)  # number of genes

    def test_model_compatibility(self):
        """Test that our data works with the MIL model."""
        from train_mil import MILRegressor

        # Create model
        model = MILRegressor(
            input_dim=256,
            hidden_dim=128,
            output_dim=50
        )

        # Create dummy input
        features = [torch.randn(4, 256), torch.randn(6, 256)]  # Variable length

        # Forward pass
        predictions, attention_weights = model(features)

        # Check output shapes
        self.assertEqual(predictions.shape, (2, 50))  # batch_size, n_genes
        self.assertEqual(len(attention_weights), 2)  # batch_size

    def test_end_to_end_compatibility(self):
        """Test end-to-end compatibility of all components."""
        from dataset import MILDataset, collate_mil
        from train_mil import MILRegressor
        from torch.utils.data import DataLoader

        # Create all test data
        paired_df = self.create_dummy_paired_data(n_samples=4)
        expression_data = self.create_dummy_expression_data(n_genes=20, n_samples=4)
        feature_path, metadata_path = self.create_dummy_features(n_samples=4, feature_dim=128)

        # Create dataset
        dataset = MILDataset(
            paired_df=paired_df,
            features_dir=os.path.dirname(feature_path),
            expression_data=expression_data,
            patches_per_slide=1
        )

        # Create data loader
        data_loader = DataLoader(
            dataset,
            batch_size=2,
            shuffle=False,
            collate_fn=collate_mil
        )

        # Create model
        model = MILRegressor(
            input_dim=128,
            hidden_dim=64,
            output_dim=20
        )

        # Test one batch
        batch = next(iter(data_loader))

        # Move features to proper format for model
        features = batch['features']
        targets = batch['expression']

        # Forward pass
        predictions, attention_weights = model(features)

        # Check compatibility
        self.assertEqual(predictions.shape, targets.shape)
        self.assertEqual(len(attention_weights), len(features))


if __name__ == '__main__':
    # Run tests with verbose output
    unittest.main(verbosity=2)