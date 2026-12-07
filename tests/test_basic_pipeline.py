#!/usr/bin/env python3
"""
Basic unit tests for the pathotx-bench pipeline.
"""

import unittest
import os
import tempfile
import shutil
import numpy as np
import pandas as pd
import torch
from unittest.mock import patch, MagicMock

# Import modules to test
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from utils import (
    get_tcga_barcode, set_random_seeds, get_device,
    create_patient_splits, compute_correlation_metrics,
    filter_star_header_rows, load_expression_data
)
from dataset import MILDataset, collate_mil
from models.linear_baselines import LinearBaseline, MeanPredictor, create_baseline_suite, benchmark_baselines
from models.transformer_models import (
    MultiScaleFeatureExtractor, PositionalEncoding, HierarchicalTransformerBlock,
    M2OSTRegressor, CrossModalTransformer, FoundationModelAdapter, HybridTransformerMIL,
    create_transformer_suite
)
from benchmark_suite import BenchmarkSuite


class TestUtils(unittest.TestCase):
    """Test utility functions."""
    
    def test_get_tcga_barcode(self):
        """Test TCGA barcode extraction."""
        # Test standard format (extracts 12-char patient submitter ID)
        self.assertEqual(get_tcga_barcode("TCGA-A6-2671-01A"), "TCGA-A6-2671")
        self.assertEqual(get_tcga_barcode("TCGA-A6-2671-01A-02R"), "TCGA-A6-2671")
        
        # Test edge cases
        self.assertEqual(get_tcga_barcode(""), None)
        self.assertEqual(get_tcga_barcode(None), None)
    
    def test_set_random_seeds(self):
        """Test random seed setting."""
        set_random_seeds(42)
        
        # Test numpy
        rand1 = np.random.random()
        set_random_seeds(42)
        rand2 = np.random.random()
        self.assertEqual(rand1, rand2)
        
        # Test torch
        set_random_seeds(42)
        torch_rand1 = torch.rand(1).item()
        set_random_seeds(42)
        torch_rand2 = torch.rand(1).item()
        self.assertEqual(torch_rand1, torch_rand2)
    
    def test_get_device(self):
        """Test device selection."""
        device = get_device('cpu')
        self.assertEqual(device.type, 'cpu')
        
        device_auto = get_device('auto')
        self.assertIsInstance(device_auto, torch.device)
    
    def test_create_patient_splits(self):
        """Test patient splitting."""
        # Create dummy data
        barcodes = [f"patient_{i:03d}" for i in range(100)]
        paired_df = pd.DataFrame({
            'patient_barcode': barcodes * 2,  # Duplicate to simulate multiple samples per patient
            'sample_id': range(200)
        })
        
        splits = create_patient_splits(
            paired_df, 
            train_ratio=0.7, 
            val_ratio=0.15, 
            test_ratio=0.15,
            random_seed=42
        )
        
        # Check split sizes
        self.assertEqual(len(splits['train']), 70)
        self.assertEqual(len(splits['val']), 15)
        self.assertEqual(len(splits['test']), 15)
        
        # Check no overlap
        all_patients = set(splits['train'] + splits['val'] + splits['test'])
        self.assertEqual(len(all_patients), 100)
    
    def test_correlation_metrics(self):
        """Test correlation metric computation."""
        # Perfect correlation
        y_true = np.array([1, 2, 3, 4, 5])
        y_pred = np.array([1, 2, 3, 4, 5])
        
        metrics = compute_correlation_metrics(y_true, y_pred)
        self.assertAlmostEqual(metrics['pearson'], 1.0, places=5)
        self.assertAlmostEqual(metrics['spearman'], 1.0, places=5)
        
        # No correlation
        y_true = np.array([1, 2, 3, 4, 5])
        y_pred = np.array([5, 4, 3, 2, 1])
        
        metrics = compute_correlation_metrics(y_true, y_pred)
        self.assertAlmostEqual(metrics['pearson'], -1.0, places=5)
        self.assertAlmostEqual(metrics['spearman'], -1.0, places=5)


class TestDataset(unittest.TestCase):
    """Test dataset functionality."""
    
    def setUp(self):
        """Set up test data."""
        self.temp_dir = tempfile.mkdtemp()
        
        # Create dummy paired data
        self.paired_df = pd.DataFrame({
            'standard_barcode': ['patient_001', 'patient_002', 'patient_003'],
            'slide_id': ['slide_001', 'slide_002', 'slide_003']
        })
        
        # Create dummy expression data
        self.expression_data = pd.DataFrame(
            np.random.randn(100, 3),  # 100 genes, 3 samples
            columns=['patient_001', 'patient_002', 'patient_003']
        )
        
        # Create dummy features directory structure
        self.features_dir = os.path.join(self.temp_dir, 'features')
        os.makedirs(self.features_dir)
        
        # Create dummy slide-level features
        slide_features = np.random.randn(3, 512)  # 3 slides, 512 features
        np.save(os.path.join(self.features_dir, 'slide_features.npy'), slide_features)
        
        slide_metadata = pd.DataFrame({
            'slide_id': ['slide_001', 'slide_002', 'slide_003'],
            'num_tiles': [100, 150, 120]
        })
        slide_metadata.to_csv(os.path.join(self.features_dir, 'slide_features_metadata.csv'), index=False)
    
    def tearDown(self):
        """Clean up test data."""
        shutil.rmtree(self.temp_dir)
    
    def test_mil_dataset_init(self):
        """Test MIL dataset initialization."""
        dataset = MILDataset(
            paired_df=self.paired_df,
            features_dir=self.features_dir,
            expression_data=self.expression_data,
            patches_per_slide=1  # Use slide-level features
        )
        
        self.assertEqual(len(dataset), 3)
        self.assertIsInstance(dataset.expression_data, pd.DataFrame)
    
    def test_mil_dataset_getitem(self):
        """Test MIL dataset item retrieval."""
        dataset = MILDataset(
            paired_df=self.paired_df,
            features_dir=self.features_dir,
            expression_data=self.expression_data,
            patches_per_slide=1
        )
        
        sample = dataset[0]
        
        self.assertIn('features', sample)
        self.assertIn('expression', sample)
        self.assertIn('slide_id', sample)
        self.assertIn('barcode', sample)
        
        self.assertIsInstance(sample['features'], torch.Tensor)
        self.assertIsInstance(sample['expression'], torch.Tensor)
    
    def test_collate_mil(self):
        """Test MIL collate function."""
        # Create dummy batch
        batch = [
            {
                'features': torch.randn(5, 512),
                'expression': torch.randn(100),
                'slide_id': 'slide_001',
                'barcode': 'patient_001',
                'n_patches': 5
            },
            {
                'features': torch.randn(3, 512),
                'expression': torch.randn(100),
                'slide_id': 'slide_002',
                'barcode': 'patient_002',
                'n_patches': 3
            }
        ]
        
        collated = collate_mil(batch)
        
        self.assertIn('features', collated)
        self.assertIn('expression', collated)
        self.assertEqual(len(collated['features']), 2)  # Batch size
        self.assertEqual(collated['expression'].shape, (2, 100))


class TestPipelineIntegration(unittest.TestCase):
    """Integration tests for pipeline components."""
    
    def setUp(self):
        """Set up integration test environment."""
        self.temp_dir = tempfile.mkdtemp()
    
    def tearDown(self):
        """Clean up integration test environment."""
        shutil.rmtree(self.temp_dir)
    
    @patch('requests.get')
    def test_download_tcga_api_call(self, mock_get):
        """Test TCGA download API call format."""
        # Mock successful API response using authentic GDC data.hits schema
        mock_response = MagicMock()
        mock_response.json.return_value = {
            'data': {
                'hits': [
                    {
                        'file_id': 'test_id',
                        'file_name': 'test_file.txt',
                        'file_size': 1000,
                        'md5sum': 'test_md5',
                        'cases': [
                            {
                                'case_id': 'test_case',
                                'samples': [
                                    {'sample_type': 'Primary Tumor'}
                                ]
                            }
                        ]
                    }
                ],
                'pagination': {'count': 1, 'total': 1}
            }
        }
        mock_response.raise_for_status = MagicMock()
        mock_get.return_value = mock_response
        
        # Import and test
        from download_tcga import query_gdc_files
        import logging
        
        logger = logging.getLogger()
        files = query_gdc_files('TCGA-COAD', 'HTSeq - FPKM-UQ', logger)
        
        self.assertEqual(len(files), 1)
        self.assertEqual(files[0]['file_id'], 'test_id')
        
        # Verify API was called correctly
        mock_get.assert_called_once()
        call_args = mock_get.call_args
        self.assertIn('params', call_args[1])
    
    def test_config_loading(self):
        """Test configuration loading."""
        import yaml
        from utils import load_config
        
        # Create test config
        test_config = {
            'project': {'name': 'test'},
            'data': {'tile_size': 256}
        }
        
        config_path = os.path.join(self.temp_dir, 'test_config.yaml')
        with open(config_path, 'w') as f:
            yaml.dump(test_config, f)
        
        loaded_config = load_config(config_path)
        self.assertEqual(loaded_config['project']['name'], 'test')
        self.assertEqual(loaded_config['data']['tile_size'], 256)


class TestLinearBaselinesEdgeCases(unittest.TestCase):
    """Test LinearBaseline and MeanPredictor on edge cases (0, 1, small samples)."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_zero_samples_handling(self):
        """Verify models handle 0 samples without crashing."""
        model = LinearBaseline(model_type='ridge')
        model.fit([], torch.empty((0, 10)))
        self.assertFalse(model.is_fitted)

        preds = model.predict([])
        self.assertEqual(preds.shape[0], 0)

        metrics = model.evaluate([], torch.empty((0, 10)))
        self.assertEqual(metrics['mean_mse'], 0.0)

    def test_single_sample_handling(self):
        """Verify models fit and predict on 1 sample without crashing."""
        model = LinearBaseline(model_type='ridge')
        feat = [torch.randn(5, 512)]
        expr = torch.randn(1, 20)

        model.fit(feat, expr)
        self.assertTrue(model.is_fitted)

        preds = model.predict(feat)
        self.assertEqual(preds.shape, (1, 20))

        # Evaluate on 1 sample
        metrics = model.evaluate(feat, expr)
        self.assertIn('mean_mse', metrics)
        self.assertIn('median_pearson', metrics)
        self.assertEqual(metrics['median_pearson'], 0.0)

    def test_numpy_and_tensor_inputs(self):
        """Verify models accept 2D numpy arrays and torch tensors directly."""
        model = LinearBaseline(model_type='ridge')
        X = np.random.randn(10, 64)
        y = np.random.randn(10, 5)

        model.fit(X, y)
        self.assertTrue(model.is_fitted)
        preds = model.predict(X)
        self.assertEqual(preds.shape, (10, 5))

        metrics = model.evaluate(X, y)
        self.assertIn('mean_mse', metrics)

    def test_mean_predictor_edge_cases(self):
        """Verify MeanPredictor handles 0, 1, and N samples."""
        mp = MeanPredictor()
        # 0 samples
        mp.fit([], torch.empty((0, 10)))
        self.assertFalse(mp.is_fitted)

        # 1 sample
        y_1 = torch.tensor([[1.0, 2.0, 3.0]])
        mp.fit([torch.randn(5, 10)], y_1)
        self.assertTrue(mp.is_fitted)
        preds = mp.predict([torch.randn(5, 10), torch.randn(3, 10)])
        self.assertEqual(preds.shape, (2, 3))
        np.testing.assert_allclose(preds[0], [1.0, 2.0, 3.0])

    def test_benchmark_baselines_with_none_val(self):
        """Verify benchmark_baselines runs cleanly when val is None."""
        X_train = [torch.randn(10, 32) for _ in range(5)]
        y_train = torch.randn(5, 10)
        results = benchmark_baselines(X_train, y_train, features_val=None, expressions_val=None, save_dir=self.temp_dir)
        self.assertIn('ridge', results)
        self.assertNotIn('error', results['ridge'])


class TestTransformerModelsFixes(unittest.TestCase):
    """Test transformer models with various batch sizes and patch counts."""

    def test_multiscale_feature_extractor_various_shapes(self):
        """Test MultiScaleFeatureExtractor with 1D, 2D, and 3D inputs."""
        extractor = MultiScaleFeatureExtractor(input_dim=512, hidden_dims=[256, 128, 128], num_heads=8)
        
        # 2D input: (n_patches, input_dim)
        x_2d = torch.randn(32, 512)
        out_2d = extractor(x_2d)
        self.assertEqual(out_2d.shape, (32, 512))

        # 3D input: (batch_size, n_patches, input_dim)
        x_3d = torch.randn(4, 16, 512)
        out_3d = extractor(x_3d)
        self.assertEqual(out_3d.shape, (4, 16, 512))

        # 1D input: (input_dim,)
        x_1d = torch.randn(512)
        out_1d = extractor(x_1d)
        self.assertEqual(out_1d.shape[-1], 512)

    def test_m2ost_regressor_arbitrary_patches(self):
        """Test M2OSTRegressor with varying patch sizes (1, 32, 100 patches) without size mismatch errors."""
        model = M2OSTRegressor(input_dim=512, d_model=128, n_heads=8, n_layers=2, n_genes=50)

        # Batch of slides with variable patch counts
        features_list = [
            torch.randn(1, 512),    # 1 patch (slide-level)
            torch.randn(32, 512),   # 32 patches
            torch.randn(150, 512),  # 150 patches
        ]

        preds, attn_weights = model(features_list)
        self.assertEqual(preds.shape, (3, 50))
        self.assertEqual(len(attn_weights), 3)
        self.assertEqual(attn_weights[0].shape[-1], 1)
        self.assertEqual(attn_weights[1].shape[-1], 32)
        self.assertEqual(attn_weights[2].shape[-1], 150)

    def test_m2ost_large_regressor(self):
        """Test larger M2OST model avoiding shape mismatch on embed_dim=512."""
        model = M2OSTRegressor(input_dim=512, d_model=256, n_heads=8, n_layers=3, n_genes=20)
        features_list = [torch.randn(64, 512), torch.randn(128, 512)]
        preds, attn_weights = model(features_list)
        self.assertEqual(preds.shape, (2, 20))

    def test_positional_encoding_dynamic_expansion(self):
        """Test positional encoding when seq_len exceeds default max_len."""
        pe = PositionalEncoding(d_model=64, max_len=10)
        # Input with sequence length 50 > max_len 10
        x = torch.randn(2, 50, 64)
        out = pe(x)
        self.assertEqual(out.shape, (2, 50, 64))

    def test_cross_modal_and_foundation_adapters(self):
        """Test CrossModalTransformer and FoundationModelAdapter."""
        cm = CrossModalTransformer(image_dim=512, genomic_dim=30, d_model=128)
        img_feat = torch.randn(4, 10, 512)
        gen_prior = torch.randn(4, 30)
        out_cm = cm(img_feat, gen_prior)
        self.assertEqual(out_cm.shape, (4, 30))

        fa = FoundationModelAdapter(foundation_dim=512, n_genes=30)
        out_fa = fa(torch.randn(4, 512))
        self.assertEqual(out_fa.shape, (4, 30))

    def test_hybrid_transformer_mil(self):
        """Test HybridTransformerMIL forward pass."""
        hybrid = HybridTransformerMIL(input_dim=512, d_model=128, n_genes=25, use_cross_modal=True)
        feats = [torch.randn(8, 512), torch.randn(12, 512)]
        prior = torch.randn(2, 25)
        out = hybrid(feats, genomic_prior=prior)
        self.assertIn('predictions', out)
        self.assertEqual(out['predictions'].shape, (2, 25))


class TestStarCountHeaderFiltering(unittest.TestCase):
    """Test universal filtering of non-gene STAR count header rows (N_unmapped, etc.)."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_filter_star_header_rows_function(self):
        """Test filter_star_header_rows removes N_ rows from index and columns."""
        data = {
            'sample_1': [100, 200, 50, 10, 5],
            'sample_2': [150, 250, 60, 15, 8]
        }
        index = ['ENSG00000001', 'ENSG00000002', 'N_unmapped', 'N_multimapping', 'N_noFeature']
        df = pd.DataFrame(data, index=index)

        cleaned = filter_star_header_rows(df)
        self.assertEqual(len(cleaned), 2)
        self.assertNotIn('N_unmapped', cleaned.index)
        self.assertNotIn('N_multimapping', cleaned.index)
        self.assertNotIn('N_noFeature', cleaned.index)

    def test_load_expression_data_star_tsv(self):
        """Test load_expression_data on TSV with STAR metadata headers."""
        tsv_content = (
            "gene_id\tgene_name\tunstranded\n"
            "N_unmapped\tN_unmapped\t12345\n"
            "N_multimapping\tN_multimapping\t6789\n"
            "N_noFeature\tN_noFeature\t4321\n"
            "ENSG000001\tTP53\t500\n"
            "ENSG000002\tCD8A\t800\n"
        )
        tsv_path = os.path.join(self.temp_dir, "star_counts.tsv")
        with open(tsv_path, "w") as f:
            f.write(tsv_content)

        expr_df = load_expression_data(tsv_path, transform='none')
        self.assertIsNotNone(expr_df)
        self.assertEqual(len(expr_df), 2)
        self.assertIn('ENSG000001', expr_df.index)
        self.assertNotIn('N_unmapped', expr_df.index)

    def test_mildataset_filters_star_rows(self):
        """Test MILDataset filters N_ rows from expression_data upon init."""
        paired_df = pd.DataFrame({
            'standard_barcode': ['pat_1', 'pat_2'],
            'slide_id': ['slide_1', 'slide_2']
        })
        expr_df = pd.DataFrame({
            'pat_1': [10.0, 20.0, 999.0],
            'pat_2': [15.0, 25.0, 888.0]
        }, index=['ENSG001', 'ENSG002', 'N_ambiguous'])

        features_dir = os.path.join(self.temp_dir, "features")
        os.makedirs(features_dir, exist_ok=True)
        np.save(os.path.join(features_dir, "slide_features.npy"), np.random.randn(2, 512))
        pd.DataFrame({'slide_id': ['slide_1', 'slide_2']}).to_csv(
            os.path.join(features_dir, "slide_features_metadata.csv"), index=False
        )

        dataset = MILDataset(paired_df, features_dir, expr_df, patches_per_slide=1)
        self.assertEqual(len(dataset.expression_data), 2)
        self.assertNotIn('N_ambiguous', dataset.expression_data.index)


class TestBenchmarkSuiteRunAll(unittest.TestCase):
    """Test BenchmarkSuite.run_all_benchmarks method."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_run_all_benchmarks_numpy_inputs(self):
        """Verify run_all_benchmarks works with 2D numpy arrays."""
        suite = BenchmarkSuite(output_dir=os.path.join(self.temp_dir, "results"), device='cpu')

        train_feats = np.random.randn(8, 512)
        train_exprs = np.random.randn(8, 20)
        val_feats = np.random.randn(4, 512)
        val_exprs = np.random.randn(4, 20)
        test_feats = np.random.randn(4, 512)
        test_exprs = np.random.randn(4, 20)

        results = suite.run_all_benchmarks(
            train_features=train_feats,
            train_expressions=train_exprs,
            val_features=val_feats,
            val_expressions=val_exprs,
            test_features=test_feats,
            test_expressions=test_exprs,
            max_epochs=2
        )

        self.assertIn('linear_baselines', results)
        self.assertIn('transformer_models', results)
        self.assertIn('ridge', results['linear_baselines'])
        self.assertIn('m2ost', results['transformer_models'])
        self.assertNotIn('error', results['transformer_models']['m2ost'])

    def test_run_all_benchmarks_none_val_small_sample(self):
        """Verify run_all_benchmarks handles None val/test sets on small datasets gracefully."""
        suite = BenchmarkSuite(output_dir=os.path.join(self.temp_dir, "results_small"), device='cpu')

        # 3 samples (small dataset, no val provided)
        train_feats = [torch.randn(10, 512) for _ in range(3)]
        train_exprs = torch.randn(3, 15)

        results = suite.run_all_benchmarks(
            train_features=train_feats,
            train_expressions=train_exprs,
            val_features=None,
            val_expressions=None,
            max_epochs=1
        )

        self.assertIn('linear_baselines', results)
        self.assertIn('transformer_models', results)


class TestSpatialGraphModels(unittest.TestCase):
    """Unit tests for spatial graph and microenvironment models."""
    
    def test_knn_graph_builder(self):
        """Test k-NN spatial graph builder from 2D patch coordinates."""
        from models.spatial_graph_models import KNNGraphBuilder
        
        # 16 patches arranged on a 4x4 grid (512px spacing)
        gx = torch.arange(4).repeat(4) * 512.0
        gy = torch.arange(4).repeat_interleave(4) * 512.0
        coords = torch.stack([gx, gy], dim=-1)  # (16, 2)
        
        edge_index, edge_weights, rel_coords = KNNGraphBuilder.build_knn_graph(coords, k=4)
        
        self.assertEqual(edge_index.size(0), 2)
        self.assertEqual(edge_index.size(1), 16 * 4)
        self.assertEqual(edge_weights.size(0), 16 * 4)
        self.assertEqual(rel_coords.size(0), 16 * 4)
        self.assertEqual(rel_coords.size(1), 2)
        self.assertTrue(torch.all(edge_weights >= 0.0) and torch.all(edge_weights <= 1.0))
        
    def test_patch_gcn_regressor(self):
        """Test PatchGCN forward pass and attention output."""
        from models.spatial_graph_models import PatchGCNRegressor
        
        model = PatchGCNRegressor(input_dim=512, hidden_dim=64, n_genes=50, n_layers=2, k_neighbors=4)
        
        # Synthetic bag of 20 patches
        feats = torch.randn(20, 512)
        coords = torch.rand(20, 2) * 10000.0
        
        preds, attn = model(feats, coords, return_attention=True)
        
        self.assertEqual(preds.shape, (1, 50))
        self.assertEqual(attn.shape, (20,))
        self.assertAlmostEqual(attn.sum().item(), 1.0, places=4)
        
    def test_edge_aware_spatial_transformer(self):
        """Test EdgeAwareSpatialTransformer with relative 2D coordinate distance biases."""
        from models.spatial_graph_models import EdgeAwareSpatialTransformer
        
        model = EdgeAwareSpatialTransformer(input_dim=512, d_model=64, n_heads=4, n_layers=2, n_genes=30)
        
        feats = torch.randn(15, 512)
        coords = torch.rand(15, 2) * 5000.0
        
        preds = model(feats, coords)
        self.assertEqual(preds.shape, (1, 30))


if __name__ == '__main__':
    # Set up test environment
    os.environ['CUDA_VISIBLE_DEVICES'] = ''  # Force CPU for testing
    
    # Run tests
    unittest.main(verbosity=2)