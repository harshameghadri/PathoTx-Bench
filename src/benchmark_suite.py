#!/usr/bin/env python3
"""
Comprehensive benchmarking suite for pathotx-bench models.

Integrates:
- Linear baselines (Ridge, Elastic Net, Random Forest)
- Traditional MIL models (Attention pooling)
- Advanced transformer models (M2OST, Cross-modal, Hybrid)
- Foundation model adapters
- Interactive visualization and reporting
"""

import os
import json
import logging
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any, Union
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.model_selection import cross_validate
import matplotlib.pyplot as plt
import seaborn as sns

# Import our custom modules
try:
    from models.linear_baselines import create_baseline_suite, benchmark_baselines
    from models.transformer_models import create_transformer_suite
    from visualization.interactive_plots import InteractivePlotter, create_interactive_report
    from train_mil import MILRegressor, MILTrainer
    from utils import compute_correlation_metrics, save_json, load_json
except ImportError:
    # Fallback imports
    import sys
    sys.path.append('src')
    from models.linear_baselines import create_baseline_suite, benchmark_baselines
    from models.transformer_models import create_transformer_suite
    from visualization.interactive_plots import InteractivePlotter, create_interactive_report
    from train_mil import MILRegressor, MILTrainer
    from utils import compute_correlation_metrics, save_json, load_json


class BenchmarkSuite:
    """Comprehensive benchmarking suite for all model types."""
    
    def __init__(self, 
                 output_dir: str = "results/benchmark",
                 device: str = "auto",
                 random_seed: int = 42):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Setup device
        if device == "auto":
            if torch.cuda.is_available():
                self.device = torch.device("cuda")
            elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                self.device = torch.device("mps")
            else:
                self.device = torch.device("cpu")
        else:
            self.device = torch.device(device)
        
        self.random_seed = random_seed
        self.logger = logging.getLogger(__name__)
        
        # Results storage
        self.results = {
            'linear_baselines': {},
            'traditional_mil': {},
            'transformer_models': {},
            'ensemble_models': {},
            'benchmark_metadata': {
                'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
                'device': str(self.device),
                'random_seed': random_seed
            }
        }
        
        # Interactive plotter
        self.plotter = InteractivePlotter(output_dir=str(self.output_dir / "plots"))
        
        # Set random seeds
        self._set_random_seeds()
    
    def _set_random_seeds(self):
        """Set random seeds for reproducibility."""
        import random
        random.seed(self.random_seed)
        np.random.seed(self.random_seed)
        torch.manual_seed(self.random_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.random_seed)
    
    def _format_features(self, features: Any) -> Optional[List[torch.Tensor]]:
        """Format input features into a list of torch.Tensor (one per sample)."""
        if features is None:
            return None
        if isinstance(features, (list, tuple)):
            formatted = []
            for f in features:
                if torch.is_tensor(f):
                    formatted.append(f.float())
                elif isinstance(f, np.ndarray):
                    formatted.append(torch.from_numpy(f).float())
                else:
                    formatted.append(torch.tensor(f, dtype=torch.float32))
            return formatted
        elif torch.is_tensor(features):
            if features.dim() == 1:
                return [features.unsqueeze(0).float()]
            elif features.dim() == 2:
                return [features[i:i+1].float() for i in range(features.size(0))]
            elif features.dim() == 3:
                return [features[i].float() for i in range(features.size(0))]
            else:
                return [features.float()]
        elif isinstance(features, np.ndarray):
            if features.ndim == 1:
                return [torch.from_numpy(features).unsqueeze(0).float()]
            elif features.ndim == 2:
                return [torch.from_numpy(features[i:i+1]).float() for i in range(features.shape[0])]
            elif features.ndim == 3:
                return [torch.from_numpy(features[i]).float() for i in range(features.shape[0])]
            else:
                return [torch.from_numpy(features).float()]
        return None
    
    def _format_expressions(self, expressions: Any) -> Optional[torch.Tensor]:
        """Format input expressions into a 2D torch.FloatTensor."""
        if expressions is None:
            return None
        if torch.is_tensor(expressions):
            expr = expressions.float()
        elif isinstance(expressions, np.ndarray):
            expr = torch.from_numpy(expressions).float()
        elif isinstance(expressions, (list, tuple)):
            expr = torch.tensor(expressions, dtype=torch.float32)
        elif isinstance(expressions, pd.DataFrame):
            expr = torch.from_numpy(expressions.values).float()
        else:
            expr = torch.tensor(expressions, dtype=torch.float32)
            
        if expr.dim() == 1:
            expr = expr.unsqueeze(0)
        return expr

    def benchmark_linear_baselines(self,
                                  features_train: Any,
                                  expressions_train: Any,
                                  features_val: Optional[Any] = None,
                                  expressions_val: Optional[Any] = None) -> Dict[str, Any]:
        """Benchmark linear baseline models."""
        self.logger.info("🔬 Benchmarking linear baselines...")
        
        try:
            feats_tr = self._format_features(features_train)
            exprs_tr = self._format_expressions(expressions_train)
            feats_val = self._format_features(features_val) if features_val is not None else None
            exprs_val = self._format_expressions(expressions_val) if expressions_val is not None else None
            
            # Use our existing benchmark function
            results = benchmark_baselines(
                feats_tr, exprs_tr,
                feats_val, exprs_val,
                save_dir=str(self.output_dir / "linear_models")
            )
            
            self.results['linear_baselines'] = results
            
            # Create visualization
            if results:
                fig = self.plotter.plot_model_comparison(
                    results,
                    metrics=['median_pearson', 'median_spearman', 'mean_mse'],
                    title="Linear Baseline Performance",
                    save_name="linear_baselines_comparison"
                )
            
            self.logger.info(f"✅ Completed linear baselines: {len(results)} models")
            return results
            
        except Exception as e:
            self.logger.error(f"❌ Linear baseline benchmarking failed: {e}")
            return {'error': str(e)}
    
    def benchmark_traditional_mil(self,
                                train_loader: DataLoader,
                                val_loader: DataLoader,
                                n_genes: int = 1000,
                                max_epochs: int = 10) -> Dict[str, Any]:
        """Benchmark traditional MIL models."""
        self.logger.info("🧠 Benchmarking traditional MIL models...")
        
        models_to_test = {
            'mil_small': {'input_dim': 512, 'hidden_dim': 512, 'output_dim': n_genes},
            'mil_medium': {'input_dim': 512, 'hidden_dim': 1024, 'output_dim': n_genes},
            'mil_large': {'input_dim': 512, 'hidden_dim': 2048, 'output_dim': n_genes}
        }
        
        results = {}
        
        for model_name, model_config in models_to_test.items():
            try:
                self.logger.info(f"Training {model_name}...")
                
                # Create model
                model = MILRegressor(**model_config).to(self.device)
                
                # Create trainer
                trainer_config = {
                    'training': {
                        'optimization': {
                            'lr': 1e-4,
                            'weight_decay': 1e-5,
                            'epochs': max_epochs
                        },
                        'callbacks': {
                            'early_stopping_patience': 5
                        }
                    }
                }
                
                trainer = MILTrainer(
                    model=model,
                    config=trainer_config,
                    device=self.device,
                    run_id=f"benchmark_{model_name}",
                    checkpoint_dir=str(Path(self.output_dir) / "checkpoints"),
                )
                
                # Train model
                start_time = time.time()
                trainer.train(train_loader, val_loader, max_epochs)
                training_time = time.time() - start_time
                
                # Evaluate on validation set
                val_loss, val_predictions, val_targets = trainer.validate_epoch(val_loader)
                metrics = trainer.compute_correlation_metrics(val_predictions, val_targets)
                
                # Store results
                results[model_name] = {
                    'val_loss': float(val_loss),
                    'training_time': training_time,
                    'model_parameters': sum(p.numel() for p in model.parameters()),
                    **metrics
                }
                
                # Plot training curves
                if hasattr(trainer, 'train_losses') and len(trainer.train_losses) > 0:
                    fig = self.plotter.plot_training_curves(
                        train_losses=trainer.train_losses,
                        val_losses=trainer.val_losses,
                        title=f"{model_name} Training Curves",
                        save_name=f"{model_name}_training"
                    )
                
                self.logger.info(f"✅ {model_name}: Median Pearson = {metrics.get('median_pearson', 0):.4f}")
                
            except Exception as e:
                self.logger.error(f"❌ Failed to train {model_name}: {e}")
                results[model_name] = {'error': str(e)}
        
        self.results['traditional_mil'] = results
        return results
    
    def _forward_transformer_model(
        self,
        model_name: str,
        model: nn.Module,
        batch_features: List[torch.Tensor],
        model_device: torch.device,
    ) -> torch.Tensor:
        """Run forward pass for a benchmarked transformer model without target leakage."""
        if 'hybrid' in model_name:
            outputs = model(batch_features)
            return outputs['predictions']
        if 'cross_modal' in model_name:
            aggregated_features = torch.stack([
                f.mean(0) if f.dim() == 2 else f.squeeze(0) if f.dim() == 3 else f
                for f in batch_features
            ]).to(model_device)
            return model(aggregated_features.unsqueeze(1))
        if 'foundation' in model_name:
            aggregated_features = torch.stack([
                f.mean(0) if f.dim() == 2 else f.squeeze(0) if f.dim() == 3 else f
                for f in batch_features
            ]).to(model_device)
            return model(aggregated_features)
        predictions, _ = model(batch_features)
        return predictions

    def benchmark_transformer_models(self,
                                   features_train: Any,
                                   expressions_train: Any,
                                   features_val: Optional[Any] = None,
                                   expressions_val: Optional[Any] = None,
                                   max_epochs: int = 10) -> Dict[str, Any]:
        """Benchmark transformer-based models."""
        self.logger.info("🤖 Benchmarking transformer models...")
        
        # Format features and expressions
        feats_tr = self._format_features(features_train)
        exprs_tr = self._format_expressions(expressions_train)
        
        if features_val is not None and expressions_val is not None and len(features_val) > 0:
            feats_val = self._format_features(features_val)
            exprs_val = self._format_expressions(expressions_val)
        else:
            feats_val = feats_tr
            exprs_val = exprs_tr
        
        if feats_tr is None or exprs_tr is None or len(feats_tr) == 0:
            self.logger.error("No training features or expressions provided for transformer benchmarking")
            return {'error': 'No training data provided'}
            
        n_genes = exprs_tr.shape[1]
        transformer_models = create_transformer_suite(n_genes=n_genes)
        
        results = {}
        
        for model_name, model in transformer_models.items():
            try:
                self.logger.info(f"Training {model_name}...")
                
                # Move model to device
                model = model.to(self.device)
                
                # Setup training
                optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-5)
                criterion = nn.MSELoss()
                scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3)
                
                # Training loop
                train_losses = []
                val_losses = []
                best_val_loss = float('inf')
                patience_counter = 0
                
                start_time = time.time()
                
                train_batch_size = max(1, min(8, len(feats_tr)))
                n_train_batches = max(1, (len(feats_tr) + train_batch_size - 1) // train_batch_size)
                
                val_batch_size = max(1, min(8, len(feats_val)))
                n_val_batches = max(1, (len(feats_val) + val_batch_size - 1) // val_batch_size)
                
                for epoch in range(max_epochs):
                    # Training
                    model.train()
                    epoch_train_loss = 0
                    
                    for i in range(0, len(feats_tr), train_batch_size):
                        batch_features = feats_tr[i:i+train_batch_size]
                        batch_targets = exprs_tr[i:i+train_batch_size]
                        
                        model_device = next(model.parameters()).device
                        batch_targets = batch_targets.to(model_device)
                        
                        optimizer.zero_grad()
                        
                        # Forward pass (pure imaging input, zero target leakage)
                        predictions = self._forward_transformer_model(
                            model_name, model, batch_features, model_device
                        )
                        
                        loss = criterion(predictions, batch_targets)
                        loss.backward()
                        optimizer.step()
                        
                        epoch_train_loss += loss.item()
                    
                    train_losses.append(epoch_train_loss / n_train_batches)
                    
                    # Validation
                    model.eval()
                    val_predictions_list = []
                    val_targets_list = []
                    epoch_val_loss = 0
                    
                    with torch.no_grad():
                        for i in range(0, len(feats_val), val_batch_size):
                            batch_features = feats_val[i:i+val_batch_size]
                            batch_targets = exprs_val[i:i+val_batch_size]
                            
                            model_device = next(model.parameters()).device
                            batch_targets = batch_targets.to(model_device)
                            
                            predictions = self._forward_transformer_model(
                                model_name, model, batch_features, model_device
                            )
                            
                            loss = criterion(predictions, batch_targets)
                            epoch_val_loss += loss.item()
                            
                            val_predictions_list.append(predictions.cpu().numpy())
                            val_targets_list.append(batch_targets.cpu().numpy())
                    
                    val_loss = epoch_val_loss / max(1, n_val_batches)
                    val_losses.append(val_loss)
                    
                    # Learning rate scheduling
                    scheduler.step(val_loss)
                    
                    # Early stopping
                    if val_loss < best_val_loss:
                        best_val_loss = val_loss
                        patience_counter = 0
                    else:
                        patience_counter += 1
                        if patience_counter >= 5:
                            self.logger.info(f"Early stopping for {model_name} at epoch {epoch+1}")
                            break
                
                training_time = time.time() - start_time
                
                # Compute final metrics across ALL genes (never cap or drop collapsed predictions)
                if val_predictions_list:
                    all_val_preds = np.vstack(val_predictions_list)
                    all_val_targets = np.vstack(val_targets_list)
                    
                    gene_correlations = []
                    if all_val_targets.shape[0] > 2:
                        from scipy.stats import pearsonr, spearmanr
                        for gene_idx in range(all_val_targets.shape[1]):
                            y_true = all_val_targets[:, gene_idx]
                            y_pred = all_val_preds[:, gene_idx]
                            
                            mask = np.isfinite(y_true) & np.isfinite(y_pred)
                            if mask.sum() <= 2 or np.var(y_true[mask]) == 0:
                                continue
                            if np.var(y_pred[mask]) == 0:
                                gene_correlations.append({
                                    'gene_idx': gene_idx,
                                    'pearson': 0.0,
                                    'spearman': 0.0
                                })
                                continue
                            try:
                                pearson_r, _ = pearsonr(y_true[mask], y_pred[mask])
                                spearman_r, _ = spearmanr(y_true[mask], y_pred[mask])
                                pr = float(pearson_r) if np.isfinite(pearson_r) else 0.0
                                sr = float(spearman_r) if np.isfinite(spearman_r) else 0.0
                            except Exception:
                                pr, sr = 0.0, 0.0
                            gene_correlations.append({
                                'gene_idx': gene_idx,
                                'pearson': pr,
                                'spearman': sr
                            })
                    
                    if gene_correlations:
                        pearson_scores = [g['pearson'] for g in gene_correlations]
                        spearman_scores = [g['spearman'] for g in gene_correlations]
                        
                        metrics = {
                            'final_val_loss': float(best_val_loss),
                            'training_time': training_time,
                            'model_parameters': sum(p.numel() for p in model.parameters()),
                            'epochs_trained': len(train_losses),
                            'median_pearson': float(np.median(pearson_scores)),
                            'mean_pearson': float(np.mean(pearson_scores)),
                            'median_spearman': float(np.median(spearman_scores)),
                            'mean_spearman': float(np.mean(spearman_scores)),
                            'n_genes_evaluated': len(gene_correlations)
                        }
                    else:
                        metrics = {
                            'final_val_loss': float(best_val_loss),
                            'training_time': training_time,
                            'model_parameters': sum(p.numel() for p in model.parameters()),
                            'epochs_trained': len(train_losses),
                            'median_pearson': 0.0,
                            'mean_pearson': 0.0,
                            'median_spearman': 0.0,
                            'mean_spearman': 0.0,
                            'n_genes_evaluated': 0
                        }
                else:
                    metrics = {
                        'final_val_loss': float(best_val_loss),
                        'training_time': training_time,
                        'model_parameters': sum(p.numel() for p in model.parameters()),
                        'epochs_trained': len(train_losses),
                        'median_pearson': 0.0,
                        'mean_pearson': 0.0,
                        'median_spearman': 0.0,
                        'mean_spearman': 0.0,
                        'n_genes_evaluated': 0
                    }
                
                results[model_name] = metrics
                
                # Plot training curves
                fig = self.plotter.plot_training_curves(
                    train_losses=train_losses,
                    val_losses=val_losses,
                    title=f"{model_name} Training Curves",
                    save_name=f"{model_name}_training"
                )
                
                self.logger.info(f"✅ {model_name}: Median Pearson = {metrics['median_pearson']:.4f}")
                
            except Exception as e:
                self.logger.error(f"❌ Failed to train {model_name}: {e}")
                results[model_name] = {'error': str(e)}
        
        self.results['transformer_models'] = results
        return results

    def run_all_benchmarks(self,
                           train_features: Any,
                           train_expressions: Any,
                           val_features: Optional[Any] = None,
                           val_expressions: Optional[Any] = None,
                           test_features: Optional[Any] = None,
                           test_expressions: Optional[Any] = None,
                           max_epochs: int = 10) -> Dict[str, Any]:
        """
        Unified benchmarking runner accepting features and expression matrices.
        
        Handles missing or small val/test sets automatically and benchmarks linear baselines,
        traditional MIL models, and transformer architectures.
        
        Args:
            train_features: Training features (list of tensors, numpy array, or tensor)
            train_expressions: Training gene expression targets (numpy array or tensor)
            val_features: Optional validation features
            val_expressions: Optional validation expressions
            test_features: Optional test features
            test_expressions: Optional test expressions
            max_epochs: Maximum epochs for iterative models
            
        Returns:
            Dictionary containing all benchmark results and metadata
        """
        self.logger.info("🚀 Starting run_all_benchmarks on BenchmarkSuite...")
        benchmark_start = time.time()
        
        # 1. Format inputs
        feats_train = self._format_features(train_features)
        exprs_train = self._format_expressions(train_expressions)
        
        if feats_train is None or exprs_train is None or len(feats_train) == 0:
            raise ValueError("train_features and train_expressions must be provided and non-empty")
            
        feats_val = self._format_features(val_features) if val_features is not None else None
        exprs_val = self._format_expressions(val_expressions) if val_expressions is not None else None
        
        feats_test = self._format_features(test_features) if test_features is not None else None
        exprs_test = self._format_expressions(test_expressions) if test_expressions is not None else None
        
        # 2. Handle missing or empty validation set
        if feats_val is None or exprs_val is None or len(feats_val) == 0:
            if len(feats_train) >= 4:
                # Automatic 80/20 train/val split
                n_train = max(1, int(len(feats_train) * 0.8))
                feats_val = feats_train[n_train:]
                exprs_val = exprs_train[n_train:]
                feats_train = feats_train[:n_train]
                exprs_train = exprs_train[:n_train]
                self.logger.info(f"Auto-split training data: {len(feats_train)} train, {len(feats_val)} val")
            else:
                self.logger.info("Using training data for validation evaluation due to small sample size")
                feats_val = feats_train
                exprs_val = exprs_train
        
        # 3. Benchmark linear baselines
        self.benchmark_linear_baselines(feats_train, exprs_train, feats_val, exprs_val)
        
        # 4. Benchmark transformer models
        self.benchmark_transformer_models(feats_train, exprs_train, feats_val, exprs_val, max_epochs=max_epochs)
        
        # 5. Benchmark traditional MIL models using in-memory DataLoader
        try:
            from torch.utils.data import Dataset, DataLoader
            
            class InMemoryMILDataset(Dataset):
                def __init__(self, feats, exprs):
                    self.feats = feats
                    self.exprs = exprs
                def __len__(self):
                    return len(self.feats)
                def __getitem__(self, idx):
                    f = self.feats[idx]
                    if f.dim() == 1:
                        f = f.unsqueeze(0)
                    return {'features': f, 'expression': self.exprs[idx]}
            
            def in_memory_collate(batch):
                return {
                    'features': [b['features'] for b in batch],
                    'expression': torch.stack([b['expression'] for b in batch])
                }
            
            train_bs = max(1, min(8, len(feats_train)))
            val_bs = max(1, min(8, len(feats_val)))
            
            train_loader = DataLoader(
                InMemoryMILDataset(feats_train, exprs_train),
                batch_size=train_bs,
                shuffle=False,
                collate_fn=in_memory_collate
            )
            val_loader = DataLoader(
                InMemoryMILDataset(feats_val, exprs_val),
                batch_size=val_bs,
                shuffle=False,
                collate_fn=in_memory_collate
            )
            
            self.benchmark_traditional_mil(
                train_loader=train_loader,
                val_loader=val_loader,
                n_genes=exprs_train.shape[1],
                max_epochs=max_epochs
            )
        except Exception as e:
            self.logger.warning(f"Traditional MIL benchmark skipped or failed: {e}")
            self.results['traditional_mil'] = {'error': str(e)}
        
        # 6. Test set evaluation (if provided)
        if feats_test is not None and exprs_test is not None and len(feats_test) > 0:
            self.logger.info(f"📊 Evaluating benchmarks on test set ({len(feats_test)} samples)...")
            test_results = {}
            if 'linear_baselines' in self.results:
                # Re-evaluate fitted linear models on test set
                from models.linear_baselines import create_baseline_suite
                baselines = create_baseline_suite()
                for name, model in baselines.items():
                    try:
                        model.fit(feats_train, exprs_train)
                        test_metrics = model.evaluate(feats_test, exprs_test)
                        test_results[f"linear_{name}"] = test_metrics
                    except Exception as e:
                        test_results[f"linear_{name}"] = {'error': str(e)}
            self.results['test_results'] = test_results
        
        benchmark_time = time.time() - benchmark_start
        self.results['benchmark_metadata']['total_time'] = benchmark_time
        self.results['benchmark_metadata']['n_models_tested'] = (
            len(self.results.get('linear_baselines', {})) +
            len(self.results.get('traditional_mil', {})) +
            len(self.results.get('transformer_models', {}))
        )
        
        # Save results and create reports
        results_path = self.output_dir / "benchmark_results.json"
        save_json(self.results, str(results_path))
        
        try:
            self._create_comprehensive_visualizations()
        except Exception as e:
            self.logger.warning(f"Visualization creation skipped: {e}")
            
        try:
            report_path = create_interactive_report(
                self.results,
                output_dir=str(self.output_dir / "report")
            )
            self.logger.info(f"🌐 Interactive report created at {report_path}")
        except Exception as e:
            self.logger.warning(f"Interactive report generation skipped: {e}")
            
        self.logger.info(f"🎉 Completed all benchmarks in {benchmark_time:.1f}s")
        return self.results
    
    def run_comprehensive_benchmark(self,
                                  train_loader: DataLoader,
                                  val_loader: DataLoader,
                                  features_train: List[torch.Tensor] = None,
                                  expressions_train: torch.Tensor = None,
                                  features_val: List[torch.Tensor] = None,
                                  expressions_val: torch.Tensor = None) -> Dict[str, Any]:
        """Run comprehensive benchmark of all model types."""
        self.logger.info("🚀 Starting comprehensive benchmark suite...")
        
        # Extract features and expressions from DataLoaders if not provided
        if features_train is None or expressions_train is None:
            features_train, expressions_train = self._extract_from_dataloader(train_loader)
        if features_val is None or expressions_val is None:
            features_val, expressions_val = self._extract_from_dataloader(val_loader)
        
        benchmark_start = time.time()
        
        # 1. Benchmark linear baselines
        self.benchmark_linear_baselines(features_train, expressions_train, features_val, expressions_val)
        
        # 2. Benchmark traditional MIL models
        self.benchmark_traditional_mil(train_loader, val_loader)
        
        # 3. Benchmark transformer models
        self.benchmark_transformer_models(features_train, expressions_train, features_val, expressions_val)
        
        benchmark_time = time.time() - benchmark_start
        
        # Add benchmark metadata
        self.results['benchmark_metadata']['total_time'] = benchmark_time
        self.results['benchmark_metadata']['n_models_tested'] = (
            len(self.results['linear_baselines']) + 
            len(self.results['traditional_mil']) + 
            len(self.results['transformer_models'])
        )
        
        # Save results
        results_path = self.output_dir / "benchmark_results.json"
        save_json(self.results, str(results_path))
        
        # Create comprehensive visualizations
        self._create_comprehensive_visualizations()
        
        # Generate interactive report
        report_path = create_interactive_report(
            self.results,
            output_dir=str(self.output_dir / "report")
        )
        
        self.logger.info(f"🎉 Comprehensive benchmark completed!")
        self.logger.info(f"   📊 Total time: {benchmark_time/60:.1f} minutes")
        self.logger.info(f"   🤖 Models tested: {self.results['benchmark_metadata']['n_models_tested']}")
        self.logger.info(f"   📁 Results saved: {results_path}")
        self.logger.info(f"   🌐 Interactive report: {report_path}")
        
        return self.results
    
    def _extract_from_dataloader(self, dataloader: DataLoader) -> Tuple[List[torch.Tensor], torch.Tensor]:
        """Extract features and expressions from DataLoader."""
        features_list = []
        expressions_list = []
        
        for batch in dataloader:
            features_list.extend(batch['features'])
            expressions_list.append(batch['expression'])
        
        expressions_tensor = torch.cat(expressions_list, dim=0)
        
        return features_list, expressions_tensor
    
    def _create_comprehensive_visualizations(self):
        """Create comprehensive visualizations of all results."""
        # Combine all results for comparison
        all_results = {}
        
        # Add all model results with prefixes
        for category, results in self.results.items():
            if category != 'benchmark_metadata':
                for model_name, model_results in results.items():
                    if isinstance(model_results, dict) and 'error' not in model_results:
                        all_results[f"{category}_{model_name}"] = model_results
        
        if all_results:
            # Model comparison plot
            fig = self.plotter.plot_model_comparison(
                all_results,
                metrics=['median_pearson', 'median_spearman', 'mean_mse'],
                title="Comprehensive Model Performance Comparison",
                save_name="comprehensive_comparison"
            )
            
            # Create dashboard
            dashboard = self.plotter.create_dashboard(
                all_results,
                title="PathoTx-Bench Benchmark Dashboard"
            )
            
            dashboard_path = self.output_dir / "plots" / "dashboard.html"
            dashboard.write_html(str(dashboard_path))
    
    def get_best_models(self, metric: str = 'median_pearson', n_top: int = 5) -> Dict[str, Any]:
        """Get top performing models by specified metric."""
        all_models = {}
        
        for category, results in self.results.items():
            if category != 'benchmark_metadata':
                for model_name, model_results in results.items():
                    if isinstance(model_results, dict) and metric in model_results:
                        full_name = f"{category}_{model_name}"
                        all_models[full_name] = model_results[metric]
        
        # Sort by metric (higher is better for correlations, lower for MSE)
        reverse_sort = 'mse' not in metric.lower()
        sorted_models = sorted(all_models.items(), key=lambda x: x[1], reverse=reverse_sort)
        
        return dict(sorted_models[:n_top])
    
    def compare_to_baselines(self) -> Dict[str, float]:
        """Compare all models to simple baseline performance."""
        baseline_performance = {}
        
        # Get mean baseline performance if available
        if 'linear_baselines' in self.results and 'mean' in self.results['linear_baselines']:
            baseline_perf = self.results['linear_baselines']['mean'].get('median_pearson', 0)
            
            # Compare all other models
            for category, results in self.results.items():
                if category not in ['benchmark_metadata', 'linear_baselines']:
                    for model_name, model_results in results.items():
                        if isinstance(model_results, dict) and 'median_pearson' in model_results:
                            improvement = model_results['median_pearson'] - baseline_perf
                            full_name = f"{category}_{model_name}"
                            baseline_performance[full_name] = improvement
        
        return baseline_performance


def main():
    """Example usage of the benchmark suite."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Run comprehensive model benchmark")
    parser.add_argument("--output-dir", default="results/benchmark", help="Output directory")
    parser.add_argument("--device", default="auto", help="Device to use")
    parser.add_argument("--max-epochs", type=int, default=10, help="Max epochs for training")
    parser.add_argument("--dry-run", action="store_true", help="Dry run without actual training")
    
    args = parser.parse_args()
    
    # Setup logging
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    
    # Create benchmark suite
    benchmark = BenchmarkSuite(output_dir=args.output_dir, device=args.device)
    
    if args.dry_run:
        logging.info("Dry run completed - benchmark suite initialized successfully")
        return
    
    # Note: In actual usage, you would provide real DataLoaders and data
    logging.info("🚨 Note: This is a template - you need to provide actual data loaders")
    logging.info("   Use: benchmark.run_comprehensive_benchmark(train_loader, val_loader)")


if __name__ == "__main__":
    main()