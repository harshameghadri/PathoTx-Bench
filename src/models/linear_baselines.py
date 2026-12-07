#!/usr/bin/env python3
"""
Linear baseline models for gene expression prediction.

Based on Wolfgang Huber et al. research showing simple linear models
often outperform complex deep learning approaches in genomics tasks.
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import Ridge, RidgeCV, ElasticNet, LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import ParameterGrid
from sklearn.preprocessing import StandardScaler
import logging
import contextlib
from typing import Dict, List, Tuple, Optional, Union, Any
import joblib
import os


def _fit_elastic_net_chunk(
    gene_indices: np.ndarray,
    X_scaled: np.ndarray,
    y_chunk: np.ndarray,
    elastic_params: Dict[str, Any],
) -> List[Tuple[int, Optional[ElasticNet]]]:
    """Fit independent per-gene ElasticNet models for a slice of genes with single-threaded BLAS."""
    try:
        from threadpoolctl import threadpool_limits
        ctx = threadpool_limits(limits=1)
    except ImportError:
        ctx = contextlib.nullcontext()

    n_samples = X_scaled.shape[0]
    fitted: List[Tuple[int, Optional[ElasticNet]]] = []
    with ctx:
        for col_idx, gene_idx in enumerate(gene_indices):
            gene_targets = y_chunk[:, col_idx]
            if n_samples > 1 and np.var(gene_targets) == 0:
                fitted.append((int(gene_idx), None))
                continue
            try:
                gene_model = ElasticNet(**elastic_params)
                gene_model.fit(X_scaled, gene_targets)
                fitted.append((int(gene_idx), gene_model))
            except Exception:
                fitted.append((int(gene_idx), None))
    return fitted


class LinearBaseline:
    """Base class for linear baseline models."""
    
    def __init__(self, model_type='ridge', **kwargs):
        self.model_type = model_type
        self.normalize_features = kwargs.pop('normalize_features', True)
        self.kwargs = kwargs
        self.models = {}  # One model per gene
        self.multi_model = None
        self.scaler = StandardScaler()
        self.gene_means = None
        self.best_params_ = None
        self.best_val_score_ = None
        self.is_fitted = False
        self.feature_dim = None
        self.n_genes = None
        self.logger = logging.getLogger(__name__)
        
        # Initialize base model
        self._init_base_model()
    
    def _init_base_model(self):
        """Initialize base model based on type."""
        if self.model_type == 'ridge':
            # Use default alpha=1.0 if not provided in kwargs
            ridge_kwargs = {'alpha': 1.0}
            ridge_kwargs.update(self.kwargs)
            self.base_model = Ridge(**ridge_kwargs)
        elif self.model_type == 'ridge_cv':
            ridge_cv_kwargs = {
                'alphas': np.logspace(-1, 5, 25),
                'alpha_per_target': True,
            }
            ridge_cv_kwargs.update(self.kwargs)
            self.base_model = RidgeCV(**ridge_cv_kwargs)
        elif self.model_type == 'elastic_net':
            # Use defaults if not provided in kwargs
            elastic_kwargs = {'alpha': 0.1, 'l1_ratio': 0.5, 'max_iter': 2000}
            elastic_kwargs.update(self.kwargs)
            self.base_model = ElasticNet(**elastic_kwargs)
        elif self.model_type == 'linear':
            self.base_model = LinearRegression(**self.kwargs)
        elif self.model_type == 'random_forest':
            # Use defaults if not provided in kwargs (utilize all CPU cores for high-speed training)
            rf_kwargs = {'n_estimators': 100, 'random_state': 42, 'n_jobs': -1}
            rf_kwargs.update(self.kwargs)
            self.base_model = RandomForestRegressor(**rf_kwargs)
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")
    
    def fit(self, features: Union[List[torch.Tensor], np.ndarray, torch.Tensor], expressions: Union[torch.Tensor, np.ndarray]):
        """
        Fit linear models for gene expression prediction.
        
        Args:
            features: List of feature tensors (one per sample) or 2D array
            expressions: Target expressions (batch_size, n_genes)
        """
        if features is None or len(features) == 0 or expressions is None:
            self.logger.warning("Empty features or expressions provided to fit; skipping.")
            self.is_fitted = False
            return self
        
        y = expressions.cpu().numpy() if torch.is_tensor(expressions) else np.asarray(expressions)
        if y.ndim == 1:
            y = y.reshape(-1, 1)
        
        if y.shape[0] == 0:
            self.logger.warning("Expressions have 0 samples; skipping.")
            self.is_fitted = False
            return self
            
        self.logger.info(f"Fitting {self.model_type} baseline with {len(features)} samples")
        
        # Convert features to aggregated representation
        X = self._aggregate_features(features)
        if X.shape[0] == 0:
            self.logger.warning("Aggregated features have 0 samples; skipping.")
            self.is_fitted = False
            return self
        
        self.feature_dim = X.shape[1] if X.ndim > 1 else 0
        self.n_genes = y.shape[1]
        self.gene_means = np.nan_to_num(np.nanmean(y, axis=0), nan=0.0).astype(np.float64)
        
        # Optionally standardize features
        if self.normalize_features:
            X_scaled = self.scaler.fit_transform(X)
        else:
            X_scaled = np.asarray(X, dtype=np.float64)
        
        self.models = {}
        self.multi_model = None
        
        if self.model_type == 'ridge_cv':
            if X_scaled.shape[0] < 2:
                alphas = np.atleast_1d(self.kwargs.get('alphas', np.logspace(-1, 5, 25)))
                alpha0 = float(alphas[0]) if len(alphas) > 0 else 1.0
                multi_model = Ridge(alpha=alpha0)
            else:
                multi_model = self._clone_base_model()
            y_fit = y[:, 0] if y.shape[1] == 1 else y
            multi_model.fit(X_scaled, y_fit)
            self.multi_model = multi_model
            self.is_fitted = True
            self.logger.info(f"Successfully fitted vectorized RidgeCV for {self.n_genes} genes")
            return self

        if self.model_type == 'ridge' and np.isfinite(y).all():
            multi_model = self._clone_base_model()
            y_fit = y[:, 0] if y.shape[1] == 1 else y
            multi_model.fit(X_scaled, y_fit)
            self.multi_model = multi_model
            self.is_fitted = True
            self.logger.info(f"Successfully fitted vectorized Ridge for {self.n_genes} genes")
            return self
        
        # Fit one model per gene (parallelized across all CPU cores for random_forest and elastic_net)
        def _fit_single_gene(gene_idx):
            gene_targets = y[:, gene_idx]
            if X.shape[0] > 1 and np.var(gene_targets) == 0:
                return gene_idx, None
            gene_model = self._clone_base_model()
            # Set sub-model n_jobs=1 so outer Parallel utilizes all CPU cores efficiently without thread thrashing
            if hasattr(gene_model, 'n_jobs'):
                gene_model.n_jobs = 1
            try:
                gene_model.fit(X_scaled, gene_targets)
                return gene_idx, gene_model
            except Exception:
                return gene_idx, None
                
        if self.n_genes > 5 and self.model_type == 'random_forest':
            from joblib import Parallel, delayed
            self.logger.info(f"Parallelizing {self.model_type} fitting for {self.n_genes} genes across all CPU cores...")
            fitted_pairs = Parallel(n_jobs=-1, prefer="processes", batch_size=4)(
                delayed(_fit_single_gene)(g) for g in range(self.n_genes)
            )
            for g_idx, m in fitted_pairs:
                if m is not None:
                    self.models[g_idx] = m
        elif self.model_type == 'elastic_net' and self.n_genes >= 32:
            from joblib import Parallel, delayed
            n_workers = min(32, os.cpu_count() or 1, max(1, self.n_genes // 8))
            chunks = [c for c in np.array_split(np.arange(self.n_genes), n_workers) if len(c) > 0]
            elastic_params = self.base_model.get_params()
            self.logger.info(
                f"Parallelizing elastic_net fitting for {self.n_genes} genes across {len(chunks)} worker chunks..."
            )
            chunk_results = Parallel(n_jobs=len(chunks), prefer="processes")(
                delayed(_fit_elastic_net_chunk)(chunk, X_scaled, y[:, chunk], elastic_params)
                for chunk in chunks
            )
            for chunk_list in chunk_results:
                for g_idx, m in chunk_list:
                    if m is not None:
                        self.models[g_idx] = m
        else:
            for gene_idx in range(self.n_genes):
                g_idx, m = _fit_single_gene(gene_idx)
                if m is not None:
                    self.models[g_idx] = m
                if (gene_idx + 1) % 100 == 0:
                    self.logger.info(f"Fitted models for {gene_idx + 1}/{self.n_genes} genes")
        
        self.is_fitted = True
        self.logger.info(f"Successfully fitted {len(self.models)} gene models")
        
        return self
    
    def fit_with_validation(
        self,
        X_train: Union[List[torch.Tensor], np.ndarray, torch.Tensor],
        Y_train: Union[torch.Tensor, np.ndarray],
        X_val: Optional[Union[List[torch.Tensor], np.ndarray, torch.Tensor]] = None,
        Y_val: Optional[Union[torch.Tensor, np.ndarray]] = None,
        param_grid: Optional[Union[Dict[str, List[Any]], List[Dict[str, Any]]]] = None,
    ):
        """
        Tune hyperparameters on (X_val, Y_val) by maximizing validation median Pearson r.
        """
        if X_val is None or (hasattr(X_val, '__len__') and len(X_val) == 0) or Y_val is None:
            self.best_params_ = dict(self.kwargs)
            return self.fit(X_train, Y_train)
        
        y_val_np = Y_val.cpu().numpy() if torch.is_tensor(Y_val) else np.asarray(Y_val)
        if y_val_np.ndim == 1:
            y_val_np = y_val_np.reshape(-1, 1)
        if y_val_np.shape[0] == 0:
            self.best_params_ = dict(self.kwargs)
            return self.fit(X_train, Y_train)
        
        X_tr_agg = self._aggregate_features(X_train)
        X_val_agg = self._aggregate_features(X_val)
        y_tr_np = Y_train.cpu().numpy() if torch.is_tensor(Y_train) else np.asarray(Y_train)
        if y_tr_np.ndim == 1:
            y_tr_np = y_tr_np.reshape(-1, 1)
        
        if X_tr_agg.shape[0] == 0 or y_tr_np.shape[0] == 0:
            self.best_params_ = dict(self.kwargs)
            return self.fit(X_train, Y_train)
        
        if param_grid is None:
            if self.model_type == 'ridge':
                grid_list = [{'alpha': float(a)} for a in np.logspace(-1, 4, 12)]
            elif self.model_type == 'elastic_net':
                grid_list = [
                    {'alpha': float(a), 'l1_ratio': float(l1)}
                    for a in [0.01, 0.05, 0.1, 0.5, 1.0]
                    for l1 in [0.1, 0.5, 0.9]
                ]
            elif self.model_type == 'random_forest':
                grid_list = [{'n_estimators': 100, 'max_depth': d} for d in [None, 10, 20]]
            else:
                grid_list = [{}]
        elif isinstance(param_grid, dict):
            grid_list = list(ParameterGrid(param_grid))
        else:
            grid_list = list(param_grid)
        
        if not grid_list:
            grid_list = [{}]
        
        def _median_val_pearson(preds_val: np.ndarray, targets_val: np.ndarray) -> float:
            if targets_val.shape[0] < 3:
                return 0.0
            r_vals = []
            for g in range(targets_val.shape[1]):
                yt = targets_val[:, g]
                yp = preds_val[:, g]
                mask = np.isfinite(yt) & np.isfinite(yp)
                if mask.sum() <= 2 or np.var(yt[mask]) == 0:
                    continue
                if np.std(yp[mask]) <= 1e-12:
                    r_vals.append(0.0)
                    continue
                yt_c = yt[mask] - np.mean(yt[mask])
                yp_c = yp[mask] - np.mean(yp[mask])
                denom = np.sqrt(np.sum(yt_c ** 2) * np.sum(yp_c ** 2))
                r_vals.append(0.0 if denom <= 1e-12 else float(np.sum(yt_c * yp_c) / denom))
            return float(np.median(r_vals)) if r_vals else 0.0
        
        best_score = -float('inf')
        best_candidate = None
        best_params = {}
        
        for params in grid_list:
            cand_kwargs = dict(self.kwargs)
            cand_kwargs.update(params)
            candidate = LinearBaseline(
                model_type=self.model_type,
                normalize_features=self.normalize_features,
                **cand_kwargs,
            )
            candidate.fit(X_tr_agg, y_tr_np)
            preds_val = candidate.predict(X_val_agg)
            score = _median_val_pearson(preds_val, y_val_np)
            if score > best_score:
                best_score = score
                best_candidate = candidate
                best_params = dict(params)
        
        if best_candidate is not None:
            self.kwargs.update(best_params)
            self._init_base_model()
            self.models = best_candidate.models
            self.multi_model = best_candidate.multi_model
            self.scaler = best_candidate.scaler
            self.gene_means = best_candidate.gene_means
            self.feature_dim = best_candidate.feature_dim
            self.n_genes = best_candidate.n_genes
            self.is_fitted = best_candidate.is_fitted
            self.best_params_ = dict(best_params)
            self.best_val_score_ = float(best_score)
        
        return self
    
    def predict(self, features: Union[List[torch.Tensor], np.ndarray, torch.Tensor]) -> np.ndarray:
        """
        Predict gene expression for new samples.
        
        Args:
            features: List of feature tensors or 2D array
            
        Returns:
            predictions: Array of shape (n_samples, n_genes)
        """
        if features is None or len(features) == 0:
            return np.zeros((0, self.n_genes if self.n_genes is not None else 0))
            
        if not self.is_fitted:
            if self.n_genes is not None:
                n_samples = len(features) if features is not None else 0
                if self.gene_means is not None:
                    return np.tile(self.gene_means, (n_samples, 1)).astype(np.float64)
                return np.zeros((n_samples, self.n_genes))
            raise ValueError("Model must be fitted before prediction")
        
        # Convert features
        X = self._aggregate_features(features)
        if X.shape[0] == 0:
            return np.zeros((0, self.n_genes if self.n_genes is not None else 0))
            
        if self.normalize_features:
            X_scaled = self.scaler.transform(X)
        else:
            X_scaled = np.asarray(X, dtype=np.float64)
        
        # Initialize with training gene means (falling back to 0.0 only if gene_means is None)
        n_samples = X_scaled.shape[0]
        if self.gene_means is not None:
            predictions = np.tile(self.gene_means, (n_samples, 1)).astype(np.float64)
        else:
            predictions = np.zeros((n_samples, self.n_genes), dtype=np.float64)
        
        if self.multi_model is not None:
            preds = np.asarray(self.multi_model.predict(X_scaled), dtype=np.float64)
            if preds.ndim == 1:
                preds = preds.reshape(-1, 1)
            predictions[:, :preds.shape[1]] = preds
            return predictions
        
        for gene_idx, model in self.models.items():
            try:
                gene_preds = model.predict(X_scaled)
                predictions[:, gene_idx] = gene_preds
            except Exception as e:
                self.logger.warning(f"Prediction failed for gene {gene_idx}: {e}")
                # Keep training gene mean fallback initialized above
        
        return predictions
    
    def _aggregate_features(self, features: Union[List[torch.Tensor], np.ndarray, torch.Tensor]) -> np.ndarray:
        """Aggregate patch-level features to slide-level."""
        if features is None:
            return np.empty((0, self.feature_dim if self.feature_dim else 0))
            
        if torch.is_tensor(features):
            feat_np = features.cpu().numpy()
            if feat_np.ndim == 1:
                return feat_np.reshape(1, -1)
            elif feat_np.ndim == 2:
                return feat_np
            elif feat_np.ndim == 3:
                return np.mean(feat_np, axis=1)
                
        if isinstance(features, np.ndarray):
            if features.ndim == 1:
                return features.reshape(1, -1)
            elif features.ndim == 2:
                return features
            elif features.ndim == 3:
                return np.mean(features, axis=1)
                
        if len(features) == 0:
            return np.empty((0, self.feature_dim if self.feature_dim else 0))
            
        aggregated = []
        for feat_tensor in features:
            if torch.is_tensor(feat_tensor):
                feat_np = feat_tensor.cpu().numpy()
            else:
                feat_np = np.asarray(feat_tensor)
            
            # Use mean pooling for aggregation
            if feat_np.ndim == 2:
                # Multiple patches: (n_patches, feature_dim)
                slide_feat = np.mean(feat_np, axis=0)
            elif feat_np.ndim == 1:
                # Single feature vector
                slide_feat = feat_np
            elif feat_np.ndim == 0:
                slide_feat = np.array([feat_np])
            else:
                slide_feat = np.mean(feat_np.reshape(-1, feat_np.shape[-1]), axis=0)
            
            aggregated.append(slide_feat)
        
        X = np.array(aggregated)
        if X.ndim == 1 and len(features) > 0:
            X = X.reshape(len(features), -1)
        return X
    
    def _clone_base_model(self):
        """Create a copy of the base model."""
        from sklearn.base import clone
        return clone(self.base_model)
    
    def evaluate(self, features: Union[List[torch.Tensor], np.ndarray, torch.Tensor], expressions: Union[torch.Tensor, np.ndarray]) -> Dict:
        """Evaluate model performance."""
        n_genes_fitted = (self.n_genes or 0) if self.multi_model is not None else len(self.models)
        if features is None or len(features) == 0 or expressions is None:
            return {
                'model_type': self.model_type,
                'n_genes_fitted': n_genes_fitted,
                'mean_mse': 0.0,
                'median_mse': 0.0,
                'mean_r2': 0.0,
                'median_r2': 0.0,
                'mean_pearson': 0.0,
                'median_pearson': 0.0,
                'mean_spearman': 0.0,
                'median_spearman': 0.0,
                'gene_correlations': []
            }
            
        predictions = self.predict(features)
        targets = expressions.cpu().numpy() if torch.is_tensor(expressions) else np.asarray(expressions)
        if targets.ndim == 1:
            targets = targets.reshape(-1, 1)
            
        n_samples = targets.shape[0]
        if n_samples == 0:
            return {
                'model_type': self.model_type,
                'n_genes_fitted': n_genes_fitted,
                'mean_mse': 0.0,
                'median_mse': 0.0,
                'mean_r2': 0.0,
                'median_r2': 0.0,
                'mean_pearson': 0.0,
                'median_pearson': 0.0,
                'mean_spearman': 0.0,
                'median_spearman': 0.0,
                'gene_correlations': []
            }
            
        # Compute metrics safely
        if n_samples == 1:
            mse = np.mean((targets - predictions) ** 2, axis=0)
            r2 = np.zeros_like(mse)
        else:
            mse = mean_squared_error(targets, predictions, multioutput='raw_values')
            try:
                r2 = r2_score(targets, predictions, multioutput='raw_values')
            except Exception:
                r2 = np.zeros_like(mse)
        
        # Per-gene correlations (never drop collapsed constant predictions)
        from scipy.stats import pearsonr, spearmanr
        
        gene_correlations = []
        if n_samples > 2:
            for gene_idx in range(targets.shape[1]):
                if self.multi_model is None and self.gene_means is None and gene_idx not in self.models:
                    continue
                y_true = targets[:, gene_idx]
                y_pred = predictions[:, gene_idx]
                
                # Filter finite values
                mask = np.isfinite(y_true) & np.isfinite(y_pred)
                if mask.sum() <= 2 or np.var(y_true[mask]) == 0:
                    continue
                
                if np.var(y_pred[mask]) == 0:
                    gene_correlations.append({
                        'gene_idx': gene_idx,
                        'pearson': 0.0,
                        'spearman': 0.0,
                        'mse': float(mse[gene_idx]),
                        'r2': float(r2[gene_idx])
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
                    'spearman': sr,
                    'mse': float(mse[gene_idx]),
                    'r2': float(r2[gene_idx])
                })
        
        # Aggregate metrics
        if gene_correlations:
            pearson_scores = [g['pearson'] for g in gene_correlations]
            spearman_scores = [g['spearman'] for g in gene_correlations]
            
            metrics = {
                'model_type': self.model_type,
                'n_genes_fitted': n_genes_fitted,
                'mean_mse': float(np.mean(mse)),
                'median_mse': float(np.median(mse)),
                'mean_r2': float(np.mean(r2)),
                'median_r2': float(np.median(r2)),
                'mean_pearson': float(np.mean(pearson_scores)),
                'median_pearson': float(np.median(pearson_scores)),
                'mean_spearman': float(np.mean(spearman_scores)),
                'median_spearman': float(np.median(spearman_scores)),
                'gene_correlations': gene_correlations
            }
        else:
            metrics = {
                'model_type': self.model_type,
                'n_genes_fitted': n_genes_fitted,
                'mean_mse': float(np.mean(mse)),
                'median_mse': float(np.median(mse)),
                'mean_r2': float(np.mean(r2)),
                'median_r2': float(np.median(r2)),
                'mean_pearson': 0.0,
                'median_pearson': 0.0,
                'mean_spearman': 0.0,
                'median_spearman': 0.0,
                'gene_correlations': []
            }
        
        return metrics
    
    def save(self, filepath: str):
        """Save fitted model."""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before saving")
        
        save_data = {
            'model_type': self.model_type,
            'normalize_features': self.normalize_features,
            'kwargs': self.kwargs,
            'models': self.models,
            'multi_model': self.multi_model,
            'scaler': self.scaler,
            'gene_means': self.gene_means,
            'best_params_': self.best_params_,
            'best_val_score_': self.best_val_score_,
            'feature_dim': self.feature_dim,
            'n_genes': self.n_genes,
            'is_fitted': self.is_fitted
        }
        
        joblib.dump(save_data, filepath)
        self.logger.info(f"Saved {self.model_type} model to {filepath}")
    
    @classmethod
    def load(cls, filepath: str):
        """Load fitted model."""
        save_data = joblib.load(filepath)
        
        init_kwargs = dict(save_data.get('kwargs', {}))
        init_kwargs['normalize_features'] = save_data.get('normalize_features', True)
        model = cls(
            model_type=save_data['model_type'],
            **init_kwargs
        )
        
        model.models = save_data.get('models', {})
        model.multi_model = save_data.get('multi_model', None)
        model.scaler = save_data['scaler']
        model.gene_means = save_data.get('gene_means', None)
        model.best_params_ = save_data.get('best_params_', None)
        model.best_val_score_ = save_data.get('best_val_score_', None)
        model.feature_dim = save_data['feature_dim']
        model.n_genes = save_data['n_genes']
        model.is_fitted = save_data['is_fitted']
        
        return model


class MeanPredictor:
    """Simple mean baseline - predicts training mean for all samples."""
    
    def __init__(self):
        self.means = None
        self.is_fitted = False
        self.logger = logging.getLogger(__name__)
    
    def fit(self, features: Union[List[torch.Tensor], np.ndarray, torch.Tensor], expressions: Union[torch.Tensor, np.ndarray]):
        """Fit by computing training means."""
        if expressions is None:
            self.means = np.zeros(1)
            self.is_fitted = False
            return self
            
        y = expressions.cpu().numpy() if torch.is_tensor(expressions) else np.asarray(expressions)
        if y.ndim == 1:
            y = y.reshape(-1, 1)
            
        if y.shape[0] == 0:
            self.means = np.zeros(y.shape[1] if y.ndim > 1 else 1)
            self.is_fitted = False
            return self
            
        self.means = np.mean(y, axis=0)  # Mean per gene
        self.is_fitted = True
        self.logger.info(f"Fitted mean predictor for {len(self.means)} genes")
        return self
    
    def predict(self, features: Union[List[torch.Tensor], np.ndarray, torch.Tensor]) -> np.ndarray:
        """Predict training means for all samples."""
        if not self.is_fitted:
            if self.means is not None:
                n_samples = len(features) if features is not None else 0
                return np.tile(self.means, (n_samples, 1))
            raise ValueError("Model must be fitted before prediction")
        
        if features is None or len(features) == 0:
            return np.zeros((0, len(self.means)))
            
        n_samples = len(features)
        predictions = np.tile(self.means, (n_samples, 1))
        return predictions
    
    def evaluate(self, features: Union[List[torch.Tensor], np.ndarray, torch.Tensor], expressions: Union[torch.Tensor, np.ndarray]) -> Dict:
        """Evaluate mean predictor."""
        if features is None or len(features) == 0 or expressions is None:
            return {
                'model_type': 'mean',
                'mean_mse': 0.0,
                'median_mse': 0.0,
                'mean_r2': 0.0,
                'median_r2': 0.0,
                'mean_pearson': 0.0,
                'median_pearson': 0.0,
                'mean_spearman': 0.0,
                'median_spearman': 0.0,
            }
            
        predictions = self.predict(features)
        targets = expressions.cpu().numpy() if torch.is_tensor(expressions) else np.asarray(expressions)
        if targets.ndim == 1:
            targets = targets.reshape(-1, 1)
            
        n_samples = targets.shape[0]
        if n_samples == 0:
            return {
                'model_type': 'mean',
                'mean_mse': 0.0,
                'median_mse': 0.0,
                'mean_r2': 0.0,
                'median_r2': 0.0,
                'mean_pearson': 0.0,
                'median_pearson': 0.0,
                'mean_spearman': 0.0,
                'median_spearman': 0.0,
            }
            
        if n_samples == 1:
            mse = np.mean((targets - predictions) ** 2, axis=0)
            r2 = np.zeros_like(mse)
        else:
            mse = mean_squared_error(targets, predictions, multioutput='raw_values')
            try:
                r2 = r2_score(targets, predictions, multioutput='raw_values')
            except Exception:
                r2 = np.zeros_like(mse)
        
        return {
            'model_type': 'mean',
            'mean_mse': float(np.mean(mse)),
            'median_mse': float(np.median(mse)),
            'mean_r2': float(np.mean(r2)),
            'median_r2': float(np.median(r2)),
            'mean_pearson': 0.0,  # Mean predictor has 0 correlation by definition
            'median_pearson': 0.0,
            'mean_spearman': 0.0,
            'median_spearman': 0.0,
        }


class AdditiveModel:
    """
    Additive model for combinatorial perturbations.
    Based on Wolfgang Huber's finding that simple additive models
    outperform deep learning for double perturbations.
    """
    
    def __init__(self):
        self.single_effects = {}  # Store single perturbation effects
        self.baseline = None
        self.is_fitted = False
        self.logger = logging.getLogger(__name__)
    
    def fit_single_effects(self, single_features: List[torch.Tensor], 
                          single_expressions: torch.Tensor,
                          control_features: List[torch.Tensor],
                          control_expressions: torch.Tensor):
        """
        Fit single perturbation effects.
        
        Args:
            single_features: Features for single perturbations
            single_expressions: Expressions for single perturbations  
            control_features: Control sample features
            control_expressions: Control sample expressions
        """
        # Compute control baseline
        control_y = control_expressions.cpu().numpy() if torch.is_tensor(control_expressions) else control_expressions
        self.baseline = np.mean(control_y, axis=0)
        
        # Compute single effects (difference from baseline)
        single_y = single_expressions.cpu().numpy() if torch.is_tensor(single_expressions) else single_expressions
        
        # For now, assume each sample represents a different single perturbation
        # In practice, you'd group by perturbation type
        for i, expr in enumerate(single_y):
            effect = expr - self.baseline
            self.single_effects[f"perturbation_{i}"] = effect
        
        self.is_fitted = True
        self.logger.info(f"Fitted additive model with {len(self.single_effects)} single effects")
        return self
    
    def predict_double(self, perturbation_pairs: List[Tuple[str, str]]) -> np.ndarray:
        """
        Predict double perturbation effects using additivity assumption.
        
        Args:
            perturbation_pairs: List of (pert1, pert2) pairs
            
        Returns:
            Predicted expressions
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")
        
        predictions = []
        
        for pert1, pert2 in perturbation_pairs:
            if pert1 in self.single_effects and pert2 in self.single_effects:
                # Additive assumption: double effect = sum of single effects
                double_effect = self.single_effects[pert1] + self.single_effects[pert2]
                predicted_expr = self.baseline + double_effect
            else:
                # Fallback to baseline if effects unknown
                predicted_expr = self.baseline
            
            predictions.append(predicted_expr)
        
        return np.array(predictions)


def create_baseline_suite() -> Dict[str, LinearBaseline]:
    """Create suite of baseline models."""
    return {
        'ridge': LinearBaseline(model_type='ridge', alpha=1.0),
        'ridge_strong': LinearBaseline(model_type='ridge', alpha=10.0),
        'ridge_cv': LinearBaseline(model_type='ridge_cv'),
        'elastic_net': LinearBaseline(model_type='elastic_net', alpha=0.1, l1_ratio=0.5),
        'linear': LinearBaseline(model_type='linear'),
        'random_forest': LinearBaseline(model_type='random_forest', n_estimators=100),
        'mean': MeanPredictor()
    }


def benchmark_baselines(features_train: Union[List[torch.Tensor], np.ndarray, torch.Tensor], 
                       expressions_train: Union[torch.Tensor, np.ndarray],
                       features_val: Optional[Union[List[torch.Tensor], np.ndarray, torch.Tensor]] = None,
                       expressions_val: Optional[Union[torch.Tensor, np.ndarray]] = None,
                       models: Optional[List[str]] = None,
                       save_dir: str = "results/baselines") -> Dict:
    """
    Benchmark all baseline models.
    
    Returns:
        Dictionary of evaluation results
    """
    logger = logging.getLogger(__name__)
    os.makedirs(save_dir, exist_ok=True)
    
    # Handle missing or empty validation set
    if features_val is None or (hasattr(features_val, '__len__') and len(features_val) == 0):
        logger.info("Validation set not provided for linear baselines; using training set for evaluation")
        features_val = features_train
        expressions_val = expressions_train
    
    baselines = create_baseline_suite()
    if models is not None:
        baselines = {k: v for k, v in baselines.items() if k in models}
        
    results = {}
    
    for name, model in baselines.items():
        logger.info(f"Training {name} baseline...")
        
        try:
            # Fit model
            model.fit(features_train, expressions_train)
            
            # Evaluate
            metrics = model.evaluate(features_val, expressions_val)
            results[name] = metrics
            
            # Save model
            if hasattr(model, 'save') and model.is_fitted:
                model_path = os.path.join(save_dir, f"{name}_model.joblib")
                model.save(model_path)
            
            logger.info(f"{name}: Median Pearson = {metrics.get('median_pearson', 0):.4f}")
            
        except Exception as e:
            logger.error(f"Failed to train {name}: {e}")
            results[name] = {'error': str(e)}
    
    return results