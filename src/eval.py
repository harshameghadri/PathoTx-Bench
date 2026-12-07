#!/usr/bin/env python3
"""
Evaluate trained MIL model and generate interpretability visualizations.

Usage:
  python eval.py --checkpoint results/checkpoints/run_test.ckpt --paired-csv data/paired_samples.csv --out results/eval/run_test/
"""

import argparse
import inspect
import os
import json
import logging
import math
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import pearsonr, spearmanr, t as student_t

import torch
import torch.nn.functional as F

# Robust imports with fallback mechanisms
import sys
from pathlib import Path

# Add src directory to path for imports
current_dir = Path(__file__).parent
if str(current_dir) not in sys.path:
    sys.path.insert(0, str(current_dir))
if str(current_dir.parent) not in sys.path:
    sys.path.insert(0, str(current_dir.parent))

# Import required modules
try:
    from train_mil import MILRegressor
    from dataset import create_data_loaders
    from utils import (
        load_config, set_random_seeds, get_device, save_json,
        compute_correlation_metrics, benjamini_hochberg_correction,
        apply_fdr_correction, load_expression_data, load_gencode_gene_map,
    )
except ImportError:
    # Fallback imports
    try:
        from src.train_mil import MILRegressor
        from src.dataset import create_data_loaders
        from src.utils import (
            load_config, set_random_seeds, get_device, save_json,
            compute_correlation_metrics, benjamini_hochberg_correction,
            apply_fdr_correction, load_expression_data, load_gencode_gene_map,
        )
    except ImportError:
        print("Error: Could not import required modules. Please run from project root or install package.")
        sys.exit(1)

def setup_logging():
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    return logging.getLogger(__name__)


def _one_sided_pearsonr(x: np.ndarray, y: np.ndarray):
    """Compute one-sided (alternative='greater') Pearson correlation and p-value safely."""
    if len(x) < 3 or np.std(x) <= 1e-8 or np.std(y) <= 1e-8:
        return 0.0, 1.0
    try:
        r, p = pearsonr(x, y, alternative="greater")
    except TypeError:
        r, p_two = pearsonr(x, y)
        if not np.isfinite(r) or not np.isfinite(p_two):
            return 0.0, 1.0
        p = p_two / 2.0 if r >= 0 else 1.0 - p_two / 2.0
    r_val = 0.0 if not np.isfinite(r) else float(r)
    p_val = 1.0 if not np.isfinite(p) else float(np.clip(p, 0.0, 1.0))
    return r_val, p_val


def _one_sided_spearmanr(x: np.ndarray, y: np.ndarray):
    """Compute one-sided (alternative='greater') Spearman correlation and p-value safely."""
    n = len(x)
    if n < 3 or np.std(x) <= 1e-8 or np.std(y) <= 1e-8:
        return 0.0, 1.0
    try:
        rho, p = spearmanr(x, y, alternative="greater")
    except TypeError:
        rho, _ = spearmanr(x, y)
        if not np.isfinite(rho):
            return 0.0, 1.0
        if rho >= 1.0 - 1e-12:
            p = 0.0
        elif rho <= -1.0 + 1e-12:
            p = 1.0
        else:
            t_stat = float(rho) * math.sqrt((n - 2) / max(1e-12, 1.0 - float(rho) ** 2))
            p = float(student_t.sf(t_stat, df=n - 2))
    rho_val = 0.0 if not np.isfinite(rho) else float(rho)
    p_val = 1.0 if not np.isfinite(p) else float(np.clip(p, 0.0, 1.0))
    return rho_val, p_val


def _zscore_gene_columns(matrix: np.ndarray) -> np.ndarray:
    """Z-score each gene column across samples; constant columns become 0.0."""
    arr = np.asarray(matrix, dtype=float)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    z = np.full_like(arr, np.nan, dtype=float)
    for col in range(arr.shape[1]):
        vals = arr[:, col]
        finite = np.isfinite(vals)
        if not np.any(finite):
            continue
        v_clean = vals[finite]
        mean_v = float(np.mean(v_clean))
        std_v = float(np.std(v_clean))
        if std_v > 1e-8:
            z[finite, col] = (v_clean - mean_v) / std_v
        else:
            z[finite, col] = 0.0
    return z


def compute_zscored_overall_correlation(predictions: np.ndarray, targets: np.ndarray):
    """Compute gene-wise z-scored flattened Pearson and Spearman correlations (avoids Simpson's paradox)."""
    pred_z = _zscore_gene_columns(predictions)
    target_z = _zscore_gene_columns(targets)
    pred_flat = pred_z.flatten()
    target_flat = target_z.flatten()

    mask = np.isfinite(pred_flat) & np.isfinite(target_flat)
    pred_clean = pred_flat[mask]
    target_clean = target_flat[mask]

    if len(pred_clean) >= 3 and np.std(pred_clean) > 1e-8 and np.std(target_clean) > 1e-8:
        r_pearson, _ = pearsonr(target_clean, pred_clean)
        r_spearman, _ = spearmanr(target_clean, pred_clean)
        r_pearson = 0.0 if not np.isfinite(r_pearson) else float(r_pearson)
        r_spearman = 0.0 if not np.isfinite(r_spearman) else float(r_spearman)
    else:
        r_pearson, r_spearman = 0.0, 0.0

    return pred_clean, target_clean, r_pearson, r_spearman


def _load_expression_file(expr_file_path: str, count_col: str = 'tpm_unstranded'):
    """Load expression file via load_expression_data, preferring tpm_unstranded when present."""
    params = inspect.signature(load_expression_data).parameters
    if 'count_col' in params:
        edf = load_expression_data(expr_file_path, count_col=count_col)
    else:
        edf = load_expression_data(expr_file_path)
    if edf is not None and not edf.empty and count_col in edf.columns:
        return edf[[count_col]].copy()
    return edf

class ModelEvaluator:
    """Evaluator for trained MIL models."""
    
    def __init__(self, model, device, config):
        self.model = model
        self.device = device
        self.config = config
        self.logger = logging.getLogger(__name__)
        
        # Set model to eval mode
        self.model.eval()
    
    def predict(self, data_loader):
        """Generate predictions for a dataset."""
        all_predictions = []
        all_targets = []
        all_attention_weights = []
        all_slide_ids = []
        all_barcodes = []
        
        self.logger.info("Generating predictions...")
        
        with torch.no_grad():
            for batch_idx, batch in enumerate(data_loader):
                # Get data
                features = [f.to(self.device) for f in batch['features']]
                targets = batch['expression'].to(self.device)
                slide_ids = batch['slide_ids']
                barcodes = batch['barcodes']
                
                # Forward pass
                predictions, attention_weights = self.model(features)
                
                # Store results
                all_predictions.append(predictions.cpu().numpy())
                all_targets.append(targets.cpu().numpy())
                all_attention_weights.extend(attention_weights)
                all_slide_ids.extend(slide_ids)
                all_barcodes.extend(barcodes)
                
                if (batch_idx + 1) % 10 == 0:
                    self.logger.info(f"Processed {batch_idx + 1}/{len(data_loader)} batches")
        
        # Concatenate results
        all_predictions = np.vstack(all_predictions)
        all_targets = np.vstack(all_targets)
        
        return {
            'predictions': all_predictions,
            'targets': all_targets,
            'attention_weights': all_attention_weights,
            'slide_ids': all_slide_ids,
            'barcodes': all_barcodes
        }
    
    def compute_metrics(self, predictions, targets, gene_names=None, gene_ids=None):
        """Compute comprehensive evaluation metrics with one-sided predictability tests."""
        metrics = {}
        
        # Overall metrics
        mse = float(np.mean((predictions - targets) ** 2))
        mae = float(np.mean(np.abs(predictions - targets)))
        
        metrics['mse'] = mse
        metrics['mae'] = mae
        
        # Per-gene correlations
        gene_metrics = []
        pearson_scores = []
        spearman_scores = []
        pearson_pvals = []
        spearman_pvals = []
        
        n_genes = targets.shape[1]
        
        for gene_idx in range(n_genes):
            y_true = targets[:, gene_idx]
            y_pred = predictions[:, gene_idx]
            
            # Remove NaN/infinite values
            mask = np.isfinite(y_true) & np.isfinite(y_pred)
            if mask.sum() < 3:  # Need at least 3 points for correlation
                continue
            
            y_true_clean = y_true[mask]
            y_pred_clean = y_pred[mask]
            
            try:
                # Record r=0.0, p=1.0 for collapsed constant predictions OR constant targets (never drop)
                if np.var(y_true_clean) == 0 or np.var(y_pred_clean) == 0:
                    pearson_r, pearson_p = 0.0, 1.0
                    spearman_r, spearman_p = 0.0, 1.0
                else:
                    pearson_r, pearson_p = _one_sided_pearsonr(y_true_clean, y_pred_clean)
                    spearman_r, spearman_p = _one_sided_spearmanr(y_true_clean, y_pred_clean)
                
                gene_name = gene_names[gene_idx] if gene_names and gene_idx < len(gene_names) else f"gene_{gene_idx}"
                gene_id = gene_ids[gene_idx] if gene_ids and gene_idx < len(gene_ids) else str(gene_name)
                
                gene_metric = {
                    'gene_idx': int(gene_idx),
                    'gene_id': str(gene_id),
                    'gene_name': str(gene_name),
                    'pearson': float(pearson_r),
                    'pearson_p': float(pearson_p),
                    'spearman': float(spearman_r),
                    'spearman_p': float(spearman_p),
                    'mse': float(np.mean((y_true_clean - y_pred_clean) ** 2)),
                    'mae': float(np.mean(np.abs(y_true_clean - y_pred_clean))),
                    'n_samples': int(len(y_true_clean))
                }
                
                gene_metrics.append(gene_metric)
                pearson_scores.append(float(pearson_r))
                spearman_scores.append(float(spearman_r))
                pearson_pvals.append(float(pearson_p))
                spearman_pvals.append(float(spearman_p))
                
            except Exception as e:
                self.logger.warning(f"Error computing correlation for gene {gene_idx}: {e}")
                continue
        
        # Summary statistics
        if pearson_scores:
            metrics['median_pearson'] = float(np.median(pearson_scores))
            metrics['mean_pearson'] = float(np.mean(pearson_scores))
            metrics['std_pearson'] = float(np.std(pearson_scores))
            
            metrics['median_spearman'] = float(np.median(spearman_scores))
            metrics['mean_spearman'] = float(np.mean(spearman_scores))
            metrics['std_spearman'] = float(np.std(spearman_scores))
            
            metrics['n_genes_evaluated'] = int(len(pearson_scores))
            
            # One-sided BH-FDR correction
            alpha = self.config.get('evaluation', {}).get('fdr_alpha', 0.05)
            
            pearson_significant, pearson_qvals = apply_fdr_correction(pearson_pvals, alpha)
            spearman_significant, spearman_qvals = apply_fdr_correction(spearman_pvals, alpha)
            
            metrics['n_genes_significant_pearson'] = int(pearson_significant.sum())
            metrics['n_genes_significant_spearman'] = int(spearman_significant.sum())
            
            # Add significance and q-values to gene metrics
            for i, gene_metric in enumerate(gene_metrics):
                gene_metric['pearson_q'] = float(pearson_qvals[i])
                gene_metric['spearman_q'] = float(spearman_qvals[i])
                gene_metric['pearson_significant'] = bool(pearson_significant[i])
                gene_metric['spearman_significant'] = bool(spearman_significant[i])
        
        metrics['gene_metrics'] = gene_metrics
        
        return metrics
    
    def create_visualizations(self, results, metrics, output_dir, top_n=20):
        """Create evaluation visualizations."""
        self.logger.info("Creating visualizations...")
        
        predictions = results['predictions']
        targets = results['targets']
        gene_metrics = metrics['gene_metrics']
        
        # Create output directory
        fig_dir = os.path.join(output_dir, "figures")
        os.makedirs(fig_dir, exist_ok=True)
        
        # 1. Overall within-gene correlation scatter plot (gene-wise z-scored to avoid Simpson's paradox)
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        
        pred_clean, target_clean, r_pearson, r_spearman = compute_zscored_overall_correlation(
            predictions, targets
        )
        
        # Sample for visualization (if too many points)
        if len(pred_clean) > 10000:
            indices = np.random.choice(len(pred_clean), 10000, replace=False)
            pred_sample = pred_clean[indices]
            target_sample = target_clean[indices]
        else:
            pred_sample = pred_clean
            target_sample = target_clean
        
        # Pearson
        axes[0].scatter(target_sample, pred_sample, alpha=0.5, s=1)
        if len(target_sample) > 0:
            axes[0].plot([target_sample.min(), target_sample.max()],
                        [target_sample.min(), target_sample.max()], 'r--')
        axes[0].set_xlabel('True Expression (Gene-wise Z-score)')
        axes[0].set_ylabel('Predicted Expression (Gene-wise Z-score)')
        axes[0].set_title(f'Overall Within-Gene Correlation (Pearson r = {r_pearson:.3f})')
        
        # Spearman
        axes[1].scatter(target_sample, pred_sample, alpha=0.5, s=1)
        if len(target_sample) > 0:
            axes[1].plot([target_sample.min(), target_sample.max()],
                        [target_sample.min(), target_sample.max()], 'r--')
        axes[1].set_xlabel('True Expression (Gene-wise Z-score)')
        axes[1].set_ylabel('Predicted Expression (Gene-wise Z-score)')
        axes[1].set_title(f'Overall Within-Gene Correlation (Spearman ρ = {r_spearman:.3f})')
        
        plt.tight_layout()
        plt.savefig(os.path.join(fig_dir, "overall_correlation.png"), dpi=300, bbox_inches='tight')
        plt.close()
        
        # 2. Top predictable genes
        if gene_metrics:
            # Sort by Spearman correlation
            sorted_genes = sorted(gene_metrics, key=lambda x: x.get('spearman', 0), reverse=True)
            top_genes = sorted_genes[:top_n]
            
            fig, axes = plt.subplots(4, 5, figsize=(20, 16))
            axes = axes.flatten()
            
            for i, gene_metric in enumerate(top_genes):
                if i >= len(axes):
                    break
                
                gene_idx = gene_metric['gene_idx']
                gene_name = gene_metric['gene_name']
                spearman_r = gene_metric['spearman']
                
                y_true = targets[:, gene_idx]
                y_pred = predictions[:, gene_idx]
                
                # Remove NaN
                mask = ~(np.isnan(y_true) | np.isnan(y_pred))
                y_true_clean = y_true[mask]
                y_pred_clean = y_pred[mask]
                
                axes[i].scatter(y_true_clean, y_pred_clean, alpha=0.6, s=20)
                if len(y_true_clean) > 0:
                    axes[i].plot([y_true_clean.min(), y_true_clean.max()], 
                               [y_true_clean.min(), y_true_clean.max()], 'r--')
                axes[i].set_xlabel('True Expression')
                axes[i].set_ylabel('Predicted Expression')
                axes[i].set_title(f'{gene_name}\n(ρ = {spearman_r:.3f})')
                axes[i].grid(True, alpha=0.3)
            
            # Hide unused subplots
            for i in range(len(top_genes), len(axes)):
                axes[i].set_visible(False)
            
            plt.tight_layout()
            plt.savefig(os.path.join(fig_dir, "top_genes_correlation.png"), dpi=300, bbox_inches='tight')
            plt.close()
            
            # 3. Correlation distribution
            pearson_scores = [g['pearson'] for g in gene_metrics]
            spearman_scores = [g['spearman'] for g in gene_metrics]
            
            fig, axes = plt.subplots(1, 2, figsize=(12, 5))

            def _plot_corr_hist(ax, values, color, xlabel, title):
                arr = np.asarray(values, dtype=float)
                arr = arr[np.isfinite(arr)]
                if len(arr) == 0:
                    return
                if np.ptp(arr) <= 1e-8:
                    center = float(arr[0])
                    ax.hist(arr, bins=1, range=(center - 0.05, center + 0.05), alpha=0.7, color=color)
                else:
                    ax.hist(arr, bins=min(50, max(5, len(arr))), alpha=0.7, color=color)
                med = float(np.median(arr))
                ax.axvline(med, color='red', linestyle='--', label=f'Median = {med:.3f}')
                ax.set_xlabel(xlabel)
                ax.set_ylabel('Number of Genes')
                ax.set_title(title)
                ax.legend()
                ax.grid(True, alpha=0.3)

            _plot_corr_hist(axes[0], pearson_scores, 'blue', 'Pearson Correlation', 'Distribution of Pearson Correlations')
            _plot_corr_hist(axes[1], spearman_scores, 'green', 'Spearman Correlation', 'Distribution of Spearman Correlations')
            
            plt.tight_layout()
            plt.savefig(os.path.join(fig_dir, "correlation_distributions.png"), dpi=300, bbox_inches='tight')
            plt.close()
        
        self.logger.info(f"Visualizations saved to {fig_dir}")
        return {'overall_pearson': r_pearson, 'overall_spearman': r_spearman}
    
    def analyze_attention(self, results, output_dir, top_slides=10):
        """Analyze attention patterns."""
        self.logger.info("Analyzing attention patterns...")
        
        attention_weights = results['attention_weights']
        slide_ids = results['slide_ids']
        
        if not attention_weights:
            self.logger.warning("No attention weights available")
            return
        
        # Compute attention statistics per slide
        slide_attention_stats = {}
        
        for slide_id, attn_weights in zip(slide_ids, attention_weights):
            if isinstance(attn_weights, torch.Tensor):
                attn_weights = attn_weights.cpu().numpy()
            
            slide_attention_stats[slide_id] = {
                'mean_attention': float(np.mean(attn_weights)),
                'std_attention': float(np.std(attn_weights)),
                'max_attention': float(np.max(attn_weights)),
                'min_attention': float(np.min(attn_weights)),
                'entropy': float(-np.sum(attn_weights * np.log(attn_weights + 1e-8)))
            }
        
        # Save attention statistics
        attention_stats_path = os.path.join(output_dir, "attention_statistics.json")
        save_json(slide_attention_stats, attention_stats_path)
        
        self.logger.info(f"Attention statistics saved to {attention_stats_path}")

def load_model(checkpoint_path, device):
    """Load trained model from checkpoint."""
    try:
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        
        # Get model config
        config = checkpoint.get('config', {})
        model_config = config.get('training', {}).get('model', {})
        
        # Create model
        model = MILRegressor(
            input_dim=model_config.get('fdim', 512),
            hidden_dim=model_config.get('hidden', 1024),
            output_dim=model_config.get('out_dim', 1000)
        )
        
        # Load state dict
        model.load_state_dict(checkpoint['model_state_dict'])
        model = model.to(device)
        
        logging.info(f"Loaded model from {checkpoint_path}")
        return model, config
        
    except Exception as e:
        logging.error(f"Error loading model from {checkpoint_path}: {e}")
        return None, None

def _extract_gene_symbol_map(expr_file_path: str) -> dict:
    """Extract gene_id -> {'gene_name', 'gene_type'} metadata from STAR TSV or CSV."""
    try:
        if expr_file_path.endswith(('.tsv', '.tsv.gz', '.txt', '.txt.gz')):
            return load_gencode_gene_map(expr_file_path)
        if expr_file_path.endswith('.csv'):
            df_meta = pd.read_csv(
                expr_file_path,
                comment='#',
                usecols=lambda c: c in {'gene_id', 'gene_name', 'gene_type'},
                dtype=str,
            )
            if 'gene_id' in df_meta.columns:
                out = {}
                for _, r in df_meta.iterrows():
                    gid = str(r['gene_id']).strip()
                    if gid and not gid.startswith('N_'):
                        gname = str(r['gene_name']).strip() if 'gene_name' in df_meta.columns and pd.notna(r.get('gene_name')) else ''
                        gtype = str(r['gene_type']).strip() if 'gene_type' in df_meta.columns and pd.notna(r.get('gene_type')) else ''
                        out[gid] = {'gene_name': gname, 'gene_type': gtype}
                return out
    except Exception:
        pass
    return {}


def _resolve_split_patients(paired_df: pd.DataFrame, barcode_col: str, split_name: str, split_dir: str = None, config: dict = None):
    """Resolve patient list strictly for the requested split when split metadata is provided."""
    cfg_split_dir = split_dir or (config or {}).get('splits_dir') or (config or {}).get('data', {}).get('splits_dir')
    if cfg_split_dir:
        for fname in (f"{split_name}_patients.json", f"{split_name}_sample_ids.json"):
            cand = os.path.join(cfg_split_dir, fname)
            if os.path.exists(cand):
                with open(cand, 'r') as f:
                    return json.load(f)
        if split_dir:
            raise FileNotFoundError(f"No {split_name} split file found in --split-dir: {split_dir}")

    if 'split' in paired_df.columns:
        split_mask = paired_df['split'].astype(str).str.strip().str.lower() == split_name.lower()
        return paired_df.loc[split_mask, barcode_col].dropna().unique().tolist()

    return paired_df[barcode_col].dropna().unique().tolist()


def main():
    parser = argparse.ArgumentParser(description="Evaluate MIL model")
    parser.add_argument("--checkpoint", required=True, help="Model checkpoint path")
    parser.add_argument("--paired-csv", required=True, help="Paired samples CSV file")
    parser.add_argument("--out", required=True, help="Output directory")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"], 
                        help="Which split to evaluate")
    parser.add_argument("--split-dir", default=None, help="Optional directory with <split>_patients.json files")
    parser.add_argument("--device", default="auto", help="Device to use")
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size")
    
    args = parser.parse_args()
    logger = setup_logging()
    
    # Set device
    device = get_device(args.device)
    
    # Load model
    model, config = load_model(args.checkpoint, device)
    if model is None:
        logger.error("Failed to load model")
        return 1
    
    # Load paired data
    if not os.path.exists(args.paired_csv):
        logger.error(f"Paired CSV not found: {args.paired_csv}")
        return 1
    
    paired_df = pd.read_csv(args.paired_csv)
    logger.info(f"Loaded paired data: {len(paired_df)} samples")
    
    # Load actual expression data (fail fast if missing/unreadable)
    barcode_col = 'patient_barcode' if 'patient_barcode' in paired_df.columns else ('standard_barcode' if 'standard_barcode' in paired_df.columns else paired_df.columns[0])
    if 'standard_barcode' not in paired_df.columns:
        paired_df['standard_barcode'] = paired_df[barcode_col]
    expr_file = config.get('data', {}).get('expression_file') or os.path.join(os.path.dirname(args.paired_csv), "expression.csv")
    gene_meta_map = {}
    
    if expr_file and os.path.exists(expr_file):
        expression_data = _load_expression_file(expr_file, count_col='tpm_unstranded')
        if expression_data is None or expression_data.empty:
            logger.error(f"Failed to load valid expression data from {expr_file}")
            return 1
        gene_meta_map = _extract_gene_symbol_map(expr_file)
        logger.info(f"Loaded genuine expression data from {expr_file}: {expression_data.shape}")
    else:
        # Check if individual expression files exist in data/expression
        expr_dir = config.get('data', {}).get('expression_dir', 'data/expression')
        patient_expr = {}
        if os.path.exists(expr_dir) and 'rna_filename' in paired_df.columns:
            for _, row in paired_df.iterrows():
                p_bc = row[barcode_col]
                rna_f = os.path.join(expr_dir, str(row['rna_filename']))
                if os.path.exists(rna_f) and p_bc not in patient_expr:
                    try:
                        edf = _load_expression_file(rna_f, count_col='tpm_unstranded')
                        if edf is not None and not edf.empty:
                            series = edf['tpm_unstranded'] if 'tpm_unstranded' in edf.columns else edf.iloc[:, 0]
                            patient_expr[p_bc] = series
                            if not gene_meta_map:
                                gene_meta_map = _extract_gene_symbol_map(rna_f)
                    except Exception as e:
                        logger.warning(f"Failed reading expression file {rna_f}: {e}")
        if patient_expr:
            expression_data = pd.DataFrame(patient_expr)
            logger.info(f"Loaded paired patient expression profiles: {expression_data.shape}")
        else:
            logger.error(f"Expression data could not be loaded (checked {expr_file} and {expr_dir}); aborting evaluation.")
            return 1
    
    # Filter patients strictly to requested split when split info is available
    try:
        split_patients = _resolve_split_patients(
            paired_df=paired_df,
            barcode_col=barcode_col,
            split_name=args.split,
            split_dir=args.split_dir,
            config=config,
        )
    except FileNotFoundError as e:
        logger.error(str(e))
        return 1
    if not split_patients:
        logger.error(f"No patients found for split '{args.split}'")
        return 1
    splits = {args.split: split_patients}
    
    # Create data loader
    features_dir = config.get('data', {}).get('features_dir', 'data/features')
    
    try:
        data_loaders = create_data_loaders(
            paired_df=paired_df,
            features_dir=features_dir,
            expression_data=expression_data,
            splits=splits,
            batch_size=args.batch_size,
            patches_per_slide=128
        )
    except Exception as e:
        logger.error(f"Error creating data loader: {e}")
        return 1
    
    if not data_loaders.get(args.split):
        logger.error(f"Failed to create {args.split} data loader")
        return 1
    
    # Create evaluator
    evaluator = ModelEvaluator(model, device, config)
    
    # Generate predictions
    try:
        results = evaluator.predict(data_loaders[args.split])
    except Exception as e:
        logger.error(f"Error generating predictions: {e}")
        return 1

    # Preserve real gene IDs and HGNC symbols from expression metadata / dataset
    eval_ds = data_loaders[args.split].dataset
    gene_ids = [str(g) for g in eval_ds.expression_data.index]
    n_targets = results['targets'].shape[1]
    if len(gene_ids) != n_targets:
        gene_ids = [f"gene_{i}" for i in range(n_targets)]
    gene_names = [
        (gene_meta_map[gid]['gene_name'] or gid) if gid in gene_meta_map else gid
        for gid in gene_ids
    ]
    
    # Compute metrics
    try:
        metrics = evaluator.compute_metrics(
            results['predictions'], 
            results['targets'],
            gene_names=gene_names,
            gene_ids=gene_ids,
        )
    except Exception as e:
        logger.error(f"Error computing metrics: {e}")
        return 1
    
    # Create output directory
    os.makedirs(args.out, exist_ok=True)
    
    # Save results
    results_to_save = {
        'predictions': results['predictions'].tolist(),
        'targets': results['targets'].tolist(),
        'genes': gene_ids,
        'gene_names': gene_names,
        'slide_ids': results['slide_ids'],
        'barcodes': results['barcodes']
    }
    
    results_path = os.path.join(args.out, "predictions.json")
    save_json(results_to_save, results_path)
    logger.info(f"Saved predictions to {results_path}")
    
    # Save metrics
    metrics_path = os.path.join(args.out, "metrics.json")
    save_json(metrics, metrics_path)
    logger.info(f"Saved metrics to {metrics_path}")
    
    # Create visualizations
    try:
        evaluator.create_visualizations(results, metrics, args.out)
    except Exception as e:
        logger.warning(f"Error creating visualizations: {e}")
    
    # Analyze attention
    try:
        evaluator.analyze_attention(results, args.out)
    except Exception as e:
        logger.warning(f"Error analyzing attention: {e}")
    
    # Print summary
    logger.info("\nEvaluation Summary:")
    logger.info(f"MSE: {metrics.get('mse', 0):.4f}")
    logger.info(f"MAE: {metrics.get('mae', 0):.4f}")
    logger.info(f"Median Pearson: {metrics.get('median_pearson', 0):.4f}")
    logger.info(f"Median Spearman: {metrics.get('median_spearman', 0):.4f}")
    logger.info(f"Genes evaluated: {metrics.get('n_genes_evaluated', 0)}")
    logger.info(f"Significant genes (Spearman): {metrics.get('n_genes_significant_spearman', 0)}")
    
    logger.info("Evaluation completed successfully")
    return 0

if __name__ == "__main__":
    exit(main())