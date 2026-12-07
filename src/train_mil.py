#!/usr/bin/env python3
"""
Train Multi-Instance Learning model for gene expression prediction.

Usage:
  python train_mil.py --config config.yaml --device mps --split-dir splits/ --run-id run_test
"""

import argparse
import os
import json
import logging
from pathlib import Path
from typing import Optional
import pandas as pd
import numpy as np
import yaml

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
try:
    import wandb
except ImportError:
    wandb = None

# Robust imports with fallback mechanisms
import sys
from pathlib import Path

# Add src directory to path for imports
current_dir = Path(__file__).parent
if str(current_dir) not in sys.path:
    sys.path.insert(0, str(current_dir))
if str(current_dir.parent) not in sys.path:
    sys.path.insert(0, str(current_dir.parent))

# Import utilities and dataset functions
try:
    from utils import (
        load_config, set_random_seeds, get_device, save_json, 
        load_expression_data, filter_top_variable_genes,
        EarlyStopping, log_system_info, load_and_process_expression_data
    )
    from dataset import create_data_loaders
except ImportError:
    # Fallback imports
    try:
        from src.utils import (
            load_config, set_random_seeds, get_device, save_json, 
            load_expression_data, filter_top_variable_genes,
            EarlyStopping, log_system_info, load_and_process_expression_data
        )
        from src.dataset import create_data_loaders
    except ImportError:
        print("Error: Could not import required modules. Please run from project root or install package.")
        sys.exit(1)

def setup_logging():
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    return logging.getLogger(__name__)

class AttentionPooling(nn.Module):
    """Gated attention pooling for MIL."""
    
    def __init__(self, input_dim, hidden_dim=128):
        super().__init__()
        
        self.attention = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1)
        )
        
        self.gating = nn.Sequential(
            nn.Linear(input_dim, input_dim),
            nn.Sigmoid()
        )
        
    def forward(self, features):
        """
        Args:
            features: List of tensors, each with shape (n_patches_i, input_dim)
        
        Returns:
            pooled_features: Tensor with shape (batch_size, input_dim)
            attention_weights: List of tensors with attention weights
        """
        pooled_features = []
        attention_weights = []
        
        for feat in features:
            # feat shape: (n_patches, input_dim)
            
            # Compute attention scores
            attn_scores = self.attention(feat)  # (n_patches, 1)
            attn_weights = torch.softmax(attn_scores, dim=0)  # (n_patches, 1)
            
            # Compute gating
            gate = self.gating(feat)  # (n_patches, input_dim)
            
            # Apply gated attention
            gated_feat = feat * gate  # Element-wise gating
            weighted_feat = gated_feat * attn_weights  # (n_patches, input_dim)
            
            # Pool features
            pooled_feat = weighted_feat.sum(dim=0)  # (input_dim,)
            
            pooled_features.append(pooled_feat)
            attention_weights.append(attn_weights.squeeze(-1))
        
        # Stack batch
        pooled_features = torch.stack(pooled_features)  # (batch_size, input_dim)
        
        return pooled_features, attention_weights

class MILRegressor(nn.Module):
    """Multi-Instance Learning model for gene expression regression."""
    
    def __init__(self, input_dim=512, hidden_dim=1024, output_dim=1000, dropout=0.5):
        super().__init__()
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        
        # Normalize patch inputs before attention pooling
        self.input_norm = nn.LayerNorm(input_dim)
        
        # Attention pooling
        self.attention_pooling = AttentionPooling(input_dim, max(32, hidden_dim // 4))
        
        # Normalize pooled slide embedding before regression and residual skip
        self.pool_norm = nn.LayerNorm(input_dim)
        
        # MLP regressor
        self.regressor = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, output_dim)
        )
        
        # Direct residual linear skip from LayerNorm(pooled_features)
        self.residual_proj = nn.Linear(input_dim, output_dim)
        
    def forward(self, features):
        """
        Args:
            features: List of tensors, each with shape (n_patches_i, input_dim),
                      or a 2D/3D tensor.
        
        Returns:
            predictions: Tensor with shape (batch_size, output_dim)
            attention_weights: List of attention weights for interpretability
        """
        if torch.is_tensor(features):
            if features.dim() == 1:
                features = [features.unsqueeze(0)]
            elif features.dim() == 2:
                features = [features]
            elif features.dim() == 3:
                features = [features[i] for i in range(features.size(0))]
        
        normed_features = [
            self.input_norm(f if f.dim() == 2 else f.unsqueeze(0))
            for f in features
        ]
        
        # Apply attention pooling
        pooled_features, attention_weights = self.attention_pooling(normed_features)
        
        # Predict gene expression with LayerNorm + residual linear skip
        pooled_normed = self.pool_norm(pooled_features)
        predictions = self.regressor(pooled_normed) + self.residual_proj(pooled_normed)
        
        return predictions, attention_weights

class MILTrainer:
    """Trainer for MIL models."""
    
    def __init__(
        self,
        model,
        config,
        device,
        run_id,
        checkpoint_dir: Optional[str] = None,
        output_dir: Optional[str] = None,
    ):
        self.model = model
        self.config = config
        self.device = device
        self.run_id = run_id
        self.logger = logging.getLogger(__name__)
        
        # Setup optimization
        self.setup_optimization()
        
        # Setup checkpointing (never pollute CWD results/checkpoints when output_dir/checkpoint_dir given)
        resolved_ckpt_dir = checkpoint_dir
        if resolved_ckpt_dir is None and output_dir is not None:
            resolved_ckpt_dir = str(Path(output_dir) / "checkpoints")
        if resolved_ckpt_dir is None:
            cfg_ckpt = (config or {}).get("checkpoint_dir") or (config or {}).get("training", {}).get("checkpoint_dir")
            cfg_out = (config or {}).get("output_dir")
            if cfg_ckpt:
                resolved_ckpt_dir = str(cfg_ckpt)
            elif cfg_out:
                resolved_ckpt_dir = str(Path(cfg_out) / "checkpoints")
            else:
                resolved_ckpt_dir = os.path.join("results", "checkpoints")
        self.checkpoint_dir = str(resolved_ckpt_dir)
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        
        # Setup early stopping
        patience = config.get('training', {}).get('callbacks', {}).get('early_stopping_patience', 8)
        self.early_stopping = EarlyStopping(patience=patience)
        
        # Metrics tracking
        self.train_losses = []
        self.val_losses = []
        self.best_val_loss = float('inf')
        
        # Setup wandb if configured
        self.use_wandb = bool(config.get('logging', {}).get('wandb', False)) and wandb is not None
        if config.get('logging', {}).get('wandb', False) and wandb is None:
            self.logger.warning("wandb requested in config, but wandb is not installed; disabling wandb logging.")
        if self.use_wandb:
            self.setup_wandb()
    
    def setup_optimization(self):
        """Setup optimizer and loss function."""
        opt_config = self.config.get('training', {}).get('optimization', {})
        
        # Optimizer
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=opt_config.get('lr', 1e-4),
            weight_decay=opt_config.get('weight_decay', 1e-5)
        )
        
        # Loss function
        self.criterion = nn.MSELoss()
        
        # Learning rate scheduler
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='min', factor=0.5, patience=5
        )
    
    def setup_wandb(self):
        """Setup Weights & Biases logging."""
        if wandb is None:
            self.use_wandb = False
            return
        try:
            wandb.init(
                project="pathotx-bench",
                name=f"{self.config.get('logging', {}).get('run_name', 'pathotx_bench_run')}_{self.run_id}",
                config=self.config
            )
            self.logger.info("Initialized wandb logging")
        except Exception as e:
            self.logger.warning(f"Could not initialize wandb: {e}")
            self.use_wandb = False
    
    def train_epoch(self, data_loader):
        """Train for one epoch."""
        self.model.train()
        epoch_losses = []
        
        for batch_idx, batch in enumerate(data_loader):
            # Get data
            features = [f.to(self.device) for f in batch['features']]  # List of tensors moved to device
            targets = batch['expression'].to(self.device)  # (batch_size, n_genes)
            
            # Forward pass
            predictions, attention_weights = self.model(features)
            
            # Compute loss
            loss = self.criterion(predictions, targets)
            
            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            self.optimizer.step()
            
            epoch_losses.append(loss.item())
            
            if (batch_idx + 1) % 10 == 0:
                self.logger.info(f"Batch {batch_idx + 1}/{len(data_loader)}, Loss: {loss.item():.4f}")
        
        return np.mean(epoch_losses)
    
    def validate_epoch(self, data_loader):
        """Validate for one epoch."""
        self.model.eval()
        epoch_losses = []
        all_predictions = []
        all_targets = []
        
        with torch.no_grad():
            for batch in data_loader:
                # Get data
                features = [f.to(self.device) for f in batch['features']]
                targets = batch['expression'].to(self.device)
                
                # Forward pass
                predictions, attention_weights = self.model(features)
                
                # Compute loss
                loss = self.criterion(predictions, targets)
                epoch_losses.append(loss.item())
                
                # Store for metrics
                all_predictions.append(predictions.cpu().numpy())
                all_targets.append(targets.cpu().numpy())
        
        # Compute metrics
        all_predictions = np.vstack(all_predictions)
        all_targets = np.vstack(all_targets)
        
        return np.mean(epoch_losses), all_predictions, all_targets
    
    def compute_correlation_metrics(self, predictions, targets):
        """Compute correlation metrics with robust error handling."""
        from scipy.stats import pearsonr, spearmanr
        import warnings
        
        metrics = {}
        
        # Per-gene correlations
        gene_correlations = []
        for gene_idx in range(targets.shape[1]):
            y_true = targets[:, gene_idx]
            y_pred = predictions[:, gene_idx]
            
            # Remove NaN and infinite values
            mask = np.isfinite(y_true) & np.isfinite(y_pred)
            if mask.sum() < 3:  # Need at least 3 points for meaningful correlation
                continue
            
            y_true_clean = y_true[mask]
            y_pred_clean = y_pred[mask]
            
            # Check for zero variance in targets
            if np.var(y_true_clean) == 0:
                continue

            # Record 0.0 for collapsed constant predictions instead of dropping them
            if np.var(y_pred_clean) == 0:
                gene_correlations.append({
                    'gene_idx': gene_idx,
                    'pearson': 0.0,
                    'spearman': 0.0,
                    'n_samples': int(mask.sum())
                })
                continue
            
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    pearson_r, pearson_p = pearsonr(y_true_clean, y_pred_clean)
                    spearman_r, spearman_p = spearmanr(y_true_clean, y_pred_clean)
                    
                    # Only keep valid correlations
                    if np.isfinite(pearson_r) and np.isfinite(spearman_r):
                        gene_correlations.append({
                            'gene_idx': gene_idx,
                            'pearson': float(pearson_r),
                            'spearman': float(spearman_r),
                            'n_samples': int(mask.sum())
                        })
            except (ValueError, FloatingPointError) as e:
                self.logger.debug(f"Correlation error for gene {gene_idx}: {e}")
                continue
        
        if gene_correlations:
            pearson_scores = [g['pearson'] for g in gene_correlations]
            spearman_scores = [g['spearman'] for g in gene_correlations]
            
            metrics['median_pearson'] = np.median(pearson_scores)
            metrics['mean_pearson'] = np.mean(pearson_scores)
            metrics['median_spearman'] = np.median(spearman_scores)
            metrics['mean_spearman'] = np.mean(spearman_scores)
            metrics['n_genes_corr'] = len(gene_correlations)
        
        return metrics
    
    def save_checkpoint(self, epoch, val_loss, is_best=False):
        """Save model checkpoint."""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'val_loss': val_loss,
            'config': self.config,
            'run_id': self.run_id
        }
        
        # Save last checkpoint (overwrite each epoch)
        last_path = os.path.join(self.checkpoint_dir, f"{self.run_id}_last.pt")
        torch.save(checkpoint, last_path)

        # Save best checkpoint
        if is_best:
            best_path = os.path.join(self.checkpoint_dir, f"{self.run_id}_best.pt")
            torch.save(checkpoint, best_path)
            self.logger.info(f"Saved best checkpoint: {best_path}")
    
    def train(self, train_loader, val_loader, n_epochs):
        """Main training loop."""
        self.logger.info(f"Starting training for {n_epochs} epochs")
        
        for epoch in range(n_epochs):
            self.logger.info(f"Epoch {epoch + 1}/{n_epochs}")
            
            # Train
            train_loss = self.train_epoch(train_loader)
            self.train_losses.append(train_loss)
            
            # Validate
            val_loss, val_predictions, val_targets = self.validate_epoch(val_loader)
            self.val_losses.append(val_loss)
            
            # Compute validation metrics
            val_metrics = self.compute_correlation_metrics(val_predictions, val_targets)
            
            # Learning rate scheduling
            self.scheduler.step(val_loss)
            
            # Log metrics
            self.logger.info(f"Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
            if val_metrics:
                self.logger.info(f"Val Median Spearman: {val_metrics.get('median_spearman', 0):.4f}")
                self.logger.info(f"Val Median Pearson: {val_metrics.get('median_pearson', 0):.4f}")
            
            # Wandb logging
            if self.use_wandb and wandb is not None:
                log_dict = {
                    'epoch': epoch,
                    'train_loss': train_loss,
                    'val_loss': val_loss,
                    'lr': self.optimizer.param_groups[0]['lr']
                }
                log_dict.update({f'val_{k}': v for k, v in val_metrics.items()})
                wandb.log(log_dict)
            
            # Save checkpoint
            is_best = val_loss < self.best_val_loss
            if is_best:
                self.best_val_loss = val_loss
            
            self.save_checkpoint(epoch, val_loss, is_best)
            
            # Early stopping
            if self.early_stopping(val_loss, self.model):
                self.logger.info(f"Early stopping at epoch {epoch + 1}")
                break
        
        # Restore best weights
        self.early_stopping.restore(self.model)
        
        # Final save
        final_checkpoint_path = os.path.join(self.checkpoint_dir, f"{self.run_id}_final.pt")
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'config': self.config,
            'run_id': self.run_id,
            'best_val_loss': self.best_val_loss
        }, final_checkpoint_path)
        
        self.logger.info("Training completed")

def load_splits(split_dir):
    """Load train/val/test patient splits."""
    splits = {}
    
    for split_name in ['train', 'val', 'test']:
        split_file = os.path.join(split_dir, f"{split_name}_patients.json")
        if os.path.exists(split_file):
            with open(split_file, 'r') as f:
                splits[split_name] = json.load(f)
        else:
            logging.warning(f"Split file not found: {split_file}")
    
    return splits

def main():
    parser = argparse.ArgumentParser(description="Train MIL model")
    parser.add_argument("--config", required=True, help="Configuration YAML file")
    parser.add_argument("--device", default="auto", help="Device to use")
    parser.add_argument("--split-dir", required=True, help="Directory with patient splits")
    parser.add_argument("--run-id", required=True, help="Unique run identifier")
    parser.add_argument("--epochs", type=int, help="Number of epochs (overrides config)")
    parser.add_argument("--out-dir", default=None, help="Output directory for checkpoints/artifacts")
    parser.add_argument("--checkpoint-dir", default=None, help="Explicit directory for model checkpoints")
    parser.add_argument("--dry-run", action="store_true", help="Dry run without training")
    
    args = parser.parse_args()
    logger = setup_logging()
    
    # Load config
    config = load_config(args.config)
    if not config:
        logger.error("Failed to load configuration")
        return 1
    
    # Set device
    device = get_device(args.device)
    
    # Set random seed
    seed = config.get('training', {}).get('seed', 42)
    set_random_seeds(seed)
    
    # Log system info
    log_system_info()
    
    # Load splits
    splits = load_splits(args.split_dir)
    if not splits.get('train') or not splits.get('val'):
        logger.error("Missing train/val splits")
        return 1
    
    # Load paired data
    paired_csv = os.path.join("data", "paired_samples.csv")
    if not os.path.exists(paired_csv):
        logger.error(f"Paired samples file not found: {paired_csv}")
        return 1
    
    paired_df = pd.read_csv(paired_csv)
    logger.info(f"Loaded paired data: {len(paired_df)} samples")
    
    # Load expression data
    expr_config = config.get('expression', {})
    logger.info("Loading expression data...")
    
    expr_dir = expr_config.get('expr_dir', 'data/expression')
    
    try:
        # Load and combine expression files (train_patients prevents test-split variance/scaling leakage)
        expression_data = load_and_process_expression_data(
            expr_dir=expr_dir,
            paired_df=paired_df,
            transform=expr_config.get('transform', 'log2_tpm_plus1'),
            top_genes=expr_config.get('filter_top_genes', 1000),
            train_patients=splits["train"],
        )
        logger.info(f"Loaded expression data: {expression_data.shape}")
    except FileNotFoundError as e:
        logger.error(f"Expression data files not found: {e}")
        return 1
    except Exception as e:
        logger.error(f"Error loading expression data: {e}")
        return 1

    if expression_data is None or expression_data.empty:
        logger.error("Expression data is empty after loading")
        return 1
    
    # Create data loaders
    features_dir = config.get('data', {}).get('features_dir', 'data/features')
    if not os.path.exists(features_dir):
        logger.error(f"Features directory not found: {features_dir}")
        return 1
    
    batch_size = config.get('training', {}).get('optimization', {}).get('batch_size_slides', 8)
    patches_per_slide = config.get('training', {}).get('sampling', {}).get('patches_per_slide', 128)
    
    try:
        data_loaders = create_data_loaders(
            paired_df=paired_df,
            features_dir=features_dir,
            expression_data=expression_data,
            splits=splits,
            batch_size=batch_size,
            patches_per_slide=patches_per_slide
        )
    except Exception as e:
        logger.error(f"Error creating data loaders: {e}")
        return 1
    
    if not data_loaders.get('train') or not data_loaders.get('val'):
        logger.error("Failed to create train/val data loaders")
        return 1
    
    # Create model
    model_config = config.get('training', {}).get('model', {})
    input_dim = model_config.get('fdim', 512)
    hidden_dim = model_config.get('hidden', 1024)
    output_dim = model_config.get('out_dim', 1000)
    
    model = MILRegressor(
        input_dim=input_dim,
        hidden_dim=hidden_dim,
        output_dim=output_dim
    )
    
    model = model.to(device)
    logger.info(f"Created model with {sum(p.numel() for p in model.parameters())} parameters")
    
    if args.dry_run:
        logger.info("Dry run completed successfully")
        return 0
    
    # Create trainer
    trainer = MILTrainer(
        model,
        config,
        device,
        args.run_id,
        checkpoint_dir=args.checkpoint_dir,
        output_dir=args.out_dir,
    )
    
    # Train model
    n_epochs = args.epochs or config.get('training', {}).get('optimization', {}).get('epochs', 50)
    
    try:
        trainer.train(
            train_loader=data_loaders['train'],
            val_loader=data_loaders['val'],
            n_epochs=n_epochs
        )
    except Exception as e:
        logger.error(f"Training failed: {e}")
        return 1
    
    logger.info("Training completed successfully")
    return 0

if __name__ == "__main__":
    exit(main())