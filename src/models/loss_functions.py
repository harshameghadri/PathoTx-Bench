#!/usr/bin/env python3
"""
Custom Loss Functions for Computational Pathology & Multi-Omics Regression.
Implements:
1. DifferentiablePearsonLoss: Maximizes per-gene Pearson rank correlation across cohort samples.
2. HybridMSEPearsonLoss: Multi-objective objective combining absolute error and correlation.
3. CellTypeRegularizedLoss: Joint loss for gene expression and auxiliary cell-type deconvolution fractions.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Dict, Union


class DifferentiablePearsonLoss(nn.Module):
    """
    Differentiable gene-wise Pearson correlation loss.
    Loss = 1 - mean(Pearson r across all G genes in the batch)
    """
    
    def __init__(self, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        
    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        """
        Args:
            y_pred: Predicted gene expressions of shape (B, G) [B samples, G genes]
            y_true: Ground truth gene expressions of shape (B, G)
            
        Returns:
            Scalar loss value in [0, 2], where 0 indicates perfect positive correlation (r = +1.0)
        """
        y_pred = y_pred.float()
        y_true = y_true.float()
        B = y_pred.size(0)
        if B <= 1:
            # Fallback for single sample: MSE proxy
            return F.mse_loss(y_pred, y_true)
            
        # Center predictions and targets around sample mean per gene
        pred_centered = y_pred - y_pred.mean(dim=0, keepdim=True)  # (B, G)
        true_centered = y_true - y_true.mean(dim=0, keepdim=True)  # (B, G)
        
        # Sample covariance and norms per gene
        cov = torch.sum(pred_centered * true_centered, dim=0)  # (G,)
        pred_var = torch.sum(pred_centered ** 2, dim=0)  # (G,)
        true_var = torch.sum(true_centered ** 2, dim=0)  # (G,)
        
        pred_norm = torch.sqrt(pred_var + self.eps)
        true_norm = torch.sqrt(true_var + self.eps)
        pearson_r = cov / (pred_norm * true_norm)  # (G,)
        
        # Exclude genes with zero target variance in this mini-batch so they do not dilute gradient
        valid_mask = true_var > 1e-8
        if valid_mask.any():
            pearson_r = pearson_r[valid_mask]
        
        # Pearson loss: 1 - mean(r)
        loss = 1.0 - torch.mean(pearson_r)
        return loss


class HybridMSEPearsonLoss(nn.Module):
    """
    Multi-objective loss combining MSE and Differentiable Pearson Correlation:
    L_total = lambda_mse * MSE(Y_hat, Y) + lambda_corr * (1 - r(Y_hat, Y))
    """
    
    def __init__(self, lambda_mse: float = 0.5, lambda_corr: float = 0.5, eps: float = 1e-6):
        super().__init__()
        self.lambda_mse = lambda_mse
        self.lambda_corr = lambda_corr
        self.mse_loss = nn.MSELoss()
        self.pearson_loss = DifferentiablePearsonLoss(eps=eps)
        
    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        """
        Args:
            y_pred: Predicted expression (B, G)
            y_true: Ground truth expression (B, G)
            
        Returns:
            Combined hybrid loss
        """
        l_mse = self.mse_loss(y_pred.float(), y_true.float())
        if y_pred.size(0) > 1:
            l_corr = self.pearson_loss(y_pred, y_true)
            return self.lambda_mse * l_mse + self.lambda_corr * l_corr
        return self.lambda_mse * l_mse


class CellTypeRegularizedLoss(nn.Module):
    """
    Joint loss function for gene expression prediction with auxiliary cell-type deconvolution:
    L_total = L_expression + lambda_cell * KL_Divergence(Predicted_Fractions, True_Fractions)
    """
    
    def __init__(self, lambda_expr: float = 1.0, lambda_cell: float = 0.3):
        super().__init__()
        self.lambda_expr = lambda_expr
        self.lambda_cell = lambda_cell
        self.expr_loss = HybridMSEPearsonLoss(lambda_mse=0.6, lambda_corr=0.4)
        
    def forward(self, 
                pred_expr: torch.Tensor, 
                true_expr: torch.Tensor, 
                pred_fractions: Optional[torch.Tensor] = None, 
                true_fractions: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            pred_expr: (B, G)
            true_expr: (B, G)
            pred_fractions: (B, C) [C cell types, e.g. CD8 T-cells, CAFs, Macrophages, Epithelial]
            true_fractions: (B, C)
        """
        loss = self.lambda_expr * self.expr_loss(pred_expr, true_expr)
        
        if pred_fractions is not None and true_fractions is not None:
            # KL divergence for probability simplex cell fraction distributions
            pred_log_prob = torch.log(pred_fractions.clamp(min=1e-6))
            kl_loss = F.kl_div(pred_log_prob, true_fractions, reduction='batchmean')
            loss = loss + self.lambda_cell * kl_loss
            
        return loss
