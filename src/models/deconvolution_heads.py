#!/usr/bin/env python3
"""
Biological Target Engineering & Deconvolution Modules.

Implements:
1. CellTypeDeconvolutionHead: Predicts discrete cell-type proportions (CD8+ T-cells, CAFs, Macrophages, etc.)
2. PathwayActivityHead: Predicts MSigDB Hallmark pathway latent activity vectors.
3. MultiTaskMILRegressor: Joint architecture optimizing expression + cell composition + pathway programs.
"""

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .spatial_graph_models import PatchGCNRegressor


class CellTypeDeconvolutionHead(nn.Module):
    """
    Auxiliary head estimating cell-type fraction distributions from slide representations.
    Outputs probability simplex over major TME cell types:
    - CD8+ Cytotoxic T-Cells
    - CD4+ Helper T-Cells / Regulatory T-Cells
    - B-Cells / Plasma Cells
    - Macrophages (M1 / M2)
    - Cancer-Associated Fibroblasts (CAFs / Stroma)
    - Vascular Endothelial Cells
    - Epithelial Tumor Cells
    """
    
    CELL_TYPES = [
        "CD8_T_Cells", "CD4_T_Cells", "B_Plasma_Cells",
        "Macrophages", "CAFs_Stroma", "Endothelial_Cells", "Epithelial_Tumor"
    ]
    
    def __init__(self, input_dim: int = 256, n_cell_types: int = 7, dropout: float = 0.1):
        super().__init__()
        self.n_cell_types = n_cell_types
        self.head = nn.Sequential(
            nn.Linear(input_dim, input_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(input_dim // 2, n_cell_types)
        )
        
    def forward(self, slide_repr: torch.Tensor) -> torch.Tensor:
        """
        Args:
            slide_repr: Slide-level aggregated feature vector (B, input_dim)
            
        Returns:
            Cell-type fractions summing to 1.0 (B, n_cell_types)
        """
        logits = self.head(slide_repr)
        return F.softmax(logits, dim=-1)


class PathwayActivityHead(nn.Module):
    """
    Auxiliary head predicting latent MSigDB Hallmark pathway activity scores (e.g. EMT, Inflammatory, G2M).
    Stabilizes high-dimensional regression by projecting into coherent low-dimensional biological manifolds.
    """
    
    def __init__(self, input_dim: int = 256, n_pathways: int = 50, dropout: float = 0.1):
        super().__init__()
        self.n_pathways = n_pathways
        self.head = nn.Sequential(
            nn.Linear(input_dim, input_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(input_dim, n_pathways)
        )
        
    def forward(self, slide_repr: torch.Tensor) -> torch.Tensor:
        """Returns pathway activity scores of shape (B, n_pathways)."""
        return self.head(slide_repr)


class MultiTaskMILRegressor(nn.Module):
    """
    Multi-Task Histopathology Multi-Omics Model.
    Jointly predicts:
    1. Continuous Gene Expression Profiles (G genes, e.g. 1000)
    2. Cell-Type Fraction Deconvolution (C cell types, e.g. 7)
    3. Hallmark Pathway Activity Scores (P pathways, e.g. 50)
    """
    
    def __init__(self, 
                 input_dim: int = 2048, 
                 hidden_dim: int = 256, 
                 n_genes: int = 1000, 
                 n_cell_types: int = 7, 
                 n_pathways: int = 50, 
                 dropout: float = 0.2):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.n_genes = n_genes
        
        # Spatial Graph GCN Backbone
        self.backbone = PatchGCNRegressor(
            input_dim=input_dim, 
            hidden_dim=hidden_dim, 
            n_genes=n_genes, 
            n_layers=3, 
            dropout=dropout
        )
        
        # Auxiliary Heads
        self.cell_head = CellTypeDeconvolutionHead(input_dim=hidden_dim, n_cell_types=n_cell_types, dropout=dropout)
        self.pathway_head = PathwayActivityHead(input_dim=hidden_dim, n_pathways=n_pathways, dropout=dropout)
        
    def forward(self, features: torch.Tensor, coords: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """
        Returns:
            Dict containing:
            - 'gene_expression': (1, n_genes)
            - 'cell_fractions': (1, n_cell_types)
            - 'pathway_activities': (1, n_pathways)
            - 'attention_weights': (N,)
        """
        preds, attn, slide_repr = self.backbone(features, coords, return_attention=True, return_slide_repr=True)
        
        cell_fractions = self.cell_head(slide_repr)
        pathway_activities = self.pathway_head(slide_repr)
        
        return {
            "gene_expression": preds,
            "cell_fractions": cell_fractions,
            "pathway_activities": pathway_activities,
            "attention_weights": attn
        }
