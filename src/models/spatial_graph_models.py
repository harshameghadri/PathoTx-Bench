#!/usr/bin/env python3
"""
Spatial Graph & Edge-Aware Microenvironment Networks for Computational Pathology.

Implements:
1. KNNGraphBuilder: Spatial k-NN graph construction from patch (x, y) coordinates.
2. PatchGCNRegressor: Multi-layer Graph Convolutional Network modeling local tissue microenvironments.
3. EdgeAwareSpatialTransformer: Relative 2D spatial distance-biased Transformer for WSI bags.
"""

import math
import logging
from typing import Optional, Tuple, List, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class KNNGraphBuilder:
    """
    Constructs a k-Nearest Neighbor spatial graph from 2D patch coordinates.
    Computes adjacency matrix, edge indices, and continuous relative distance features.
    """

    def __init__(self, k: int = 8):
        self.k = int(k)

    def __call__(
        self,
        coords: torch.Tensor,
        slide_ids: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.build_knn_graph(coords, k=self.k, slide_ids=slide_ids)

    @staticmethod
    def build_knn_graph(
        coords: torch.Tensor,
        k: int = 8,
        slide_ids: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            coords: Patch coordinates tensor of shape (N, 2) [x, y in Level-0 or normalized units]
            k: Number of nearest spatial neighbors (default: 8, capturing 3x3 neighborhood)
            slide_ids: Optional per-patch slide identifier tensor of shape (N,) preventing cross-slide edges

        Returns:
            edge_index: Graph edge indices tensor of shape (2, E)
            edge_weights: Normalized Gaussian distance weights of shape (E, 1)
            rel_coords: Relative coordinate displacements of shape (E, 2)
        """
        out_dtype = coords.dtype if coords.is_floating_point() else torch.float32
        N = coords.size(0)
        if N == 0:
            return (
                torch.zeros((2, 0), dtype=torch.long, device=coords.device),
                torch.zeros((0, 1), dtype=out_dtype, device=coords.device),
                torch.zeros((0, 2), dtype=out_dtype, device=coords.device),
            )

        k_eff = min(k, max(N - 1, 1)) if k > 0 else 0

        if N == 1 or k_eff == 0:
            # Single patch fallback: self-loop in caller dtype
            edge_index = torch.zeros((2, 1), dtype=torch.long, device=coords.device)
            edge_weights = torch.ones((1, 1), dtype=out_dtype, device=coords.device)
            rel_coords = torch.zeros((1, 2), dtype=out_dtype, device=coords.device)
            return edge_index, edge_weights, rel_coords

        # Compute pairwise squared Euclidean distance in float32 to prevent FP16 overflow
        coords_f32 = coords.to(dtype=torch.float32)
        diff = coords_f32.unsqueeze(1) - coords_f32.unsqueeze(0)  # (N, N, 2)
        dist_sq = torch.sum(diff ** 2, dim=-1)  # (N, N)

        # Avoid selecting self (and cross-slide patches) using finite float32 max mask
        finfo_max = torch.finfo(torch.float32).max
        allowed = ~torch.eye(N, dtype=torch.bool, device=coords.device)
        if slide_ids is not None:
            slide_ids_t = slide_ids.to(device=coords.device).reshape(-1)
            same_slide = slide_ids_t.unsqueeze(1) == slide_ids_t.unsqueeze(0)
            allowed = allowed & same_slide

        dist_sq = dist_sq.masked_fill(~allowed, finfo_max)

        # Top-k nearest intra-slide neighbors
        topk_dist_sq, topk_indices = torch.topk(dist_sq, k=k_eff, dim=-1, largest=False)  # (N, k_eff)
        valid = torch.gather(allowed, 1, topk_indices) & torch.isfinite(topk_dist_sq)

        src_all = torch.arange(N, device=coords.device).unsqueeze(1).expand(-1, k_eff)
        src_valid = src_all[valid]
        tgt_valid = topk_indices[valid]
        dist_sq_valid = topk_dist_sq[valid]

        if src_valid.numel() > 0:
            rel_coords_valid = (coords_f32[tgt_valid] - coords_f32[src_valid]).to(dtype=out_dtype)
            distances_valid = torch.sqrt(dist_sq_valid.unsqueeze(-1) + 1e-8)
            sigma = distances_valid.mean().clamp(min=1e-4)
            edge_weights_valid = torch.exp(-(distances_valid ** 2) / (2.0 * (sigma ** 2) + 1e-8)).to(dtype=out_dtype)
        else:
            rel_coords_valid = torch.zeros((0, 2), dtype=out_dtype, device=coords.device)
            edge_weights_valid = torch.zeros((0, 1), dtype=out_dtype, device=coords.device)

        # Add self-loop for any isolated node (e.g., 1-patch second slide) so no node has 0 edges
        has_neighbor = valid.any(dim=1)
        isolated_nodes = torch.nonzero(~has_neighbor, as_tuple=False).reshape(-1)
        if isolated_nodes.numel() > 0:
            iso_edge_index = torch.stack([isolated_nodes, isolated_nodes], dim=0)
            iso_weights = torch.ones((isolated_nodes.numel(), 1), dtype=out_dtype, device=coords.device)
            iso_rel = torch.zeros((isolated_nodes.numel(), 2), dtype=out_dtype, device=coords.device)

            edge_index = torch.cat([torch.stack([src_valid, tgt_valid], dim=0), iso_edge_index], dim=1)
            edge_weights = torch.cat([edge_weights_valid, iso_weights], dim=0)
            rel_coords = torch.cat([rel_coords_valid, iso_rel], dim=0)
        else:
            edge_index = torch.stack([src_valid, tgt_valid], dim=0)
            edge_weights = edge_weights_valid
            rel_coords = rel_coords_valid

        return edge_index, edge_weights, rel_coords


class SpatialGraphConvLayer(nn.Module):
    """
    Edge-aware spatial graph convolution layer for histological microenvironments.
    Aggregates neighbor features weighted by relative geometric displacement and learned attention.
    """

    def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.1):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim

        self.linear_self = nn.Linear(in_dim, out_dim)
        self.linear_neighbor = nn.Linear(in_dim, out_dim)
        self.edge_encoder = nn.Sequential(
            nn.Linear(2, out_dim),
            nn.GELU(),
            nn.Linear(out_dim, out_dim),
        )

        # GATv2-style attention: nonlinearity before scalar projection
        self.attn_hidden = nn.Linear(out_dim * 2, out_dim)
        self.attn_linear = nn.Linear(out_dim, 1)
        self.norm = nn.LayerNorm(out_dim)
        self.dropout = nn.Dropout(dropout)

        # Residual projection if dimensions change
        self.res_proj = nn.Linear(in_dim, out_dim) if in_dim != out_dim else nn.Identity()

    def _apply_norm_fp32(self, tensor: torch.Tensor) -> torch.Tensor:
        """Apply LayerNorm in float32 to avoid FP16 variance overflow on large coordinates."""
        weight = self.norm.weight.float() if self.norm.weight is not None else None
        bias = self.norm.bias.float() if self.norm.bias is not None else None
        normed = F.layer_norm(
            tensor.float(),
            self.norm.normalized_shape,
            weight,
            bias,
            self.norm.eps,
        )
        return normed.to(dtype=tensor.dtype)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weights: torch.Tensor,
        rel_coords: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            x: Node feature matrix of shape (N, in_dim)
            edge_index: Edge indices of shape (2, E)
            edge_weights: Gaussian distance weights of shape (E, 1)
            rel_coords: Relative coordinates of shape (E, 2)

        Returns:
            Updated node feature matrix of shape (N, out_dim)
        """
        N = x.size(0)
        h_self = self.linear_self(x)

        if edge_index.numel() == 0 or N == 0:
            out = self._apply_norm_fp32(h_self + self.res_proj(x))
            return self.dropout(F.gelu(out))

        src_idx, tgt_idx = edge_index[0], edge_index[1]
        h_neighbor = self.linear_neighbor(x)

        # Encode edge geometry and modulate neighbor messages once with edge_weights
        edge_embed = self.edge_encoder(rel_coords)  # (E, out_dim)
        messages = h_neighbor[tgt_idx] * edge_weights + edge_embed  # (E, out_dim)

        # Compute edge attention scores (W_a @ LeakyReLU(W_h [h_self || messages]))
        cat_features = torch.cat([h_self[src_idx], messages], dim=-1)  # (E, 2 * out_dim)
        alpha = self.attn_linear(
            F.leaky_relu(self.attn_hidden(cat_features), negative_slope=0.2)
        )  # (E, 1)

        # Per-source-node max softmax in FP32 for numerical stability (no double edge_weights)
        max_alpha = torch.full((N, 1), -float('inf'), device=x.device, dtype=alpha.dtype)
        max_alpha.scatter_reduce_(0, src_idx.unsqueeze(-1), alpha.detach(), "amax", include_self=False)
        max_alpha = torch.where(torch.isfinite(max_alpha), max_alpha, torch.zeros_like(max_alpha))

        exp_alpha = torch.exp((alpha - max_alpha[src_idx]).float())  # (E, 1) FP32
        denom = torch.zeros((N, 1), device=x.device, dtype=torch.float32)
        denom.index_add_(0, src_idx, exp_alpha)
        denom = denom.clamp(min=1e-8)

        norm_alpha = (exp_alpha / denom[src_idx]).to(messages.dtype)  # (E, 1)
        weighted_messages = messages * norm_alpha  # (E, out_dim)

        # Aggregate messages into source nodes
        aggregated = torch.zeros((N, self.out_dim), device=x.device, dtype=weighted_messages.dtype)
        aggregated.index_add_(0, src_idx, weighted_messages)

        # Residual + Normalization (FP32-safe LayerNorm)
        out = self._apply_norm_fp32(h_self + aggregated + self.res_proj(x))
        return self.dropout(F.gelu(out))


class PatchGCNRegressor(nn.Module):
    """
    Patch-GCN Architecture for Whole-Slide Histopathology-to-Gene Expression Mapping.
    Constructs spatial k-NN microenvironment graphs and aggregates contextual representations
    before Gated Attention slide pooling and multi-gene continuous prediction.
    """
    
    def __init__(self, 
                 input_dim: int = 2048, 
                 hidden_dim: int = 256, 
                 n_genes: int = 1000, 
                 n_layers: int = 3, 
                 k_neighbors: int = 8, 
                 dropout: float = 0.2,
                 coord_scale: float = 512.0):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.n_genes = n_genes
        self.k_neighbors = k_neighbors
        self.coord_scale = float(coord_scale)
        
        # Initial projection
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout)
        )
        
        # Spatial Graph Convolutional Layers
        self.gnn_layers = nn.ModuleList([
            SpatialGraphConvLayer(hidden_dim, hidden_dim, dropout=dropout)
            for _ in range(n_layers)
        ])
        
        # Gated Attention Pooling Layer (Ilse et al.)
        self.attention_V = nn.Linear(hidden_dim, hidden_dim // 2)
        self.attention_U = nn.Linear(hidden_dim, hidden_dim // 2)
        self.attention_w = nn.Linear(hidden_dim // 2, 1)
        
        # Multi-gene regression head
        self.gene_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, n_genes)
        )
        
    def _forward_single(
        self,
        features: torch.Tensor,
        coords: Optional[torch.Tensor] = None,
        slide_ids: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass for a single bag of patches (N, input_dim)."""
        if features.dim() == 1:
            features = features.unsqueeze(0)
        elif features.dim() == 3:
            features = features.squeeze(0)

        N = features.size(0)

        # Generate spatial coordinates if not explicitly supplied
        if coords is None:
            grid_side = int(math.ceil(math.sqrt(max(1, N))))
            gx = torch.arange(grid_side, device=features.device, dtype=torch.float32).repeat(grid_side)[:N] * self.coord_scale
            gy = torch.arange(grid_side, device=features.device, dtype=torch.float32).repeat_interleave(grid_side)[:N] * self.coord_scale
            coords = torch.stack([gx, gy], dim=-1)
        elif coords.dim() == 3:
            coords = coords.squeeze(0)

        if slide_ids is not None and slide_ids.dim() == 2:
            slide_ids = slide_ids.squeeze(0)

        # 1. Build Spatial k-NN Graph
        edge_index, edge_weights, rel_coords = KNNGraphBuilder.build_knn_graph(
            coords, k=self.k_neighbors, slide_ids=slide_ids
        )
        edge_weights = edge_weights.to(dtype=features.dtype)
        rel_coords = rel_coords.to(dtype=features.dtype)

        # 2. Local Microenvironment Message Passing
        h = self.input_proj(features)
        for gnn in self.gnn_layers:
            h = gnn(h, edge_index, edge_weights, rel_coords)

        # 3. Global Gated Attention Pooling
        a_v = torch.tanh(self.attention_V(h))
        a_u = torch.sigmoid(self.attention_U(h))
        attn_logits = self.attention_w(a_v * a_u)  # (N, 1)
        attn_weights = F.softmax(attn_logits.float(), dim=0).to(dtype=h.dtype)  # (N, 1)

        # Slide representation
        slide_repr = torch.sum(h * attn_weights, dim=0, keepdim=True)  # (1, hidden_dim)

        # 4. Multi-Gene Prediction
        predictions = self.gene_head(slide_repr)  # (1, n_genes)
        return predictions, attn_weights.squeeze(-1), slide_repr

    def forward(
        self,
        features: torch.Tensor,
        coords: Optional[torch.Tensor] = None,
        slide_ids: Optional[torch.Tensor] = None,
        return_attention: bool = False,
        return_slide_repr: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, ...]]:
        """
        Args:
            features: Patch feature tensor of shape (N, input_dim) or (B, N, input_dim)
            coords: Optional patch (x, y) coordinates of shape (N, 2) or (B, N, 2). If None, synthesizes grid coordinates.
            slide_ids: Optional slide identifier tensor of shape (N,) or (B, N) preventing cross-slide edges
            return_attention: Whether to return spatial attention weights
            return_slide_repr: Whether to return aggregated slide-level representation

        Returns:
            Continuous gene expression predictions of shape (B, n_genes), and optional attention/repr
        """
        if features.dim() == 3 and features.size(0) > 1:
            B = features.size(0)
            preds_list, attn_list, repr_list = [], [], []
            for b in range(B):
                c_b = coords[b] if (coords is not None and coords.dim() == 3) else coords
                s_b = slide_ids[b] if (slide_ids is not None and slide_ids.dim() == 2) else slide_ids
                p_b, a_b, r_b = self._forward_single(features[b], coords=c_b, slide_ids=s_b)
                preds_list.append(p_b)
                attn_list.append(a_b)
                repr_list.append(r_b)

            predictions = torch.cat(preds_list, dim=0)
            attn_out = torch.stack(attn_list, dim=0)
            slide_repr = torch.cat(repr_list, dim=0)
        else:
            predictions, attn_out, slide_repr = self._forward_single(
                features, coords=coords, slide_ids=slide_ids
            )

        if return_attention and return_slide_repr:
            return predictions, attn_out, slide_repr
        if return_attention:
            return predictions, attn_out
        if return_slide_repr:
            return predictions, slide_repr
        return predictions


class EdgeAwareSpatialTransformer(nn.Module):
    """
    Edge-Aware Spatial Transformer with Continuous 2D Relative Coordinate Biases.
    Incorporates continuous geometric distance kernels into self-attention logits to model
    long-range tissue microenvironment dependencies; `slide_ids` isolates geometric
    coordinate biases and spatial normalization per slide while permitting cross-slide
    semantic self-attention across a patient's slides.
    """

    def __init__(
        self,
        input_dim: int = 2048,
        d_model: int = 256,
        n_heads: int = 8,
        n_layers: int = 3,
        n_genes: int = 1000,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_genes = n_genes

        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )

        # 2D continuous spatial bias network mapping relative coordinates (dx, dy, dist) -> attention bias
        self.spatial_bias_net = nn.Sequential(
            nn.Linear(3, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, n_heads),
        )

        self.attn_dropout = nn.Dropout(dropout)
        self.out_dropout = nn.Dropout(dropout)

        # Multi-Head Transformer Layers with spatial bias
        self.layers = nn.ModuleList([
            nn.ModuleDict({
                'q_proj': nn.Linear(d_model, d_model),
                'k_proj': nn.Linear(d_model, d_model),
                'v_proj': nn.Linear(d_model, d_model),
                'out_proj': nn.Linear(d_model, d_model),
                'norm1': nn.LayerNorm(d_model),
                'norm2': nn.LayerNorm(d_model),
                'mlp': nn.Sequential(
                    nn.Linear(d_model, d_model * 4),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(d_model * 4, d_model),
                    nn.Dropout(dropout),
                ),
            })
            for _ in range(n_layers)
        ])

        # Learnable slide context token
        self.slide_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)

        # Gene expression head (preserve self.head[-1] for output bias initialization)
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, n_genes),
        )

    def forward(
        self,
        features: torch.Tensor,
        coords: Optional[torch.Tensor] = None,
        slide_ids: Optional[torch.Tensor] = None,
        return_attention: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        Args:
            features: Patch feature tensor of shape (B, N, input_dim) or (N, input_dim)
            coords: Optional patch coordinates tensor of shape (B, N, 2) or (N, 2)
            slide_ids: Optional slide identifier tensor of shape (B, N) or (N,).
                Isolates geometric coordinate biases and coordinate scale per slide while
                permitting cross-slide semantic self-attention across a patient's slides.
                If None, auto-clustered per bag by sorting x coordinates and splitting at
                adjacent gaps >= 80000.0 px (keeps arbitrary continuous single WSIs intact
                while separating legacy +100000 offset multi-slide bags).
            return_attention: Whether to also return last-layer slide_token -> patch attention weights

        Returns:
            Continuous gene expression predictions of shape (B, n_genes),
            and optional attention weights of shape (N,) if B == 1 else (B, N).
        """
        if features.dim() == 1:
            features = features.unsqueeze(0).unsqueeze(0)
        elif features.dim() == 2:
            features = features.unsqueeze(0)

        B, N, _ = features.shape
        h = self.input_proj(features)  # (B, N, d_model)

        # Compute/normalize coords in FP32 to prevent FP16 overflow on Level-0 WSI coordinates
        if coords is None:
            grid_side = int(math.ceil(math.sqrt(max(1, N))))
            gx = torch.arange(grid_side, device=features.device, dtype=torch.float32).repeat(grid_side)[:N] * 512.0
            gy = torch.arange(grid_side, device=features.device, dtype=torch.float32).repeat_interleave(grid_side)[:N] * 512.0
            coords_f32 = torch.stack([gx, gy], dim=-1).unsqueeze(0).expand(B, -1, -1)
        else:
            coords_f32 = coords.to(device=features.device, dtype=torch.float32)
            if coords_f32.dim() == 2:
                coords_f32 = coords_f32.unsqueeze(0).expand(B, -1, -1)
            elif coords_f32.dim() == 3 and coords_f32.size(0) == 1 and B > 1:
                coords_f32 = coords_f32.expand(B, -1, -1)

        # Normalize or auto-infer slide_ids to (B, N)
        if slide_ids is None:
            slide_ids = torch.zeros((B, N), dtype=torch.long, device=features.device)
            if N > 1:
                with torch.no_grad():
                    for b in range(B):
                        x_sorted, order = torch.sort(coords_f32[b, :, 0])
                        gaps = x_sorted[1:] - x_sorted[:-1]
                        if (gaps >= 80000.0).any():
                            breaks = (gaps >= 80000.0).to(dtype=torch.long)
                            sorted_sids = torch.cat(
                                [torch.zeros(1, dtype=torch.long, device=features.device), breaks.cumsum(dim=0)],
                                dim=0,
                            )
                            slide_ids[b, order] = sorted_sids
        else:
            slide_ids = slide_ids.to(device=features.device, dtype=torch.long)
            if slide_ids.dim() == 1:
                slide_ids = slide_ids.unsqueeze(0).expand(B, -1)
            elif slide_ids.dim() == 2 and slide_ids.size(0) == 1 and B > 1:
                slide_ids = slide_ids.expand(B, -1)

        # Compute intra-slide relative coordinate features in FP32 before casting to features.dtype
        same_slide = slide_ids.unsqueeze(-1) == slide_ids.unsqueeze(-2)  # (B, N, N)
        with torch.no_grad():
            diff = coords_f32.unsqueeze(2) - coords_f32.unsqueeze(1)  # (B, N, N, 2)
            dist = torch.sqrt(torch.sum(diff ** 2, dim=-1, keepdim=True) + 1e-8)  # (B, N, N, 1)

            if N == 0:
                scale = dist.new_ones((B, 1, 1, 1))
            elif (slide_ids == slide_ids[:, :1]).all():
                # Fast path: single-slide bags
                scale = dist.mean(dim=(1, 2), keepdim=True).clamp(min=1.0)
            else:
                # Per-slide intra-slide scale so adding another slide leaves each slide's scale invariant
                scale = dist.new_ones((B, N, N, 1))
                for b in range(B):
                    sids_b = slide_ids[b]
                    for sid in torch.unique(sids_b):
                        node_mask = sids_b == sid
                        pair_mask = node_mask.unsqueeze(1) & node_mask.unsqueeze(0)
                        s_val = dist[b][pair_mask].mean().clamp(min=1.0)
                        scale[b][pair_mask] = s_val

            geom_features = torch.cat([diff / scale, dist / scale], dim=-1)  # (B, N, N, 3)
            geom_features = geom_features.masked_fill(~same_slide.unsqueeze(-1), 0.0)
            geom_features = geom_features.to(dtype=features.dtype)

        spatial_bias = self.spatial_bias_net(geom_features)  # (B, N, N, n_heads)
        spatial_bias = spatial_bias.permute(0, 3, 1, 2)  # (B, n_heads, N, N)
        # Zero cross-slide geometric bias only; cross-slide semantic Q*K^T attention remains enabled
        spatial_bias = spatial_bias.masked_fill(~same_slide.unsqueeze(1), 0.0)
        padded_spatial_bias = F.pad(spatial_bias, (1, 0, 1, 0))  # (B, n_heads, N+1, N+1)

        # Prepend slide token
        slide_tok = self.slide_token.expand(B, -1, -1)  # (B, 1, d_model)
        h = torch.cat([slide_tok, h], dim=1)  # (B, N+1, d_model)

        head_dim = self.d_model // self.n_heads
        last_attn_probs = None

        for layer in self.layers:
            norm_h = layer['norm1'](h)

            Q = layer['q_proj'](norm_h).view(B, N + 1, self.n_heads, head_dim).transpose(1, 2)
            K = layer['k_proj'](norm_h).view(B, N + 1, self.n_heads, head_dim).transpose(1, 2)
            V = layer['v_proj'](norm_h).view(B, N + 1, self.n_heads, head_dim).transpose(1, 2)

            attn_scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(head_dim)
            attn_scores = attn_scores + padded_spatial_bias

            attn_probs = F.softmax(attn_scores, dim=-1)
            last_attn_probs = attn_probs
            attn_probs_drop = self.attn_dropout(attn_probs)
            attn_out = torch.matmul(attn_probs_drop, V)
            attn_out = attn_out.transpose(1, 2).contiguous().view(B, N + 1, self.d_model)

            h = h + self.out_dropout(layer['out_proj'](attn_out))
            h = h + layer['mlp'](layer['norm2'](h))

        # Slide representation from slide token
        slide_repr = h[:, 0, :]  # (B, d_model)
        predictions = self.head(slide_repr)

        if return_attention:
            attn_weights = last_attn_probs[:, :, 0, 1:].mean(dim=1)  # (B, N)
            if N > 0:
                attn_f32 = attn_weights.float()
                attn_weights = (attn_f32 / attn_f32.sum(dim=-1, keepdim=True).clamp(min=1e-8)).to(
                    dtype=last_attn_probs.dtype
                )
            if B == 1:
                attn_weights = attn_weights.squeeze(0)  # (N,)
            return predictions, attn_weights
        return predictions
