#!/usr/bin/env python3
"""
Advanced transformer-based models for histopathology gene expression prediction.

Implements recent architectures inspired by:
- M2OST: Many-to-one regression Transformer with hierarchical multi-scale features
- PathGen: Cross-modal generation approaches
- Parameter-efficient knowledge transfer methods
- Foundation model integration (UNI, etc.)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math
import logging
from typing import List, Dict, Optional, Tuple, Union


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding for transformers (batch_first=True)."""
    
    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 10000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        self.d_model = d_model
        
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        
        pe = torch.zeros(1, max_len, d_model)
        pe[0, :, 0::2] = torch.sin(position * div_term)
        pe[0, :, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Add positional encoding to input (batch_size, seq_len, d_model)."""
        seq_len = x.size(1) if x.dim() >= 2 else x.size(0)
        if seq_len > self.pe.size(1):
            position = torch.arange(seq_len, device=x.device).unsqueeze(1)
            div_term = torch.exp(torch.arange(0, self.d_model, 2, device=x.device) * (-math.log(10000.0) / self.d_model))
            pe = torch.zeros(1, seq_len, self.d_model, device=x.device)
            pe[0, :, 0::2] = torch.sin(position * div_term)
            pe[0, :, 1::2] = torch.cos(position * div_term)
            x = x + pe
        else:
            x = x + self.pe[:, :seq_len, :].to(x.device)
        return self.dropout(x)


class MultiScaleFeatureExtractor(nn.Module):
    """
    Multi-scale feature extraction inspired by M2OST.
    Projects each patch into multiple scale subspaces of a shared common_dim,
    applies cross-scale self-attention across scales per patch, and projects back to output_dim.
    """

    def __init__(self, input_dim: int, hidden_dims: List[int] = [512, 256, 128], num_heads: int = 8):
        super().__init__()
        if not hidden_dims:
            raise ValueError("hidden_dims must be a non-empty list")

        self.input_dim = input_dim
        self.hidden_dims = list(hidden_dims)
        self.num_scales = len(self.hidden_dims)
        self.output_dim = sum(self.hidden_dims)

        # Shared attention dimension >= max(32, max(hidden_dims)), divisible by 8 and num_heads
        base_dim = max(32, max(self.hidden_dims))
        step = math.lcm(8, max(1, num_heads))
        self.common_dim = ((base_dim + step - 1) // step) * step
        self.num_heads = num_heads

        # Multi-scale projections: each scale projects through its hidden_dim bottleneck to common_dim
        self.scale_projections = nn.ModuleList()
        for hidden_dim in self.hidden_dims:
            projection = nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Linear(hidden_dim, self.common_dim),
                nn.LayerNorm(self.common_dim),
            )
            self.scale_projections.append(projection)

        # Cross-scale attention across the S scales per patch
        self.cross_scale_attention = nn.MultiheadAttention(
            embed_dim=self.common_dim,
            num_heads=self.num_heads,
            dropout=0.1,
            batch_first=True,
        )
        self.scale_norm = nn.LayerNorm(self.common_dim)
        self.output_projection = nn.Linear(self.num_scales * self.common_dim, self.output_dim)

    def forward(self, features: torch.Tensor, key_padding_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            features: Input features (batch_size, n_patches, input_dim), (n_patches, input_dim), or (input_dim,)
            key_padding_mask: Optional boolean mask (batch_size, n_patches) where True marks padding

        Returns:
            Multi-scale features (batch_size, n_patches, output_dim) or (n_patches, output_dim)
        """
        is_2d = (features.dim() == 2)
        if features.dim() == 1:
            features = features.unsqueeze(0).unsqueeze(0)
        elif is_2d:
            features = features.unsqueeze(0)

        B, N, _ = features.shape
        if B == 0 or N == 0:
            out = features.new_zeros((B, N, self.output_dim))
            return out.squeeze(0) if is_2d else out

        # Project each scale to common_dim: list of S tensors of shape (B, N, common_dim)
        scale_features = [projection(features) for projection in self.scale_projections]
        raw_concat = torch.cat(scale_features, dim=-1)  # (B, N, S * common_dim)

        # Attend across the S scales independently for each patch
        scale_tokens = torch.stack(scale_features, dim=2).reshape(
            B * N, self.num_scales, self.common_dim
        )
        attended, _ = self.cross_scale_attention(scale_tokens, scale_tokens, scale_tokens)
        attended = self.scale_norm(scale_tokens + attended)
        attended_concat = attended.reshape(B, N, self.num_scales * self.common_dim)

        out = self.output_projection(attended_concat)
        if raw_concat.shape == out.shape:
            out = out + raw_concat

        if key_padding_mask is not None:
            kpm = key_padding_mask.to(device=out.device, dtype=torch.bool)
            if kpm.dim() == 1:
                kpm = kpm.unsqueeze(0)
            out = out.masked_fill(kpm.unsqueeze(-1), 0.0)

        if is_2d:
            out = out.squeeze(0)

        return out


class HierarchicalTransformerBlock(nn.Module):
    """
    Hierarchical transformer block with patch and slide-level attention.
    Inspired by M2OST's many-to-one regression approach.
    """
    
    def __init__(self, d_model: int, n_heads: int = 8, d_ff: int = 2048, dropout: float = 0.1):
        super().__init__()
        
        # Ensure n_heads divides d_model
        if d_model % n_heads != 0:
            for h in [8, 4, 2, 1]:
                if d_model % h == 0:
                    n_heads = h
                    break
                    
        # Patch-level attention
        self.patch_attention = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True
        )
        
        # Slide-level attention (global context)
        self.slide_attention = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True
        )
        
        # Feed-forward networks
        self.ff1 = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model)
        )
        
        self.ff2 = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model)
        )
        
        # Layer normalization
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.norm4 = nn.LayerNorm(d_model)
        
        self.dropout = nn.Dropout(dropout)
    
    def forward(
        self,
        x: torch.Tensor,
        slide_context: Optional[torch.Tensor] = None,
        key_padding_mask: Optional[torch.Tensor] = None,
        return_context: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Optional[torch.Tensor]]]:
        """
        Args:
            x: Patch features (batch_size, n_patches, d_model)
            slide_context: Optional slide-level context (batch_size, 1, d_model)
            key_padding_mask: Optional boolean mask (batch_size, n_patches) where True marks padding
            return_context: Whether to return (x, slide_context) tuple for layer-to-layer propagation

        Returns:
            Enhanced features (batch_size, n_patches, d_model), or (x, slide_context) if return_context=True
        """
        # Patch-level self-attention
        attn_out, _ = self.patch_attention(x, x, x, key_padding_mask=key_padding_mask)
        x = self.norm1(x + self.dropout(attn_out))

        # Feed-forward
        ff_out = self.ff1(x)
        x = self.norm2(x + self.dropout(ff_out))

        # Slide-level attention if context provided: slide_context queries patch tokens x
        if slide_context is not None:
            if slide_context.dim() == 2:
                slide_context = slide_context.unsqueeze(1)
            if slide_context.size(0) != x.size(0):
                slide_context = slide_context.expand(x.size(0), -1, -1)

            ctx_out, _ = self.slide_attention(
                slide_context, x, x, key_padding_mask=key_padding_mask
            )
            slide_context = self.norm3(slide_context + self.dropout(ctx_out))

            # Condition patches on updated global slide context
            x = self.norm4(x + self.dropout(self.ff2(x + slide_context)))

        if return_context:
            return x, slide_context
        return x


def _pack_bag_list(
    features_list: Union[List[torch.Tensor], torch.Tensor],
    device: torch.device,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], List[int]]:
    """Pack a list of variable-length (N_i, D) bags into a padded (B, max_N, D) tensor and key_padding_mask."""
    if torch.is_tensor(features_list):
        if features_list.dim() == 1:
            t = features_list.unsqueeze(0).unsqueeze(0).to(device)
            return t, None, [1]
        elif features_list.dim() == 2:
            t = features_list.unsqueeze(1).to(device)
            return t, None, [1] * t.size(0)
        elif features_list.dim() == 3:
            t = features_list.to(device)
            return t, None, [t.size(1)] * t.size(0)

    bags = []
    lengths = []
    for f in features_list:
        f_t = f.to(device)
        if f_t.dim() == 1:
            f_t = f_t.unsqueeze(0)
        elif f_t.dim() == 3:
            f_t = f_t.squeeze(0)
        bags.append(f_t)
        lengths.append(f_t.size(0))

    max_n = max(lengths)
    feat_dim = bags[0].size(-1)
    if all(n == max_n for n in lengths):
        return torch.stack(bags, dim=0), None, lengths

    padded = bags[0].new_zeros((len(bags), max_n, feat_dim))
    mask = torch.ones((len(bags), max_n), dtype=torch.bool, device=device)
    for i, (bag, n) in enumerate(zip(bags, lengths)):
        padded[i, :n] = bag
        mask[i, :n] = False
    return padded, mask, lengths


class M2OSTRegressor(nn.Module):
    """
    Many-to-One Spatial Transformer (M2OST) for gene expression prediction.
    
    Based on "M2OST: Many-to-one Regression for Predicting Spatial 
    Transcriptomics from Digital Pathology Images" (arXiv:2409.15092)
    """
    
    def __init__(self, 
                 input_dim: int = 512,
                 d_model: int = 256,
                 n_heads: int = 8,
                 n_layers: int = 6,
                 n_genes: int = 1000,
                 dropout: float = 0.1):
        super().__init__()
        
        self.input_dim = input_dim
        self.d_model = d_model
        self.n_genes = n_genes
        
        self.input_norm = nn.LayerNorm(input_dim)
        
        # Multi-scale feature extraction
        dim1 = d_model // 2
        dim2 = d_model // 4
        dim3 = d_model // 4
        # Ensure total is divisible by 8
        total = dim1 + dim2 + dim3
        if total % 8 != 0:
            dim1 += 8 - (total % 8)
        
        self.multi_scale_extractor = MultiScaleFeatureExtractor(
            input_dim=input_dim,
            hidden_dims=[dim1, dim2, dim3],
            num_heads=n_heads
        )
        
        # Project to model dimension
        self.input_projection = nn.Linear(self.multi_scale_extractor.output_dim, d_model)
        self.proj_norm = nn.LayerNorm(d_model)
        
        # Positional encoding
        self.pos_encoding = PositionalEncoding(d_model, dropout)
        
        # Hierarchical transformer layers
        self.transformer_layers = nn.ModuleList([
            HierarchicalTransformerBlock(d_model, n_heads, d_model * 4, dropout)
            for _ in range(n_layers)
        ])
        
        # Slide-level context encoder
        self.slide_context = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        
        # Many-to-one aggregation
        self.aggregation_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.aggregation_norm = nn.LayerNorm(d_model)
        
        # Gene expression decoder + linear residual skip
        self.gene_decoder = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, n_genes)
        )
        self.residual_proj = nn.Linear(d_model, n_genes)
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize model weights."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
            elif isinstance(module, nn.LayerNorm):
                nn.init.constant_(module.bias, 0)
                nn.init.constant_(module.weight, 1.0)
        nn.init.normal_(self.slide_context, std=0.02)
    
    def forward(self, features_list: Union[List[torch.Tensor], torch.Tensor]) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """
        Forward pass for M2OST model.
        
        Args:
            features_list: List of feature tensors (n_patches_i, input_dim) or Tensor
        
        Returns:
            predictions: Gene expression predictions (batch_size, n_genes)
            attention_weights: List of attention weights for interpretability
        """
        device = next(self.parameters()).device
        padded, key_padding_mask, lengths = _pack_bag_list(features_list, device)
        B = padded.size(0)
        
        normed = self.input_norm(padded)
        if self.training and torch.is_grad_enabled() and B > 8:
            from torch.utils.checkpoint import checkpoint as _ckpt
            multi_scale_feat = _ckpt(
                self.multi_scale_extractor, normed, key_padding_mask, use_reentrant=False
            )
            x = self.proj_norm(self.input_projection(multi_scale_feat))
            slide_context = self.slide_context.to(device).expand(B, -1, -1)
            for layer in self.transformer_layers:
                x, slide_context = _ckpt(
                    layer, x, slide_context, key_padding_mask, True, use_reentrant=False
                )
        else:
            multi_scale_feat = self.multi_scale_extractor(normed, key_padding_mask=key_padding_mask)
            x = self.proj_norm(self.input_projection(multi_scale_feat))
            slide_context = self.slide_context.to(device).expand(B, -1, -1)
            for layer in self.transformer_layers:
                x, slide_context = layer(
                    x, slide_context, key_padding_mask=key_padding_mask, return_context=True
                )
        
        aggregated, attn_weights = self.aggregation_attn(
            slide_context, x, x, key_padding_mask=key_padding_mask
        )
        batch_features = self.aggregation_norm(aggregated + slide_context).squeeze(1)
        predictions = self.gene_decoder(batch_features) + self.residual_proj(batch_features)
        
        all_attention_weights = [
            attn_weights[i, 0, :lengths[i]]
            for i in range(B)
        ]
        return predictions, all_attention_weights


class CrossModalTransformer(nn.Module):
    """
    Cross-modal transformer inspired by PathGen for histopathology-genomics integration.
    
    Implements cross-modal attention between image features and genomic priors.
    """
    
    def __init__(self,
                 image_dim: int = 512,
                 genomic_dim: int = 1000,
                 d_model: int = 256,
                 n_heads: int = 8,
                 n_layers: int = 4,
                 dropout: float = 0.1):
        super().__init__()
        
        self.image_dim = image_dim
        self.genomic_dim = genomic_dim
        self.d_model = d_model
        
        if d_model % n_heads != 0:
            for h in [8, 4, 2, 1]:
                if d_model % h == 0:
                    n_heads = h
                    break
        
        # Modal projections
        self.image_norm = nn.LayerNorm(image_dim)
        self.image_projection = nn.Linear(image_dim, d_model)
        self.img_proj_norm = nn.LayerNorm(d_model)
        self.genomic_projection = nn.Linear(genomic_dim, d_model)
        self.dropout = nn.Dropout(dropout)
        
        # Cross-modal attention layers + FFN blocks
        self.cross_modal_layers = nn.ModuleList([
            nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
            for _ in range(n_layers)
        ])
        self.norms = nn.ModuleList([
            nn.LayerNorm(d_model) for _ in range(n_layers)
        ])
        self.ffns = nn.ModuleList([
            nn.Sequential(
                nn.Linear(d_model, d_model * 4),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model * 4, d_model),
                nn.Dropout(dropout),
            )
            for _ in range(n_layers)
        ])
        self.ffn_norms = nn.ModuleList([
            nn.LayerNorm(d_model) for _ in range(n_layers)
        ])
        
        # Visual attention pooling summary for residual pathway
        self.visual_attn = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, max(32, d_model // 2)),
            nn.Tanh(),
            nn.Linear(max(32, d_model // 2), 1),
        )
        self.out_norm = nn.LayerNorm(d_model)
        
        # Output projections
        self.output_projection = nn.Linear(d_model, genomic_dim)
        self.residual_proj = nn.Linear(d_model, genomic_dim)
        # Learnable default query token in d_model space for pure visual inference
        self.default_query = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)

    def forward(self,
                image_features: Union[torch.Tensor, List[torch.Tensor]],
                genomic_prior: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            image_features: Image features (B, N_patches, image_dim), (B, image_dim), or List[(N_i, image_dim)]
            genomic_prior: Optional Genomic prior knowledge (batch_size, genomic_dim)

        Returns:
            Enhanced genomic predictions (batch_size, genomic_dim)
        """
        device = next(self.parameters()).device
        key_padding_mask = None

        if isinstance(image_features, (list, tuple)):
            image_features, key_padding_mask, _ = _pack_bag_list(image_features, device)
        else:
            image_features = image_features.to(device)
            if image_features.dim() == 1:
                image_features = image_features.unsqueeze(0).unsqueeze(0)
            elif image_features.dim() == 2:
                # Treat 2D (B, image_dim) as a batch of B slides with 1 visual token each
                image_features = image_features.unsqueeze(1)

        B = image_features.size(0)
        img_proj = self.dropout(
            F.gelu(self.img_proj_norm(self.image_projection(self.image_norm(image_features))))
        )

        if genomic_prior is None:
            gen_proj = self.default_query.expand(B, -1, -1)
        else:
            genomic_prior = genomic_prior.to(device)
            if genomic_prior.dim() == 1:
                genomic_prior = genomic_prior.unsqueeze(0)
            if genomic_prior.size(0) == 1 and B > 1:
                genomic_prior = genomic_prior.expand(B, -1)
            gen_proj = self.genomic_projection(genomic_prior.unsqueeze(1))

        # Cross-modal attention + FFN
        enhanced_genomic = gen_proj
        for cross_attn, norm, ffn, ffn_norm in zip(
            self.cross_modal_layers, self.norms, self.ffns, self.ffn_norms
        ):
            attn_out, _ = cross_attn(
                enhanced_genomic, img_proj, img_proj,
                key_padding_mask=key_padding_mask
            )
            enhanced_genomic = norm(enhanced_genomic + self.dropout(attn_out))
            enhanced_genomic = ffn_norm(enhanced_genomic + ffn(enhanced_genomic))

        # Attention-pooled visual summary residual
        v_logits = self.visual_attn(img_proj)  # (B, N, 1)
        if key_padding_mask is not None:
            v_logits = v_logits.masked_fill(
                key_padding_mask.unsqueeze(-1), torch.finfo(v_logits.dtype).min
            )
        v_weights = F.softmax(v_logits, dim=1)
        visual_summary = torch.sum(img_proj * v_weights, dim=1)  # (B, d_model)

        fused = self.out_norm(enhanced_genomic.squeeze(1) + visual_summary)
        predictions = self.output_projection(fused) + self.residual_proj(fused)
        return predictions


class FoundationModelAdapter(nn.Module):
    """
    Adapter for foundation models (UNI, Phikon, ResNet-50, etc.) with parameter-efficient fine-tuning.
    
    Supports both 2D slide-level features (B, D) and 3D patch bags (B, N_patches, D) or List[(N_i, D)]
    with gated attention patch pooling and a residual linear projection alongside gene_head.
    """
    
    def __init__(self,
                 foundation_dim: int = 1024,
                 n_genes: int = 1000,
                 adapter_rank: int = 32,
                 dropout: float = 0.1):
        super().__init__()
        
        self.foundation_dim = foundation_dim
        self.n_genes = n_genes
        self.adapter_rank = adapter_rank
        
        # LoRA-style adaptation
        self.adapter_down = nn.Linear(foundation_dim, adapter_rank, bias=False)
        self.adapter_up = nn.Linear(adapter_rank, foundation_dim, bias=False)
        self.adapter_scale = nn.Parameter(torch.ones(1) * 0.1)
        
        # Gated attention patch pooling for 3D patch bags
        self.patch_attention = nn.Sequential(
            nn.LayerNorm(foundation_dim),
            nn.Linear(foundation_dim, 128),
            nn.Tanh(),
            nn.Linear(128, 1)
        )
        self.patch_gate = nn.Sequential(
            nn.LayerNorm(foundation_dim),
            nn.Linear(foundation_dim, foundation_dim),
            nn.Sigmoid()
        )
        
        # Gene expression head
        self.gene_head = nn.Sequential(
            nn.LayerNorm(foundation_dim),
            nn.Linear(foundation_dim, foundation_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(foundation_dim // 2, n_genes)
        )
        
        # Direct residual linear projection alongside gene_head
        self.residual_norm = nn.LayerNorm(foundation_dim)
        self.residual_proj = nn.Linear(foundation_dim, n_genes)
        
        # Initialize adapter weights
        nn.init.xavier_uniform_(self.adapter_down.weight)
        nn.init.zeros_(self.adapter_up.weight)
    
    def forward(
        self,
        foundation_features: Union[torch.Tensor, List[torch.Tensor]],
        return_attention: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Optional[Union[torch.Tensor, List[torch.Tensor]]]]]:
        """
        Args:
            foundation_features: Features from foundation model:
                (batch_size, foundation_dim),
                (batch_size, n_patches, foundation_dim), or
                List[(n_patches_i, foundation_dim)]
            return_attention: Whether to also return patch attention weights
        
        Returns:
            predictions: Gene expression predictions (batch_size, n_genes)
            or (predictions, attention_weights) if return_attention=True
        """
        device = next(self.parameters()).device
        attn_weights: Optional[Union[torch.Tensor, List[torch.Tensor]]] = None
        
        if isinstance(foundation_features, (list, tuple)):
            padded, key_padding_mask, lengths = _pack_bag_list(foundation_features, device)
            adapter_out = self.adapter_up(self.adapter_down(padded))
            adapted_tokens = padded + self.adapter_scale * adapter_out
            scores = self.patch_attention(adapted_tokens)  # (B, max_N, 1)
            if key_padding_mask is not None:
                scores = scores.masked_fill(
                    key_padding_mask.unsqueeze(-1), torch.finfo(scores.dtype).min
                )
            weights = F.softmax(scores, dim=1)  # (B, max_N, 1)
            gate = self.patch_gate(adapted_tokens)  # (B, max_N, D)
            slide_repr = torch.sum(adapted_tokens * gate * weights, dim=1)  # (B, D)
            attn_weights = [weights[i, :lengths[i], 0] for i in range(padded.size(0))]
        else:
            foundation_features = foundation_features.to(device)
            if foundation_features.dim() == 1:
                foundation_features = foundation_features.unsqueeze(0)
            
            adapter_out = self.adapter_up(self.adapter_down(foundation_features))
            adapted_features = foundation_features + self.adapter_scale * adapter_out
            
            if adapted_features.dim() == 3:
                scores = self.patch_attention(adapted_features)  # (B, N_patches, 1)
                weights = F.softmax(scores, dim=1)  # (B, N_patches, 1)
                gate = self.patch_gate(adapted_features)  # (B, N_patches, D)
                slide_repr = torch.sum(adapted_features * gate * weights, dim=1)  # (B, D)
                attn_weights = weights.squeeze(-1)  # (B, N_patches)
            else:
                slide_repr = adapted_features
                attn_weights = None
        
        predictions = self.gene_head(slide_repr) + self.residual_proj(self.residual_norm(slide_repr))
        if return_attention:
            return predictions, attn_weights
        return predictions


class HybridTransformerMIL(nn.Module):
    """
    Hybrid model combining multiple transformer approaches:
    - M2OST-style hierarchical attention
    - Cross-modal integration
    - Foundation model adaptation
    """
    
    def __init__(self,
                 input_dim: int = 512,
                 d_model: int = 256,
                 n_genes: int = 1000,
                 use_cross_modal: bool = True,
                 use_foundation_adapter: bool = False,
                 foundation_dim: int = 1024):
        super().__init__()
        
        self.use_cross_modal = use_cross_modal
        self.use_foundation_adapter = use_foundation_adapter
        
        # Core M2OST model
        self.m2ost = M2OSTRegressor(
            input_dim=input_dim,
            d_model=d_model,
            n_genes=n_genes
        )
        
        # Optional cross-modal component
        if use_cross_modal:
            self.cross_modal = CrossModalTransformer(
                image_dim=input_dim,
                genomic_dim=n_genes,
                d_model=d_model
            )
        
        # Optional foundation model adapter
        if use_foundation_adapter:
            self.foundation_adapter = FoundationModelAdapter(
                foundation_dim=foundation_dim,
                n_genes=n_genes
            )
        
        # Fusion layer
        fusion_input_dim = n_genes
        if use_cross_modal:
            fusion_input_dim += n_genes
        if use_foundation_adapter:
            fusion_input_dim += n_genes
        
        self.fusion = nn.Sequential(
            nn.Linear(fusion_input_dim, n_genes * 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(n_genes * 2, n_genes)
        )
    
    def forward(self, 
                features_list: Union[List[torch.Tensor], torch.Tensor],
                genomic_prior: Optional[torch.Tensor] = None,
                foundation_features: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """
        Forward pass through hybrid model.
        
        Args:
            features_list: List of patch features or feature Tensor
            genomic_prior: Optional genomic prior knowledge
            foundation_features: Optional foundation model features
        
        Returns:
            Dictionary with predictions and intermediate outputs
        """
        device = next(self.parameters()).device
        if torch.is_tensor(features_list):
            if features_list.dim() == 1:
                features_list = [features_list.unsqueeze(0).to(device)]
            elif features_list.dim() == 2:
                features_list = [features_list[i:i+1].to(device) for i in range(features_list.size(0))]
            elif features_list.dim() == 3:
                features_list = [features_list[i].to(device) for i in range(features_list.size(0))]
        else:
            features_list = [f.to(device) for f in features_list]
            
        if genomic_prior is not None:
            genomic_prior = genomic_prior.to(device)
        if foundation_features is not None:
            foundation_features = foundation_features.to(device)
            
        # Core M2OST predictions
        m2ost_pred, attention_weights = self.m2ost(features_list)
        predictions_list = [m2ost_pred]
        
        # Cross-modal enhancement
        if self.use_cross_modal and genomic_prior is not None:
            batch_features = []
            for i, features in enumerate(features_list):
                if i < len(attention_weights) and attention_weights[i] is not None:
                    attn = attention_weights[i]
                    if attn.dim() == 1:
                        attn = attn.unsqueeze(-1)
                    feat = features if features.dim() == 2 else features.unsqueeze(0)
                    if feat.size(0) == attn.size(0):
                        weighted_features = feat * attn
                    else:
                        weighted_features = feat
                    batch_features.append(weighted_features.mean(0, keepdim=True))
                else:
                    feat = features if features.dim() == 2 else features.unsqueeze(0)
                    batch_features.append(feat.mean(0, keepdim=True))
            
            stacked_features = torch.stack(batch_features, dim=0)
            cross_modal_pred = self.cross_modal(stacked_features, genomic_prior)
            predictions_list.append(cross_modal_pred)
        
        # Foundation model predictions
        if self.use_foundation_adapter and foundation_features is not None:
            foundation_pred = self.foundation_adapter(foundation_features)
            predictions_list.append(foundation_pred)
        
        # Fuse predictions
        if len(predictions_list) > 1:
            fused_input = torch.cat(predictions_list, dim=-1)
            final_pred = self.fusion(fused_input)
        else:
            final_pred = predictions_list[0]
        
        return {
            'predictions': final_pred,
            'attention_weights': attention_weights,
            'm2ost_predictions': m2ost_pred,
            'cross_modal_predictions': predictions_list[1] if len(predictions_list) > 1 else None,
            'foundation_predictions': predictions_list[-1] if self.use_foundation_adapter and len(predictions_list) > 2 else None
        }


def create_transformer_suite(n_genes: int = 5000) -> Dict[str, nn.Module]:
    """Create suite of transformer models for benchmarking."""
    return {
        # Foundation adapter model - works well with real data
        'foundation_adapter': FoundationModelAdapter(foundation_dim=512, n_genes=n_genes),
        # M2OST transformer for multi-scale features
        'm2ost': M2OSTRegressor(input_dim=512, d_model=256, n_genes=n_genes),
        # Larger M2OST for complex patterns
        'm2ost_large': M2OSTRegressor(input_dim=512, d_model=512, n_genes=n_genes, n_layers=8),
        # Cross-modal transformer
        'cross_modal': CrossModalTransformer(image_dim=512, genomic_dim=n_genes),
        # Hybrid model with multi-instance learning
        'hybrid': HybridTransformerMIL(input_dim=512, d_model=256, n_genes=n_genes, use_cross_modal=True),
        # Full hybrid model with all features
        'hybrid_full': HybridTransformerMIL(
            input_dim=512, 
            d_model=256, 
            n_genes=n_genes, 
            use_cross_modal=True,
            use_foundation_adapter=True
        )
    }