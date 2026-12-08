#!/usr/bin/env python3
"""
Mean-Pooled Linear and MLP Control Architectures for Loss-Matched Benchmarking.

Isolates the effect of loss function (HybridMSEPearsonLoss vs MSELoss) and
nonlinearity without spatial attention, graph convolutions, or hierarchical
cross-modal pooling.
"""

from typing import Optional, Sequence, Union

import numpy as np
import torch
import torch.nn as nn


def _pool_bag_mean(
    x: Union[torch.Tensor, Sequence[torch.Tensor]],
    mask: Optional[torch.Tensor] = None,
    target_device: Optional[torch.device] = None,
) -> torch.Tensor:
    """
    Compute masked per-bag mean embeddings from either a Tensor (N, D) / (B, N, D)
    or a sequence of variable-length bag Tensors [(N_i, D), ...].
    """
    if isinstance(x, (list, tuple)):
        if len(x) == 0:
            raise ValueError("Cannot pool an empty sequence of feature bags.")
        pooled = []
        for bag in x:
            t = bag if bag.ndim == 2 else bag.reshape(-1, bag.shape[-1])
            if t.shape[0] == 0:
                raise ValueError("Encountered empty bag inside MeanPool forward pass.")
            if target_device is not None and t.device != target_device:
                t = t.to(target_device)
            pooled.append(t.mean(dim=0))
        return torch.stack(pooled, dim=0)

    if x.ndim == 2:
        if x.shape[0] == 0:
            raise ValueError("Cannot pool an empty 2D bag tensor.")
        if target_device is not None and x.device != target_device:
            x = x.to(target_device)
        return x.mean(dim=0, keepdim=True)

    if x.ndim == 3:
        if x.shape[1] == 0:
            raise ValueError("Cannot pool an empty 3D bag tensor.")
        if target_device is not None and x.device != target_device:
            x = x.to(target_device)
        if mask is not None:
            m = mask.to(device=x.device).bool()
            if m.ndim == 3 and m.shape[-1] == 1:
                m = m.squeeze(-1)
            x_clean = x.masked_fill(~m.unsqueeze(-1), 0.0)
            denom = m.to(dtype=x.dtype).sum(dim=1, keepdim=True).clamp(min=1.0)
            return x_clean.sum(dim=1) / denom
        return x.mean(dim=1)

    raise ValueError(f"Expected 2D/3D tensor or sequence of bags, got shape {getattr(x, 'shape', type(x))}")


class MeanPoolLinearRegressor(nn.Module):
    """Linear hyperplane regressor over mean-pooled bag features."""

    def __init__(self, input_dim: int, output_dim: int):
        super().__init__()
        self.input_dim = int(input_dim)
        self.output_dim = int(output_dim)
        self.head = nn.Linear(self.input_dim, self.output_dim)

    def init_output_bias(self, y_mean: np.ndarray) -> None:
        """Initialize output bias to training target mean."""
        bias_t = torch.tensor(y_mean, dtype=self.head.bias.dtype, device=self.head.bias.device)
        with torch.no_grad():
            self.head.bias.copy_(bias_t)

    def forward(
        self,
        x: Union[torch.Tensor, Sequence[torch.Tensor]],
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        pooled = _pool_bag_mean(x, mask=mask, target_device=self.head.weight.device)
        return self.head(pooled)


class MeanPoolMLPRegressor(nn.Module):
    """Single-hidden-layer MLP over mean-pooled bag features (non-spatial deep control)."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_dim: int = 512,
        dropout: float = 0.25,
    ):
        super().__init__()
        self.input_dim = int(input_dim)
        self.output_dim = int(output_dim)
        self.hidden_dim = int(hidden_dim)
        self.dropout_rate = float(dropout)
        self.net = nn.Sequential(
            nn.Linear(self.input_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.GELU(),
            nn.Dropout(self.dropout_rate),
            nn.Linear(self.hidden_dim, self.output_dim),
        )

    def init_output_bias(self, y_mean: np.ndarray) -> None:
        """Initialize final linear layer bias to training target mean."""
        out_layer = self.net[-1]
        bias_t = torch.tensor(y_mean, dtype=out_layer.bias.dtype, device=out_layer.bias.device)
        with torch.no_grad():
            out_layer.bias.copy_(bias_t)

    def forward(
        self,
        x: Union[torch.Tensor, Sequence[torch.Tensor]],
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        pooled = _pool_bag_mean(x, mask=mask, target_device=self.net[0].weight.device)
        return self.net(pooled)
