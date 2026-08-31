"""Adjacency-aware three-layer deep network used by DNCO."""
from __future__ import annotations

import torch
from torch import nn


class GraphConv(nn.Module):
    """Simple mean-aggregation graph convolution without external GNN packages."""
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.self_lin = nn.Linear(in_dim, out_dim)
        self.neigh_lin = nn.Linear(in_dim, out_dim, bias=False)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        if edge_index.numel() == 0:
            return self.self_lin(x)
        src, dst = edge_index
        agg = torch.zeros_like(x)
        agg.index_add_(0, dst, x[src])
        deg = torch.zeros((x.size(0), 1), dtype=x.dtype, device=x.device)
        deg.index_add_(0, dst, torch.ones((dst.numel(), 1), dtype=x.dtype, device=x.device))
        agg = agg / deg.clamp_min(1.0)
        return self.self_lin(x) + self.neigh_lin(agg)


def global_max_pool(x: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
    b = int(batch.max().item()) + 1 if batch.numel() else 0
    if b == 0:
        return x.new_zeros((0, x.size(-1)))
    out = torch.full((b, x.size(-1)), -torch.inf, dtype=x.dtype, device=x.device)
    idx = batch[:, None].expand(-1, x.size(-1))
    out.scatter_reduce_(0, idx, x, reduce="amax", include_self=True)
    return out


class DNCORegressor(nn.Module):
    """Three graph-convolution layers + ReLU + global max pool + linear head."""
    def __init__(self, input_dim: int, hidden_units: int = 128, dropout: float = 0.1):
        super().__init__()
        self.layers = nn.ModuleList([
            GraphConv(input_dim, hidden_units),
            GraphConv(hidden_units, hidden_units),
            GraphConv(hidden_units, hidden_units),
        ])
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_units, 1)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = self.dropout(self.relu(layer(x, edge_index)))
        pooled = global_max_pool(x, batch)
        return self.head(pooled).squeeze(-1)
