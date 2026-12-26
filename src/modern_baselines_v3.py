"""[RESEARCH UPGRADE · Phase 4] Adapted modern baselines and HGN representation wrappers.

Clearly labelled as adapted baselines (not exact reproductions of published papers):
1. MotionTransformerAdapted: landmark coordinates + first-order temporal differences (252-D)
   with pre-norm Transformer encoder and attention pooling.
2. SkeletonGCNAdapted: spatial-temporal graph convolution over the documented 21-node
   MediaPipe hand-landmark skeleton graph (applied per hand, 2 hands = 42 nodes).
3. HGNWrappedModel: pairs any raw-input baseline (TemporalCNN, BiLSTM, BiGRU, Transformer)
   with HandGeometryNormalisationV3 (266-D) to separate representation vs. architecture.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .inference import HAND_EDGES
from .proposed_model import AttentionPooling
from .proposed_model_v3 import HandGeometryNormalisationV3


def build_hand_adjacency(num_nodes: int = 21) -> torch.Tensor:
    """Symmetric normalised adjacency D^{-1/2} (A + I) D^{-1/2} for 21 MediaPipe hand landmarks."""
    A = np.eye(num_nodes, dtype=np.float32)
    for u, v in HAND_EDGES:
        A[u, v] = 1.0
        A[v, u] = 1.0
    deg = A.sum(axis=1)
    d_inv_sqrt = np.power(deg, -0.5)
    D = np.diag(d_inv_sqrt)
    return torch.from_numpy((D @ A @ D).astype(np.float32))


class SpatialGraphConv(nn.Module):
    """Simple spatial graph convolution: X' = norm_adj @ X @ W."""

    def __init__(self, in_channels: int, out_channels: int, adj: torch.Tensor):
        super().__init__()
        self.register_buffer("adj", adj)
        self.proj = nn.Linear(in_channels, out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B*T*2, 21, C]
        agg = torch.matmul(self.adj, x)
        return self.proj(agg)


class SkeletonGCNAdapted(nn.Module):
    """Adapted ST-GCN-style baseline over 2x21 MediaPipe hand skeleton graph."""

    def __init__(self, input_dim: int = 126, num_classes: int = 67, hidden: int = 128, dropout: float = 0.2, **_):
        super().__init__()
        adj = build_hand_adjacency(21)
        c_mid = hidden // 2
        self.gcn1 = SpatialGraphConv(3, c_mid, adj)
        self.bn1 = nn.BatchNorm1d(c_mid * 2)
        self.gcn2 = SpatialGraphConv(c_mid, c_mid, adj)
        self.tconv = nn.Sequential(
            nn.Conv1d(c_mid * 2, hidden, kernel_size=5, padding=2),
            nn.BatchNorm1d(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(hidden, hidden, kernel_size=3, padding=1),
            nn.BatchNorm1d(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.act = nn.GELU()
        self.head = nn.Linear(hidden, num_classes)
        self.register_buffer("temperature", torch.ones(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        g = x.view(B * T * 2, 21, 3)
        g = self.act(self.gcn1(g))
        g = self.act(self.gcn2(g))
        # Pool across 21 joints per hand -> [B, T, 2*c_mid]
        hand_feat = g.mean(dim=1).view(B, T, -1).transpose(1, 2)  # [B, 2*c_mid, T]
        hand_feat = self.bn1(hand_feat)
        h = self.tconv(hand_feat).mean(dim=2)
        return self.head(h) / self.temperature


class MotionTransformerAdapted(nn.Module):
    """Adapted Motion-Aware Transformer using coordinates + first-order temporal differences (252-D)."""

    def __init__(self, input_dim: int = 126, num_classes: int = 67, hidden: int = 128, dropout: float = 0.2,
                 sequence_length: int = 60, heads: int = 4, **_):
        super().__init__()
        self.proj = nn.Linear(input_dim * 2, hidden)
        self.position = nn.Parameter(torch.zeros(1, sequence_length, hidden))
        nn.init.normal_(self.position, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=hidden, nhead=heads, dim_feedforward=hidden * 2,
            dropout=dropout, batch_first=True, activation="gelu", norm_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=2, enable_nested_tensor=False)
        self.pool = AttentionPooling(hidden)
        self.head = nn.Sequential(nn.LayerNorm(hidden), nn.Dropout(dropout), nn.Linear(hidden, num_classes))
        self.register_buffer("temperature", torch.ones(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dx = torch.zeros_like(x)
        dx[:, 1:] = x[:, 1:] - x[:, :-1]
        feat = torch.cat([x, dx], dim=-1)  # [B, T, 252]
        h = self.proj(feat) + self.position[:, : x.size(1)]
        h = self.encoder(h)
        z, _ = self.pool(h)
        return self.head(z) / self.temperature


class HGNWrappedModel(nn.Module):
    """Wraps any raw-input baseline with HandGeometryNormalisationV3 (266-D) for Rep vs. Arch tests."""

    def __init__(self, inner_model: nn.Module, scaler_mean, scaler_scale, hgn_mode: str = "hgn5"):
        super().__init__()
        self.hgn = HandGeometryNormalisationV3(scaler_mean, scaler_scale, mode=hgn_mode)
        self.inner = inner_model
        self.register_buffer("temperature", torch.ones(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.inner(self.hgn(x)) / self.temperature
