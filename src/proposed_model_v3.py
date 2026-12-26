"""[RESEARCH UPGRADE · Phase 3] Modular MATSNetV3 with feature-level HGN-0..HGN-5 and decoupled architectural switches.

Preserves `src/proposed_model.py` and all v2.0 checkpoints untouched.
"""
from __future__ import annotations

import torch
from torch import nn

from .proposed_model import AttentionPooling, MultiScaleResidualBlock, PlainConvBlock

WRIST, MIDDLE_MCP = 0, 9

HGN_DIMS = {
    "hgn0": 126,  # Raw standardised 126-D landmarks
    "hgn1": 126,  # Wrist-centred coordinates only (2 * 63)
    "hgn2": 126,  # Wrist-centred + palm-scale normalised (2 * 63)
    "hgn3": 132,  # hgn2 + wrist trajectory (2 * (63 + 3))
    "hgn4": 264,  # hgn3 + frame-to-frame velocity (2 * (66 + 66))
    "hgn5": 266,  # hgn4 + hand-presence mask (2 * (132 + 1)) — identical to v2.0 HGN
}


class HandGeometryNormalisationV3(nn.Module):
    """Feature-level ablation module supporting HGN-0 through HGN-5."""

    def __init__(self, scaler_mean, scaler_scale, mode: str = "hgn5", eps: float = 1e-6):
        super().__init__()
        if mode not in HGN_DIMS:
            raise ValueError(f"Unknown HGN mode '{mode}'. Choose from {list(HGN_DIMS)}")
        self.mode = mode
        self.out_features = HGN_DIMS[mode]
        self.register_buffer("mean", torch.as_tensor(scaler_mean, dtype=torch.float32))
        self.register_buffer("scale", torch.as_tensor(scaler_scale, dtype=torch.float32))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.mode == "hgn0":
            return x  # [B, T, 126] raw standardised

        raw = x * self.scale + self.mean
        B, T, _ = raw.shape
        hands = raw.view(B, T, 2, 21, 3)
        present = (hands.abs().sum(dim=(-1, -2)) > 1e-4).float()  # [B, T, 2]
        mask = present[..., None]                                 # [B, T, 2, 1]
        wrist = hands[..., WRIST, :]                              # [B, T, 2, 3]
        shape = hands - wrist.unsqueeze(-2)                       # wrist-centred [B, T, 2, 21, 3]

        if self.mode == "hgn1":
            return (shape.flatten(-2) * mask).flatten(2)          # [B, T, 126]

        size = shape[..., MIDDLE_MCP, :2].norm(dim=-1)            # [B, T, 2]
        n = present.sum(1).clamp(min=1)                           # [B, 2]
        hand_size = ((size * present).sum(1) / n).clamp(min=1e-3) # [B, 2]
        shape_norm = (shape / hand_size[:, None, :, None, None]).flatten(-2) * mask  # [B, T, 2, 63]

        if self.mode == "hgn2":
            return shape_norm.flatten(2)                          # [B, T, 126]

        centre = (wrist * mask).sum(1) / n[..., None]             # [B, 2, 3]
        traj = ((wrist - centre[:, None]) / hand_size[:, None, :, None]) * mask  # [B, T, 2, 3]
        feats = torch.cat([shape_norm, traj], dim=-1)             # [B, T, 2, 66]

        if self.mode == "hgn3":
            return feats.flatten(2)                               # [B, T, 132]

        vel = torch.zeros_like(feats)
        both = mask[:, 1:] * mask[:, :-1]
        vel[:, 1:] = (feats[:, 1:] - feats[:, :-1]) * both        # [B, T, 2, 66]

        if self.mode == "hgn4":
            return torch.cat([feats, vel], dim=-1).flatten(2)     # [B, T, 264]

        # hgn5: full HGN with presence mask
        return torch.cat([feats, vel, mask], dim=-1).flatten(2)   # [B, T, 266]


class MATSNetV3(nn.Module):
    """Modular MATS-Net supporting HGN-0..HGN-5 and decoupled architectural ablations."""

    def __init__(
        self,
        num_classes: int,
        scaler_mean,
        scaler_scale,
        input_dim: int = 126,
        sequence_length: int = 60,
        hidden: int = 128,
        dropout: float = 0.2,
        heads: int = 4,
        num_blocks: int = 2,
        hgn_mode: str = "hgn5",
        conv_block: str = "msr",       # "msr" | "plain_conv" | "none"
        use_transformer: bool = True,
        pool_type: str = "attention",  # "attention" | "mean"
    ):
        super().__init__()
        self.hgn_mode = hgn_mode
        self.conv_block = conv_block
        self.use_transformer = use_transformer
        self.pool_type = pool_type

        self.hgn = HandGeometryNormalisationV3(scaler_mean, scaler_scale, mode=hgn_mode)
        in_dim = self.hgn.out_features
        self.stem = nn.Sequential(nn.Conv1d(in_dim, hidden, 1), nn.BatchNorm1d(hidden), nn.GELU())

        if conv_block == "msr":
            self.blocks = nn.Sequential(*[MultiScaleResidualBlock(hidden, dropout=dropout) for _ in range(num_blocks)])
        elif conv_block == "plain_conv":
            self.blocks = nn.Sequential(*[PlainConvBlock(hidden, dropout=dropout) for _ in range(num_blocks)])
        elif conv_block == "none":
            self.blocks = nn.Identity()
        else:
            raise ValueError(f"Unknown conv_block '{conv_block}'")

        if use_transformer:
            self.position = nn.Parameter(torch.zeros(1, sequence_length, hidden))
            nn.init.normal_(self.position, std=0.02)
            self.encoder = nn.TransformerEncoderLayer(
                hidden, heads, hidden * 2, dropout, batch_first=True, activation="gelu", norm_first=True
            )

        if pool_type == "attention":
            self.pool = AttentionPooling(hidden)
        elif pool_type != "mean":
            raise ValueError(f"Unknown pool_type '{pool_type}'")

        self.head = nn.Sequential(nn.LayerNorm(hidden), nn.Dropout(dropout), nn.Linear(hidden, num_classes))
        self.register_buffer("temperature", torch.ones(1))

    def forward(self, x: torch.Tensor, return_attention: bool = False):
        f = self.hgn(x)
        h = self.blocks(self.stem(f.transpose(1, 2))).transpose(1, 2)
        if self.use_transformer:
            h = self.encoder(h + self.position[:, : h.size(1)])
        if self.pool_type == "attention":
            z, w = self.pool(h)
        else:
            z = h.mean(dim=1)
            w = torch.full(h.shape[:2], 1.0 / h.size(1), device=h.device)
        logits = self.head(z) / self.temperature
        return (logits, w) if return_attention else logits
