"""[ASSIGNMENT 4 · Module 4]  Module 4 — MATS-Net: Motion-Aware Temporal-Spatial Network (proposed model, Lab 4).

Each block answers one failure mode found in the Lab 3 gap analysis:

  G1 cross-device collapse  -> HandGeometryNormalisation (HGN): turns camera-space landmarks into
                               wrist-centred, hand-size-normalised shape + trajectory + velocity
                               features, so the model no longer depends on where/how big the hands
                               appear in one camera.
  G3 similar signs blurred  -> MultiScaleResidualBlock: parallel dilated temporal convolutions
                               (dilation 1, 2, 4) with Squeeze-and-Excitation recalibration and a
                               residual skip path; plus a Transformer encoder layer and
                               AttentionPooling that weights the informative frames instead of
                               averaging all 60.
  G2 over-fitting           -> training enhancements in train_proposed.py (geometric/temporal
                               augmentation + label smoothing).
  G4 latency                -> convolution-first design, one attention layer, ~0.4 M parameters.

Tensor shapes (B = batch):
  input  [B, 60, 126]  standardised landmarks (2 hands x 21 points x xyz)
  HGN    [B, 60, 266]  per hand: 63 shape + 3 trajectory + 63 shape-velocity + 3 trajectory-velocity + 1 presence
  stem   [B, 128, 60]  1x1 conv + BN + GELU
  MSR x2 [B, 128, 60]  3 dilated branches (64 ch each) -> concat 192 -> 1x1 -> 128, SE, + skip
  MHSA   [B, 60, 128]  + learned positional embedding, 1 encoder layer, 4 heads, FFN 256
  pool   [B, 128]      attention pooling (frame weights [B, 60] returned for explanation)
  head   [B, 67]       LayerNorm -> Dropout -> Linear, divided by a fitted temperature (calibration)
"""
from __future__ import annotations

import torch
from torch import nn

WRIST, MIDDLE_MCP = 0, 9


class HandGeometryNormalisation(nn.Module):
    """Parameter-free feature layer. It first undoes the saved StandardScaler (stored as buffers),
    so it works on the same standardised tensors as the Lab 3 baselines and on the locked test set."""

    out_features = 266

    def __init__(self, scaler_mean, scaler_scale, eps: float = 1e-6):
        super().__init__()
        self.register_buffer("mean", torch.as_tensor(scaler_mean, dtype=torch.float32))
        self.register_buffer("scale", torch.as_tensor(scaler_scale, dtype=torch.float32))
        self.eps = eps

    def forward(self, x):                                   # x: [B, T, 126] standardised
        raw = x * self.scale + self.mean                    # back to MediaPipe coordinates
        B, T, _ = raw.shape
        hands = raw.view(B, T, 2, 21, 3)
        present = (hands.abs().sum(dim=(-1, -2)) > 1e-4).float()           # [B, T, 2]
        wrist = hands[..., WRIST, :]                                        # [B, T, 2, 3]
        shape = hands - wrist.unsqueeze(-2)                                 # wrist-centred
        size = shape[..., MIDDLE_MCP, :2].norm(dim=-1)                      # [B, T, 2] palm length
        n = present.sum(1).clamp(min=1)                                     # present frames per hand
        hand_size = ((size * present).sum(1) / n).clamp(min=1e-3)          # [B, 2] per clip and hand
        shape = shape / hand_size[:, None, :, None, None]
        centre = (wrist * present[..., None]).sum(1) / n[..., None]         # [B, 2, 3] mean wrist
        traj = (wrist - centre[:, None]) / hand_size[:, None, :, None]      # wrist path in hand units
        mask = present[..., None]
        shape = shape.flatten(-2) * mask                                    # [B, T, 2, 63]
        traj = traj * mask                                                  # [B, T, 2, 3]
        feats = torch.cat([shape, traj], dim=-1)                            # [B, T, 2, 66]
        vel = torch.zeros_like(feats)
        both = mask[:, 1:] * mask[:, :-1]
        vel[:, 1:] = (feats[:, 1:] - feats[:, :-1]) * both                  # motion stream
        out = torch.cat([feats, vel, present[..., None]], dim=-1)           # [B, T, 2, 133]
        return out.flatten(2)                                               # [B, T, 266]


class SqueezeExcitation(nn.Module):
    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        self.fc = nn.Sequential(nn.Linear(channels, channels // reduction), nn.ReLU(),
                                nn.Linear(channels // reduction, channels), nn.Sigmoid())

    def forward(self, x):                                   # [B, C, T]
        return x * self.fc(x.mean(dim=2)).unsqueeze(-1)


class MultiScaleResidualBlock(nn.Module):
    """Parallel dilated temporal convolutions (short / medium / long motion) + SE + skip path."""

    def __init__(self, channels=128, branch=64, dilations=(1, 2, 4), dropout=0.2, use_se=True, residual=True):
        super().__init__()
        self.branches = nn.ModuleList([
            nn.Sequential(nn.Conv1d(channels, branch, 3, padding=d, dilation=d), nn.BatchNorm1d(branch), nn.GELU())
            for d in dilations])
        self.fuse = nn.Sequential(nn.Conv1d(branch * len(dilations), channels, 1), nn.BatchNorm1d(channels))
        self.se = SqueezeExcitation(channels) if use_se else nn.Identity()
        self.act, self.drop, self.residual = nn.GELU(), nn.Dropout(dropout), residual

    def forward(self, x):                                   # [B, C, T]
        y = self.se(self.fuse(torch.cat([b(x) for b in self.branches], dim=1)))
        return self.drop(self.act(y + x if self.residual else y))


class PlainConvBlock(nn.Module):
    """Ablation C replacement: single-scale conv, no SE, no skip path."""

    def __init__(self, channels=128, dropout=0.2, **_):
        super().__init__()
        self.net = nn.Sequential(nn.Conv1d(channels, channels, 3, padding=1), nn.BatchNorm1d(channels),
                                 nn.GELU(), nn.Dropout(dropout))

    def forward(self, x):
        return self.net(x)


class AttentionPooling(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.score = nn.Sequential(nn.Linear(dim, dim // 2), nn.Tanh(), nn.Linear(dim // 2, 1))

    def forward(self, h):                                   # [B, T, D]
        w = self.score(h).squeeze(-1).softmax(dim=1)        # [B, T] frame importance
        return (h * w.unsqueeze(-1)).sum(1), w


class MATSNet(nn.Module):
    """Switches (all True = full model) let the ablation study remove one component at a time."""

    def __init__(self, num_classes, scaler_mean, scaler_scale, input_dim=126, sequence_length=60,
                 hidden=128, dropout=0.2, heads=4, num_blocks=2,
                 use_geometry=True, use_multiscale=True, use_attention=True, **_):
        super().__init__()
        self.use_geometry, self.use_attention = use_geometry, use_attention
        self.hgn = HandGeometryNormalisation(scaler_mean, scaler_scale)
        in_dim = HandGeometryNormalisation.out_features if use_geometry else input_dim
        self.stem = nn.Sequential(nn.Conv1d(in_dim, hidden, 1), nn.BatchNorm1d(hidden), nn.GELU())
        block = MultiScaleResidualBlock if use_multiscale else PlainConvBlock
        self.blocks = nn.Sequential(*[block(hidden, dropout=dropout) for _ in range(num_blocks)])
        if use_attention:
            self.position = nn.Parameter(torch.zeros(1, sequence_length, hidden))
            nn.init.normal_(self.position, std=0.02)
            self.encoder = nn.TransformerEncoderLayer(hidden, heads, hidden * 2, dropout, batch_first=True,
                                                      activation="gelu", norm_first=True)
            self.pool = AttentionPooling(hidden)
        self.head = nn.Sequential(nn.LayerNorm(hidden), nn.Dropout(dropout), nn.Linear(hidden, num_classes))
        # post-hoc temperature scaling (fitted on the validation split after training; 1.0 = off).
        # It rescales confidence only: argmax predictions, accuracy and F1 never change.
        self.register_buffer("temperature", torch.ones(1))

    def forward(self, x, return_attention: bool = False):  # x: [B, 60, 126]
        f = self.hgn(x) if self.use_geometry else x                    # [B, 60, 266]
        h = self.blocks(self.stem(f.transpose(1, 2))).transpose(1, 2)  # [B, 60, 128]
        if self.use_attention:
            h = self.encoder(h + self.position[:, : h.size(1)])
            z, w = self.pool(h)                                        # [B, 128], [B, 60]
        else:
            z = h.mean(dim=1)
            w = torch.full(h.shape[:2], 1.0 / h.size(1), device=h.device)
        logits = self.head(z) / self.temperature
        return (logits, w) if return_attention else logits


def build_proposed(num_classes, scaler_mean, scaler_scale, **hparams) -> MATSNet:
    return MATSNet(num_classes, scaler_mean, scaler_scale, **hparams)
