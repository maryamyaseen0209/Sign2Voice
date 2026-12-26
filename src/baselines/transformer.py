"""[ASSIGNMENT 3 · Module 2 · Baseline 4]  Baseline 4 — Transformer encoder (2 layers, 4 heads) with learned positional embeddings."""
import torch
from torch import nn


class TransformerEncoderClassifier(nn.Module):
    def __init__(self, input_dim, num_classes, hidden=128, dropout=0.2, sequence_length=60, **_):
        super().__init__()
        self.projection = nn.Linear(input_dim, hidden)
        self.position = nn.Parameter(torch.zeros(1, sequence_length, hidden))
        nn.init.normal_(self.position, std=0.02)
        layer = nn.TransformerEncoderLayer(d_model=hidden, nhead=4, dim_feedforward=hidden * 4,
                                           dropout=dropout, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=2, enable_nested_tensor=False)
        self.fc = nn.Linear(hidden, num_classes)

    def forward(self, x):
        x = self.projection(x) + self.position[:, : x.size(1)]
        return self.fc(self.encoder(x).mean(dim=1))
