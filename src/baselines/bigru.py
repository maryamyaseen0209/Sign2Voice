"""[ASSIGNMENT 3 · Module 2 · Baseline 3]  Baseline 3 — 2-layer Bidirectional GRU with mean pooling over time."""
from torch import nn


class BiGRU(nn.Module):
    def __init__(self, input_dim, num_classes, hidden=128, dropout=0.2, **_):
        super().__init__()
        self.projection = nn.Linear(input_dim, hidden)
        self.gru = nn.GRU(hidden, hidden, num_layers=2, batch_first=True,
                          bidirectional=True, dropout=dropout)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden * 2, num_classes)

    def forward(self, x):
        x, _ = self.gru(self.projection(x))
        return self.fc(self.dropout(x.mean(dim=1)))
