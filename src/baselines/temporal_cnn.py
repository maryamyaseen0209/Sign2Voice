"""[ASSIGNMENT 3 · Module 2 · Baseline 1]  Baseline 1 — Temporal 1D-CNN: local motion patterns via convolutions over time."""
from torch import nn


class TemporalCNN(nn.Module):
    def __init__(self, input_dim, num_classes, hidden=128, dropout=0.2, **_):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(input_dim, hidden, kernel_size=3, padding=1),
            nn.BatchNorm1d(hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Conv1d(hidden, hidden, kernel_size=5, padding=2),
            nn.BatchNorm1d(hidden), nn.ReLU(), nn.Dropout(dropout))
        self.fc = nn.Linear(hidden, num_classes)

    def forward(self, x):                      # x: [batch, time, features]
        x = self.conv(x.transpose(1, 2))       # -> [batch, hidden, time]
        return self.fc(x.mean(dim=2))          # global average pooling over time
