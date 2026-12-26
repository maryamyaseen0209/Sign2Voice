"""[ASSIGNMENT 3 · Module 2 · Baseline 2]  Baseline 2 — 2-layer Bidirectional LSTM with mean pooling over time."""
from torch import nn


class BiLSTM(nn.Module):
    def __init__(self, input_dim, num_classes, hidden=128, dropout=0.2, **_):
        super().__init__()
        self.projection = nn.Linear(input_dim, hidden)
        self.lstm = nn.LSTM(hidden, hidden, num_layers=2, batch_first=True,
                            bidirectional=True, dropout=dropout)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden * 2, num_classes)

    def forward(self, x):
        x, _ = self.lstm(self.projection(x))
        return self.fc(self.dropout(x.mean(dim=1)))
