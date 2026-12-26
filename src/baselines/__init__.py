"""[ASSIGNMENT 3 · Module 2]  Registry of the four Lab 3 baselines. Every model maps [batch, 60, 126] -> [batch, classes]."""
from .bigru import BiGRU
from .bilstm import BiLSTM
from .temporal_cnn import TemporalCNN
from .transformer import TransformerEncoderClassifier

BASELINES = {
    "temporal_cnn": ("Temporal CNN", TemporalCNN),
    "bilstm": ("BiLSTM", BiLSTM),
    "bigru": ("BiGRU", BiGRU),
    "transformer": ("Transformer Encoder", TransformerEncoderClassifier),
}


def build_model(key, input_dim, num_classes, hidden=128, dropout=0.2, sequence_length=60):
    if key not in BASELINES:
        raise KeyError(f"Unknown baseline '{key}'. Choose from {list(BASELINES)}")
    return BASELINES[key][1](input_dim, num_classes, hidden=hidden, dropout=dropout,
                             sequence_length=sequence_length)


def checkpoint_name(position: int, key: str) -> str:
    """baseline_1_temporal_cnn_best.pt ... baseline_4_transformer_best.pt"""
    return f"baseline_{position}_{key}_best.pt"
