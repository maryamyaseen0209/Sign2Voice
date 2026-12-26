"""Phase 4 tests: adapted modern baselines, hand-landmark graph adjacency, and HGN wrapper."""
import numpy as np
import pytest
import torch

from src.baselines import build_model
from src.modern_baselines_v3 import (
    HGNWrappedModel,
    MotionTransformerAdapted,
    SkeletonGCNAdapted,
    build_hand_adjacency,
)


def test_hand_adjacency_is_symmetric_and_normalized():
    adj = build_hand_adjacency(21)
    assert adj.shape == (21, 21)
    assert torch.allclose(adj, adj.T, atol=1e-6)
    assert torch.all(adj >= 0.0)


@pytest.mark.parametrize("cls", [SkeletonGCNAdapted, MotionTransformerAdapted])
def test_adapted_modern_baselines_forward(cls):
    m = cls(126, 67).eval()
    x = torch.randn(2, 60, 126)
    with torch.no_grad():
        out = m(x)
    assert out.shape == (2, 67)
    assert torch.isfinite(out).all()


@pytest.mark.parametrize("key", ["temporal_cnn", "bilstm", "bigru", "transformer"])
def test_hgn_wrapped_baselines_forward(key):
    inner = build_model(key, 266, 67)
    m = HGNWrappedModel(inner, np.zeros(126), np.ones(126)).eval()
    x = torch.randn(2, 60, 126)
    with torch.no_grad():
        out = m(x)
    assert out.shape == (2, 67)
    assert torch.isfinite(out).all()
