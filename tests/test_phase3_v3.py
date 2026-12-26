"""Phase 3 tests: HGN-0..HGN-5 dimensions/math and MATSNetV3 architectural ablation variants."""
import numpy as np
import pytest
import torch

from src.ablation_v3 import ARCH_VARIANTS, HGN_VARIANTS
from src.proposed_model import HandGeometryNormalisation
from src.proposed_model_v3 import HGN_DIMS, HandGeometryNormalisationV3, MATSNetV3


def _sample_clip(seed: int = 0) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.2, 0.8, size=(2, 60, 2, 21, 3)).astype(np.float32)
    x[:, :10, 1] = 0.0
    return torch.from_numpy(x.reshape(2, 60, 126))


@pytest.mark.parametrize("mode,expected_dim", list(HGN_DIMS.items()))
def test_hgn_modes_output_dimensions(mode, expected_dim):
    hgn = HandGeometryNormalisationV3(np.zeros(126), np.ones(126), mode=mode)
    assert hgn.out_features == expected_dim
    out = hgn(_sample_clip())
    assert out.shape == (2, 60, expected_dim)
    assert torch.isfinite(out).all()


def test_hgn5_matches_legacy_hgn_exactly():
    x = _sample_clip(seed=4)
    mean = np.random.default_rng(1).normal(0.5, 0.1, size=126).astype(np.float32)
    scale = np.random.default_rng(2).uniform(0.1, 0.5, size=126).astype(np.float32)
    legacy = HandGeometryNormalisation(mean, scale)
    v3 = HandGeometryNormalisationV3(mean, scale, mode="hgn5")
    assert torch.allclose(legacy(x), v3(x), atol=1e-6)


@pytest.mark.parametrize("tag,desc,arch_kw,use_aug,use_ls,use_temp", HGN_VARIANTS + ARCH_VARIANTS)
def test_all_phase3_variants_build_and_forward_from_scratch(tag, desc, arch_kw, use_aug, use_ls, use_temp):
    model = MATSNetV3(67, np.zeros(126), np.ones(126), **arch_kw).eval()
    with torch.no_grad():
        logits, attn = model(_sample_clip(), return_attention=True)
    assert logits.shape == (2, 67)
    assert attn.shape == (2, 60)
    assert torch.isfinite(logits).all()
    assert torch.allclose(attn.sum(1), torch.ones(2), atol=1e-5)
