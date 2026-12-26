"""Phase 2 tests: augmentation validity, HGN mathematical invariants, feature dimensions, and missing-hand robustness."""
import numpy as np
import pytest
import torch

from src.augmentation_v3 import LandmarkAugmenterV3
from src.data_pipeline_v3 import load_v3_config
from src.proposed_model import HandGeometryNormalisation, MATSNet, build_proposed


def _two_hand_clip(seed: int = 0, T: int = 60) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.25, 0.75, size=(T, 2, 21, 3)).astype(np.float32)
    # Hand 0 present everywhere; Hand 1 missing in first 15 frames
    x[:15, 1] = 0.0
    return x.reshape(T, 126)


def test_config_v3_disables_mirroring_by_default():
    cfg = load_v3_config()["augmentation_v3"]
    assert cfg["mirror_prob"] == 0.0
    assert "left_hand" in cfg["mirror_excluded_classes"]


def test_augmenter_v3_never_mirrors_by_default_and_respects_class_policy():
    cfg = load_v3_config()["augmentation_v3"]
    aug = LandmarkAugmenterV3(cfg, seed=42)
    clip = np.zeros((20, 2, 21, 3), dtype=np.float32)
    clip[:, 0, :, 0] = 0.2  # hand 0 on left side
    clip[:, 0, :, 1] = 0.5
    # With mirror_prob=0.0, hand 1 must remain all zeros even after augmentation
    out = aug(clip.reshape(20, 126), class_name="left_hand").reshape(20, 2, 21, 3)
    assert np.all(out[:, 1] == 0.0)

    # Even if mirror_prob=1.0, excluded class 'left_hand' must NOT be mirrored
    cfg_mir = {**cfg, "mirror_prob": 1.0, "rotation_deg": 0.0, "scale": [1.0, 1.0],
               "translate": 0.0, "jitter_std": 0.0, "time_crop": 0.0, "time_mask_prob": 0.0}
    aug_mir = LandmarkAugmenterV3(cfg_mir, seed=42)
    out_excl = aug_mir(clip.reshape(20, 126), class_name="left_hand").reshape(20, 2, 21, 3)
    assert np.all(out_excl[:, 1] == 0.0)

    # Allowed class CAN mirror when mirror_prob=1.0 and whitelisted
    cfg_allow = {**cfg_mir, "mirror_allowed_classes": ["hello"]}
    aug_allow = LandmarkAugmenterV3(cfg_allow, seed=42)
    out_allow = aug_allow(clip.reshape(20, 126), class_name="hello").reshape(20, 2, 21, 3)
    assert np.all(out_allow[:, 0] == 0.0)
    assert np.allclose(out_allow[:, 1, :, 0], 0.8)


def test_augmenter_v3_per_hand_missing_boundary_no_zero_interpolation():
    """When hand 1 appears at frame 15 while hand 0 is present everywhere, time_crop must not blend hand 1 with 0.0."""
    cfg = {
        "rotation_deg": 0.0, "scale": [1.0, 1.0], "translate": 0.0,
        "mirror_prob": 0.0, "time_crop": 0.12, "jitter_std": 0.0, "time_mask_prob": 0.0,
    }
    clip = np.zeros((60, 2, 21, 3), dtype=np.float32)
    clip[:, 0] = 0.5
    clip[15:, 1] = 0.8  # hand 1 is either exactly 0.0 or 0.8
    aug = LandmarkAugmenterV3(cfg, seed=7)
    for _ in range(10):
        out = aug(clip.reshape(60, 126)).reshape(60, 2, 21, 3)
        h1_vals = out[:, 1, 0, 0]
        assert np.all((h1_vals == 0.0) | np.isclose(h1_vals, 0.8, atol=1e-5))


def test_augmenter_v3_preserves_anatomical_bone_ratios():
    """2D rotation + isotropic scaling + translation preserves relative bone-length ratios."""
    cfg = {
        "rotation_deg": 15.0, "scale": [0.85, 1.15], "translate": 0.08,
        "mirror_prob": 0.0, "time_crop": 0.0, "jitter_std": 0.0, "time_mask_prob": 0.0,
    }
    clip = _two_hand_clip(seed=3, T=30)
    aug = LandmarkAugmenterV3(cfg, seed=9)
    out = aug(clip).reshape(30, 2, 21, 3)
    orig = clip.reshape(30, 2, 21, 3)
    # Ratio of wrist->index_mcp to wrist->middle_mcp on hand 0 frame 0 must be unchanged
    d_orig_1 = np.linalg.norm(orig[0, 0, 5, :2] - orig[0, 0, 0, :2])
    d_orig_2 = np.linalg.norm(orig[0, 0, 9, :2] - orig[0, 0, 0, :2])
    d_out_1 = np.linalg.norm(out[0, 0, 5, :2] - out[0, 0, 0, :2])
    d_out_2 = np.linalg.norm(out[0, 0, 9, :2] - out[0, 0, 0, :2])
    assert np.isclose(d_orig_1 / d_orig_2, d_out_1 / d_out_2, atol=1e-5)


def test_hgn_feature_dimensions_and_ordering():
    """Verify 126-dim input -> 266-dim output and exact slot layout [shape(63), traj(3), vel_shape(63), vel_traj(3), pres(1)] x 2."""
    hgn = HandGeometryNormalisation(np.zeros(126), np.ones(126))
    clip = _two_hand_clip(seed=1, T=60)
    out = hgn(torch.from_numpy(clip[None]))
    assert out.shape == (1, 60, 266)
    per_hand = out.view(1, 60, 2, 133)
    # Wrist shape coords (indices 0:3) must be 0.0 when present
    assert torch.allclose(per_hand[0, :, 0, 0:3], torch.zeros(60, 3), atol=1e-6)
    # Presence flag (index 132) for hand 1: 0 in first 15 frames, 1 in remaining 45
    assert torch.all(per_hand[0, :15, 1, 132] == 0.0)
    assert torch.all(per_hand[0, 15:, 1, 132] == 1.0)
    # Velocity at frame 0 and at hand-appearance frame 15 must be 0.0
    assert torch.all(per_hand[0, 0, :, 66:132] == 0.0)
    assert torch.all(per_hand[0, 15, 1, 66:132] == 0.0)


def test_hgn_numerical_stability_near_zero_palm_scale():
    """Collapsed hand (all landmarks at wrist) must clamp hand_size >= 1e-3 without NaN/Inf."""
    hgn = HandGeometryNormalisation(np.zeros(126), np.ones(126))
    clip = np.zeros((1, 60, 126), dtype=np.float32)
    h = clip.reshape(1, 60, 2, 21, 3)
    h[:, :, 0, :, :] = 0.5  # non-zero coordinates, but all 21 points identical -> palm length = 0
    out = hgn(torch.from_numpy(clip))
    assert torch.isfinite(out).all()
    assert out.shape == (1, 60, 266)


def test_missing_hand_robustness_full_model():
    """MATSNet produces finite logits and valid attention weights when 0, 1, or 2 hands are missing."""
    model = build_proposed(67, np.zeros(126), np.ones(126)).eval()
    for mode in ("all_zero", "one_hand_only", "intermittent"):
        x = _two_hand_clip(seed=5, T=60).reshape(60, 2, 21, 3)
        if mode == "all_zero":
            x[:] = 0.0
        elif mode == "one_hand_only":
            x[:, 1] = 0.0
        else:
            x[::2] = 0.0
        with torch.no_grad():
            logits, attn = model(torch.from_numpy(x.reshape(1, 60, 126)), return_attention=True)
        assert logits.shape == (1, 67) and torch.isfinite(logits).all()
        assert attn.shape == (1, 60) and torch.isfinite(attn).all()
        assert torch.allclose(attn.sum(1), torch.ones(1), atol=1e-5)
