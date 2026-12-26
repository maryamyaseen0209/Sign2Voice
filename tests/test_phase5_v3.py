"""Phase 5 tests: cluster bootstrap, StratifiedGroupKFold integrity, and synthetic perturbations."""
import numpy as np
from pathlib import Path

from src.eval_phase5_v3 import (
    apply_synthetic_perturbation,
    cluster_bootstrap_ci,
    verify_stratified_group_kfold,
)

ROOT = Path(__file__).resolve().parents[1]


def test_cluster_bootstrap_ci_bounds():
    rng = np.random.default_rng(0)
    y = np.repeat(np.arange(5), 20)
    groups = np.repeat(np.arange(20), 5)
    pa = y.copy()
    pb = y.copy()
    pb[:20] = (pb[:20] + 1) % 5
    res = cluster_bootstrap_ci(y, pa, pb, groups, n_boot=200, seed=42)
    assert res["ci95_low_a"] <= res["macro_f1_a"] <= res["ci95_high_a"]
    assert res["diff_a_minus_b"] > 0
    assert 0.0 <= res["paired_bootstrap_p"] <= 1.0


def test_stratified_group_kfold_zero_overlap_all_classes():
    df = verify_stratified_group_kfold(ROOT / "research_upgrade/phase1/split_assignments.csv", n_splits=5)
    assert len(df) == 5
    assert (df["group_overlap"] == 0).all()
    assert (df["val_classes_present"] == 67).all()


def test_synthetic_perturbations_preserve_absent_hands():
    raw = np.random.default_rng(1).uniform(0.2, 0.8, size=(4, 60, 2, 21, 3)).astype(np.float32)
    raw[:, :10, 1] = 0.0
    flat = raw.reshape(4, 60, 126)
    for kind, lvl in [("translation", 0.1), ("scale", 1.3), ("rotation", 20.0), ("coord_noise", 0.01), ("missing_frames", 0.2)]:
        out = apply_synthetic_perturbation(flat, kind, lvl, seed=42).reshape(4, 60, 2, 21, 3)
        assert out.shape == (4, 60, 2, 21, 3)
        assert np.all(out[:, :10, 1] == 0.0)
