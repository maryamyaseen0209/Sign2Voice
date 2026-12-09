"""Fast synthetic tests (no dataset download needed):  python -m pytest -q"""
import numpy as np
import pytest
import torch

from src.baselines import BASELINES, build_model, checkpoint_name
from src.data_pipeline import resample, take_block_group_split
from src.metrics import classification_metrics, count_parameters


def test_resample_keeps_endpoints_and_length():
    x = np.random.default_rng(0).normal(size=(45, 126)).astype(np.float32)
    r = resample(x, 60)
    assert r.shape == (60, 126)
    assert np.allclose(r[0], x[0]) and np.allclose(r[-1], x[-1])


def test_group_split_is_disjoint_stratified_and_deterministic():
    labels = np.repeat(np.arange(6), 50)
    takes = np.tile(np.arange(50), 6)
    a = take_block_group_split(labels, takes, block_size=5, train_blocks=7, seed=42)
    b = take_block_group_split(labels, takes, block_size=5, train_blocks=7, seed=42)
    for k in a:
        assert np.array_equal(a[k], b[k])
    groups = np.array([f"{l}:{t // 5}" for l, t in zip(labels, takes)])
    assert not set(groups[a["train"]]) & set(groups[a["test"]])
    assert not set(groups[a["validation"]]) & set(groups[a["test"]])
    assert sum(len(v) for v in a.values()) == len(labels)
    for idx in a.values():
        assert set(labels[idx]) == set(range(6))
    assert abs(len(a["train"]) / len(labels) - 0.70) < 0.01


@pytest.mark.parametrize("key", list(BASELINES))
def test_every_baseline_outputs_class_logits(key):
    model = build_model(key, 126, 67).eval()
    with torch.no_grad():
        out = model(torch.zeros(3, 60, 126))
    assert out.shape == (3, 67)
    assert count_parameters(model) > 0


def test_checkpoint_names_follow_lab_convention():
    assert checkpoint_name(1, "temporal_cnn") == "baseline_1_temporal_cnn_best.pt"


def test_metrics_perfect_and_random_predictions():
    y = np.repeat(np.arange(4), 10)
    perfect = np.eye(4)[y]
    m = classification_metrics(y, perfect, 4, top_k=2)
    assert m["accuracy"] == 1 and m["macro_f1"] == 1 and m["roc_auc_macro_ovr"] == 1
    uniform = np.full((40, 4), 0.25)
    m = classification_metrics(y, uniform, 4, top_k=2)
    assert m["roc_auc_macro_ovr"] == pytest.approx(0.5)
    assert set(m) >= {"weighted_f1", "pr_auc_macro", "balanced_accuracy", "ece"}
