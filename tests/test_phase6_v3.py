"""Phase 6 tests: ModelPredictor end-to-end sample inference, missing-hand handling, and calibration invariants."""
from pathlib import Path
import numpy as np
import pytest

from src.inference import ModelPredictor

ROOT = Path(__file__).resolve().parents[1]


def test_model_predictor_on_real_unseen_samples():
    pred = ModelPredictor(device="cpu")
    sample_dirs = sorted(p for p in (ROOT / "samples").iterdir() if p.is_dir() and any(p.glob("*.npy")))
    assert len(sample_dirs) >= 1
    for d in sample_dirs[:3]:
        true_word = d.name.split("__")[1]
        res = pred.predict(d, explain=True)
        assert res["prediction"] == true_word
        assert 0.0 <= res["confidence"] <= 1.0
        assert len(res["top5"]) == 5
        assert len(res["explanation"]["frame_attention"]) == 60


def test_model_predictor_rejects_all_zero_missing_hands():
    pred = ModelPredictor(device="cpu")
    zeros = np.zeros((30, 126), dtype=np.float32)
    with pytest.raises(ValueError, match="no detected hands"):
        pred.predict(zeros, explain=False)


def test_model_predictor_handles_single_hand_repeated_calls():
    pred = ModelPredictor(device="cpu")
    rng = np.random.default_rng(42)
    clip = np.zeros((30, 2, 21, 3), dtype=np.float32)
    clip[:, 0] = rng.uniform(0.3, 0.7, size=(30, 21, 3)).astype(np.float32)
    flat = clip.reshape(30, 126)
    r1 = pred.predict(flat, explain=False)
    r2 = pred.predict(flat, explain=False)
    assert r1["prediction"] == r2["prediction"]
    assert np.isclose(r1["confidence"], r2["confidence"], atol=1e-6)
