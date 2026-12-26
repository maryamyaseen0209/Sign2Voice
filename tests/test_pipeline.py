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


# ----------------------------------------------------------------------------- Lab 4
from src.proposed_model import HandGeometryNormalisation, build_proposed  # noqa: E402


def _fake_clip(seed=0):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.3, 0.7, size=(60, 2, 21, 3)).astype(np.float32)
    x[:10, 1] = 0.0                                   # second hand missing in the first frames
    return x.reshape(60, 126)


def test_geometry_layer_is_camera_invariant():
    """Shifting the hands in the image and moving the camera closer must not change MATS-Net's features."""
    hgn = HandGeometryNormalisation(np.zeros(126), np.ones(126))
    clip = _fake_clip()
    moved = clip.reshape(60, 2, 21, 3).copy()
    present = np.abs(moved).sum(axis=(2, 3)) > 0
    moved = (moved - 0.5) * 1.3 + 0.5 + np.array([0.07, -0.05, 0.0], dtype=np.float32)   # zoom + shift
    moved[~present] = 0.0
    a = hgn(torch.from_numpy(clip[None]))
    b = hgn(torch.from_numpy(moved.reshape(1, 60, 126).astype(np.float32)))
    assert torch.allclose(a, b, atol=1e-4)


@pytest.mark.parametrize("flags", [{}, {"use_geometry": False}, {"use_multiscale": False}, {"use_attention": False}])
def test_proposed_variants_shapes(flags):
    m = build_proposed(67, np.zeros(126), np.ones(126), **flags).eval()
    with torch.no_grad():
        logits, att = m(torch.from_numpy(_fake_clip()[None]), return_attention=True)
    assert logits.shape == (1, 67) and att.shape == (1, 60)
    assert torch.allclose(att.sum(1), torch.ones(1), atol=1e-5)


def test_augmenter_keeps_shape_and_missing_hands():
    from src.train_proposed import LandmarkAugmenter
    from src.utils import load_config
    aug = LandmarkAugmenter(load_config()["proposed"]["augmentation"], seed=1)
    clip = _fake_clip()
    out = aug(clip)
    assert out.shape == clip.shape and np.isfinite(out).all()
    slots = out.reshape(60, 2, 63)
    # a hand is either fully missing (exact zeros) or fully present: noise never fills in an absent hand
    assert np.all((slots == 0).all(-1) | (slots != 0).all(-1))
    assert not np.allclose(out, clip)


def test_inference_module_is_decoupled_from_training_and_data():
    from pathlib import Path
    src = (Path(__file__).resolve().parents[1] / "src" / "inference.py").read_text()
    for forbidden in ("train_proposed", "data_pipeline", "load_splits", "ablation", ".backward()", "optimizer", "DataLoader"):
        assert forbidden not in src, forbidden


def test_web_app_endpoints():
    """The web app loads saved weights only and answers the main API calls."""
    import importlib.util
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("web_app", root / "web" / "app.py")
    web = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(web)
    client = web.app.test_client()
    assert client.get("/").status_code == 200 and b"Pakistan Sign Language" in client.get("/").data
    assert client.get("/app").status_code == 200 and client.get("/static/data/trail_poses.json").status_code == 200
    info = client.get("/api/info").get_json()
    assert len(info["classes"]) == 67 and info["samples"]
    s = info["samples"][0]
    res = client.post("/api/predict", json={"sample": s["name"]}).get_json()
    assert res["prediction"] == s["word"] and res["explanation"]["figure_png"]
    cmp_ = client.post("/api/compare", json={"sample": s["name"]}).get_json()
    assert [r["assignment"] for r in cmp_["results"]] == [3, 3, 3, 3, 4]
    assert client.post("/api/predict", json={"landmarks": [[0.0] * 5]}).status_code == 400
