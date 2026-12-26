"""[RESEARCH UPGRADE · Phase 6] Controlled Latency Benchmark, Calibration & Reliability Diagrams.

Measures:
1. Model-only inference latency (100 warm-up, 1,000 measured runs, batch=1) in ONE process.
2. Pre-extracted clip pipeline latency via `ModelPredictor` (resample + scale + forward, with/without XAI).
3. Calibration (ECE, NLL/log-loss, Brier score) before and after validation-fitted temperature scaling,
   plus reliability diagrams.
"""
from __future__ import annotations

import argparse
import platform
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from .ablation_v3 import load_v3_checkpoint, load_v3_splits
from .data_pipeline import load_splits
from .data_pipeline_v3 import load_v3_config
from .eval_phase5_v3 import load_p4_model
from .inference import ModelPredictor
from .metrics import classification_metrics, load_checkpoint_model, predict_proba
from .utils import PROJECT_ROOT, get_device, load_config, load_json


def benchmark_model_latency(model: torch.nn.Module, sample: torch.Tensor, device, warmup: int = 100, repeats: int = 1000) -> dict:
    model.eval()
    sample = sample.to(device)
    sync = torch.cuda.synchronize if device.type == "cuda" else (lambda: None)
    with torch.inference_mode():
        for _ in range(warmup):
            model(sample)
        times = []
        for _ in range(repeats):
            sync()
            t0 = time.perf_counter()
            model(sample)
            sync()
            times.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(times, dtype=np.float64)
    return {
        "mean_ms": round(float(arr.mean()), 4),
        "median_ms": round(float(np.median(arr)), 4),
        "p95_ms": round(float(np.percentile(arr, 95)), 4),
        "std_ms": round(float(arr.std()), 4),
    }


def multiclass_brier_score(y_true: np.ndarray, y_prob: np.ndarray, num_classes: int) -> float:
    onehot = np.eye(num_classes, dtype=np.float64)[y_true]
    return float(np.mean(np.sum((y_prob - onehot) ** 2, axis=1)))


def reliability_bins(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 15):
    conf = y_prob.max(1)
    pred = y_prob.argmax(1)
    acc = (pred == y_true).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    mids, bin_acc, bin_conf, counts = [], [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            mids.append((lo + hi) / 2.0)
            bin_acc.append(float(acc[m].mean()))
            bin_conf.append(float(conf[m].mean()))
            counts.append(int(m.sum()))
    return mids, bin_acc, bin_conf, counts


def run_phase6(cfg: dict, warmup: int = 100, repeats: int = 1000):
    p6_dir = PROJECT_ROOT / "research_upgrade" / "phase6"
    fig_dir = p6_dir / "figures"
    p6_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    device = get_device()
    torch.set_num_threads(max(1, torch.get_num_threads()))
    sys_info = {
        "os": platform.platform(),
        "processor": platform.processor(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "device": str(device),
        "num_threads": torch.get_num_threads(),
        "batch_size": 1,
        "warmup": warmup,
        "repeats": repeats,
    }

    v2_data = load_splits(load_config())
    v3_data = load_v3_splits(cfg)
    scaler_v3 = v3_data["scaler"]
    sample_x = torch.from_numpy(v3_data["test"][0][:1])

    # 1. Model-only latency across v2 and v3 models in ONE controlled session
    manifest = load_json(PROJECT_ROOT / "saved_models/weights_manifest.json")
    models_to_bench = []
    for m in manifest["models"]:
        mdl, _ = load_checkpoint_model(PROJECT_ROOT / "saved_models/baselines" / m["file"], device)
        models_to_bench.append((f"v2_{m['model']}", "model_only", mdl))
    v2_mats, _ = load_checkpoint_model(PROJECT_ROOT / "saved_models/proposed/best_model.pt", device)
    models_to_bench.append(("v2_MATS-Net", "model_only", v2_mats))

    hgn5_v3, _ = load_v3_checkpoint(PROJECT_ROOT / "research_upgrade/phase3/checkpoints/HGN-5.pt", device)
    hgn_tcnn_v3 = load_p4_model(PROJECT_ROOT / "research_upgrade/phase4/checkpoints/hgn_tcnn_matched.pt", scaler_v3, device)
    raw_tcnn_v3 = load_p4_model(PROJECT_ROOT / "research_upgrade/phase4/checkpoints/raw_tcnn_matched.pt", scaler_v3, device)
    models_to_bench.extend([
        ("v3_HGN-5_MATSNet", "model_only", hgn5_v3),
        ("v3_HGN_TCNN", "model_only", hgn_tcnn_v3),
        ("v3_Raw_TCNN", "model_only", raw_tcnn_v3),
    ])

    lat_rows = []
    for name, scope, mdl in models_to_bench:
        res = benchmark_model_latency(mdl, sample_x, device, warmup=warmup, repeats=repeats)
        lat_rows.append({"model": name, "scope": scope, **sys_info, **res})

    # 2. Pre-extracted clip pipeline latency (ModelPredictor on a sample clip)
    predictor = ModelPredictor(device=str(device))
    sample_clip_dir = sorted(p for p in (PROJECT_ROOT / "samples").iterdir() if p.is_dir() and any(p.glob("*.npy")))[0]
    from .inference import load_raw
    raw_clip = load_raw(sample_clip_dir)
    for explain_flag, label in [(False, "pipeline_no_explain"), (True, "pipeline_with_xai_occlusion")]:
        for _ in range(5):
            predictor.predict(raw_clip, explain=explain_flag)
        ts = []
        n_rep = 100 if not explain_flag else 20
        for _ in range(n_rep):
            t0 = time.perf_counter()
            predictor.predict(raw_clip, explain=explain_flag)
            ts.append((time.perf_counter() - t0) * 1000.0)
        arr = np.asarray(ts)
        lat_rows.append({
            "model": "v2_MATS-Net_ModelPredictor",
            "scope": label,
            **{**sys_info, "warmup": 5, "repeats": n_rep},
            "mean_ms": round(float(arr.mean()), 4),
            "median_ms": round(float(np.median(arr)), 4),
            "p95_ms": round(float(np.percentile(arr, 95)), 4),
            "std_ms": round(float(arr.std()), 4),
        })

    lat_df = pd.DataFrame(lat_rows)
    lat_df.to_csv(p6_dir / "latency_benchmark_v3.csv", index=False)

    # 3. Calibration evaluation (Uncalibrated T=1.0 vs Validation-fitted T)
    cal_rows = []
    K = len(v3_data["class_names"])
    cal_models = [
        ("v2_MATS-Net", v2_mats, v2_data),
        ("v3_HGN-5_MATSNet", hgn5_v3, v3_data),
        ("v3_HGN_TCNN", hgn_tcnn_v3, v3_data),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for mname, mdl, dset in cal_models:
        orig_t = float(mdl.temperature.item())
        for split_key, split_label in [("test", "test"), ("external_mobile_data", "mobile"), ("external_webcam_data", "webcam")]:
            Xs, ys = dset[split_key]
            # Uncalibrated T=1.0
            mdl.temperature.fill_(1.0)
            p_uncal = predict_proba(mdl, Xs, device)
            m_uncal = classification_metrics(ys, p_uncal, K)
            cal_rows.append({
                "model": mname, "eval_set": split_label, "calibrated": False, "temperature": 1.0,
                "accuracy": round(m_uncal["accuracy"], 4), "macro_f1": round(m_uncal["macro_f1"], 4),
                "nll_log_loss": round(m_uncal["log_loss"], 4), "ece": round(m_uncal["ece"], 4),
                "brier": round(multiclass_brier_score(ys, p_uncal, K), 4),
            })
            # Calibrated (validation-fitted T)
            mdl.temperature.fill_(orig_t)
            p_cal = predict_proba(mdl, Xs, device)
            m_cal = classification_metrics(ys, p_cal, K)
            cal_rows.append({
                "model": mname, "eval_set": split_label, "calibrated": True, "temperature": round(orig_t, 4),
                "accuracy": round(m_cal["accuracy"], 4), "macro_f1": round(m_cal["macro_f1"], 4),
                "nll_log_loss": round(m_cal["log_loss"], 4), "ece": round(m_cal["ece"], 4),
                "brier": round(multiclass_brier_score(ys, p_cal, K), 4),
            })
            if mname == "v3_HGN-5_MATSNet" and split_label == "mobile":
                for ax, probs, title in [(axes[0], p_uncal, "Uncalibrated (T=1.0)"), (axes[1], p_cal, f"Temp-Scaled (T={orig_t:.3f})")]:
                    mids, bacc, bconf, _ = reliability_bins(ys, probs)
                    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Perfect calibration")
                    ax.bar(mids, bacc, width=0.06, alpha=0.75, edgecolor="black", label="Observed accuracy")
                    ax.set_title(f"v3 HGN-5 on Mobile — {title}")
                    ax.set_xlabel("Confidence"); ax.set_ylabel("Accuracy"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
                    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "reliability_diagrams.png", dpi=150)
    plt.close(fig)

    cal_df = pd.DataFrame(cal_rows)
    cal_df.to_csv(p6_dir / "calibration_results_v3.csv", index=False)
    return lat_df, cal_df


def main():
    parser = argparse.ArgumentParser(description="Phase 6 controlled latency & calibration benchmark")
    parser.add_argument("--config", default="configs/config_v3.yaml")
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--repeats", type=int, default=1000)
    args = parser.parse_args()
    lat_df, cal_df = run_phase6(load_v3_config(args.config), warmup=args.warmup, repeats=args.repeats)
    print("=== Latency Benchmark ===")
    print(lat_df[["model", "scope", "mean_ms", "median_ms", "p95_ms", "repeats"]].to_string(index=False))
    print("\n=== Calibration Summary ===")
    print(cal_df.to_string(index=False))


if __name__ == "__main__":
    main()
