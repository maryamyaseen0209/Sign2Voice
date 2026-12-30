"""Sign2Voice-PK | Journal Research Upgrade (Phase 6) — Capacity & Parameter Control Analysis.

Verifies existing HGN-0..HGN-5 controlled ablation checkpoints (single-seed: seed 42),
computes exact incremental contributions of each HGN component, compares exact parameter
counts for Raw vs. HGN-5 Temporal CNN and Transformer, computes exact parameter counts for
proposed capacity-matched controls (NO training executed!), and generates CSVs and figures.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ablation_v3 import load_v3_checkpoint
from src.baselines import build_model
from src.data_pipeline_v3 import load_v3_config
from src.metrics import count_parameters
from src.modern_baselines_v3 import HGNWrappedModel
from src.utils import file_sha256, get_device

HGN_CSV = ROOT / "PaperRuns" / "research_upgrade" / "phase3" / "hgn_ablation_results.csv"
HGN_CKPT_DIR = ROOT / "research_upgrade" / "phase3" / "checkpoints"


def main() -> None:
    device = get_device()
    cfg = load_v3_config(ROOT / "configs" / "config_v3.yaml")
    tc = cfg["training_v3"]
    df_hgn = pd.read_csv(HGN_CSV).set_index("variant")

    # 1. Verify HGN-0..HGN-5 directly from checkpoints
    order = ["HGN-0", "HGN-1", "HGN-2", "HGN-3", "HGN-4", "HGN-5"]
    component_added = {
        "HGN-0": "Baseline (Raw 126-D landmarks)",
        "HGN-1": "+ Wrist centering",
        "HGN-2": "+ Palm-scale normalization",
        "HGN-3": "+ Wrist trajectory (+6-D)",
        "HGN-4": "+ Temporal velocity (+132-D)",
        "HGN-5": "+ Hand-presence indicators (+2-D)",
    }

    rows = []
    prev = None
    for var in order:
        ckpt = HGN_CKPT_DIR / f"{var}.pt"
        model, ck = load_v3_checkpoint(ckpt, device)
        n_params = count_parameters(model)
        hgn_dim = int(model.hgn.out_features)
        r = df_hgn.loc[var]
        assert int(n_params) == int(r["params"]), f"{var} params mismatch: {n_params} vs {r['params']}"
        assert file_sha256(ckpt) == str(r["sha256"]), f"{var} SHA-256 mismatch"
        assert int(ck["seed"]) == 42, f"{var} expected seed 42, got {ck['seed']}"

        rec = {
            "variant": var,
            "component_added": component_added[var],
            "seed": 42,
            "evidence_type": "single_seed_ablation",
            "hgn_dim": hgn_dim,
            "params": int(n_params),
            "delta_params_vs_prev": 0 if prev is None else int(n_params - prev["params"]),
            "exact_param_matched_vs_prev": True if prev is None else bool(n_params == prev["params"]),
            "val_macro_f1": round(float(r["val_macro_f1"]), 4),
            "test_macro_f1": round(float(r["test_macro_f1"]), 4),
            "mobile_macro_f1": round(float(r["mobile_macro_f1"]), 4),
            "webcam_macro_f1": round(float(r["webcam_macro_f1"]), 4),
            "cross_device_macro_f1": round(float(r["cross_device_macro_f1"]), 4),
            "delta_test_vs_prev": 0.0 if prev is None else round(float(r["test_macro_f1"]) - prev["test_macro_f1"], 4),
            "delta_mobile_vs_prev": 0.0 if prev is None else round(float(r["mobile_macro_f1"]) - prev["mobile_macro_f1"], 4),
            "delta_webcam_vs_prev": 0.0 if prev is None else round(float(r["webcam_macro_f1"]) - prev["webcam_macro_f1"], 4),
            "delta_xdev_vs_prev": 0.0 if prev is None else round(float(r["cross_device_macro_f1"]) - prev["cross_device_macro_f1"], 4),
            "delta_mobile_vs_hgn0": round(float(r["mobile_macro_f1"]) - float(df_hgn.loc["HGN-0", "mobile_macro_f1"]), 4),
            "delta_xdev_vs_hgn0": round(float(r["cross_device_macro_f1"]) - float(df_hgn.loc["HGN-0", "cross_device_macro_f1"]), 4),
            "checkpoint_path": str(ckpt.relative_to(ROOT)).replace("\\", "/"),
            "checkpoint_sha256": file_sha256(ckpt),
        }
        rows.append(rec)
        prev = rec
        print(f"VERIFIED {var} | dim={hgn_dim:3d} | params={n_params:,} (d={rec['delta_params_vs_prev']:+,}) | mobF1={rec['mobile_macro_f1']:.4f} (d={rec['delta_mobile_vs_prev']:+.4f}) | webF1={rec['webcam_macro_f1']:.4f} (d={rec['delta_webcam_vs_prev']:+.4f}) | xdevF1={rec['cross_device_macro_f1']:.4f}")

    out_inc = ROOT / "HGN_INCREMENTAL_CONTRIBUTIONS.csv"
    pd.DataFrame(rows).to_csv(out_inc, index=False)
    print(f"\nWrote {out_inc}")

    # 2. Exact parameter counts & proposed capacity-matched controls (NO training!)
    tcnn_raw = build_model("temporal_cnn", 126, 67, hidden=128, dropout=0.2, sequence_length=60)
    tcnn_hgn = HGNWrappedModel(build_model("temporal_cnn", 266, 67, hidden=128, dropout=0.2, sequence_length=60), np.zeros(126), np.ones(126), hgn_mode="hgn5")
    tr_raw = build_model("transformer", 126, 67, hidden=128, dropout=0.2, sequence_length=60)
    tr_hgn = HGNWrappedModel(build_model("transformer", 266, 67, hidden=128, dropout=0.2, sequence_length=60), np.zeros(126), np.ones(126), hgn_mode="hgn5")

    # Proposed capacity-matched Raw controls (find hidden size closest to HGN-5 counterpart)
    best_tcnn = min(
        ((h, count_parameters(build_model("temporal_cnn", 126, 67, hidden=h, dropout=0.2, sequence_length=60))) for h in range(128, 170)),
        key=lambda x: abs(x[1] - count_parameters(tcnn_hgn)),
    )
    best_tr = min(
        ((h, count_parameters(build_model("transformer", 126, 67, hidden=h, dropout=0.2, sequence_length=60))) for h in range(128, 148, 4)),
        key=lambda x: abs(x[1] - count_parameters(tr_hgn)),
    )
    # Also exact zero-padded / duplicated-input projection control (same 266-D input width!)
    tcnn_raw_pad266_params = count_parameters(build_model("temporal_cnn", 266, 67, hidden=128, dropout=0.2, sequence_length=60))
    tr_raw_pad266_params = count_parameters(build_model("transformer", 266, 67, hidden=128, dropout=0.2, sequence_length=60))

    p_tcnn_df = pd.read_csv(ROOT / "TCNN_FIVE_SEED_RESULTS.csv")
    p_tr_df = pd.read_csv(ROOT / "TRANSFORMER_FIVE_SEED_RESULTS.csv")

    def get_5seed(df_s: pd.DataFrame, model_key: str) -> tuple[float, float, float, float]:
        rm = df_s[(df_s["model_key"] == model_key) & (df_s["seed"] == "mean")].iloc[0]
        return float(rm["test_macro_f1"]), float(rm["mobile_macro_f1"]), float(rm["webcam_macro_f1"]), float(rm["cross_device_macro_f1"])

    ctrl_rows = [
        {
            "family": "MATS-Net", "model": "HGN-0 (Raw 126-D)", "status": "completed_1seed", "input_dim": 126, "hidden": 128,
            "params": rows[0]["params"], "param_delta_vs_ref": 0, "pct_delta": 0.0,
            "test_macro_f1": rows[0]["test_macro_f1"], "mobile_macro_f1": rows[0]["mobile_macro_f1"],
            "webcam_macro_f1": rows[0]["webcam_macro_f1"], "cross_device_macro_f1": rows[0]["cross_device_macro_f1"],
            "notes": "Exact parameter match baseline (seed 42)",
        },
        {
            "family": "MATS-Net", "model": "HGN-1 (Wrist-centered 126-D)", "status": "completed_1seed", "input_dim": 126, "hidden": 128,
            "params": rows[1]["params"], "param_delta_vs_ref": 0, "pct_delta": 0.0,
            "test_macro_f1": rows[1]["test_macro_f1"], "mobile_macro_f1": rows[1]["mobile_macro_f1"],
            "webcam_macro_f1": rows[1]["webcam_macro_f1"], "cross_device_macro_f1": rows[1]["cross_device_macro_f1"],
            "notes": "EXACT parameter match vs HGN-0 (+0.2216 Mobile F1, seed 42)",
        },
        {
            "family": "MATS-Net", "model": "HGN-2 (Wrist + Palm scale 126-D)", "status": "completed_1seed", "input_dim": 126, "hidden": 128,
            "params": rows[2]["params"], "param_delta_vs_ref": 0, "pct_delta": 0.0,
            "test_macro_f1": rows[2]["test_macro_f1"], "mobile_macro_f1": rows[2]["mobile_macro_f1"],
            "webcam_macro_f1": rows[2]["webcam_macro_f1"], "cross_device_macro_f1": rows[2]["cross_device_macro_f1"],
            "notes": "EXACT parameter match vs HGN-0 (+0.2747 Mobile F1, seed 42)",
        },
        {
            "family": "Temporal CNN", "model": "raw_tcnn (hidden=128)", "status": "completed_5seed", "input_dim": 126, "hidden": 128,
            "params": count_parameters(tcnn_raw), "param_delta_vs_ref": count_parameters(tcnn_raw) - count_parameters(tcnn_hgn),
            "pct_delta": round(100.0 * (count_parameters(tcnn_raw) - count_parameters(tcnn_hgn)) / count_parameters(tcnn_hgn), 2),
            **dict(zip(["test_macro_f1", "mobile_macro_f1", "webcam_macro_f1", "cross_device_macro_f1"], get_5seed(p_tcnn_df, "raw_tcnn"))),
            "notes": "5-seed mean; 53,760 fewer params than hgn_tcnn",
        },
        {
            "family": "Temporal CNN", "model": "hgn_tcnn (HGN-5, hidden=128)", "status": "completed_5seed", "input_dim": 266, "hidden": 128,
            "params": count_parameters(tcnn_hgn), "param_delta_vs_ref": 0, "pct_delta": 0.0,
            **dict(zip(["test_macro_f1", "mobile_macro_f1", "webcam_macro_f1", "cross_device_macro_f1"], get_5seed(p_tcnn_df, "hgn_tcnn"))),
            "notes": "5-seed mean reference",
        },
        {
            "family": "Temporal CNN", "model": f"PROPOSED raw_tcnn_wide (hidden={best_tcnn[0]})", "status": "proposed_not_run", "input_dim": 126, "hidden": best_tcnn[0],
            "params": best_tcnn[1], "param_delta_vs_ref": best_tcnn[1] - count_parameters(tcnn_hgn),
            "pct_delta": round(100.0 * (best_tcnn[1] - count_parameters(tcnn_hgn)) / count_parameters(tcnn_hgn), 2),
            "test_macro_f1": None, "mobile_macro_f1": None, "webcam_macro_f1": None, "cross_device_macro_f1": None,
            "notes": "Proposed width-matched control (awaiting approval)",
        },
        {
            "family": "Temporal CNN", "model": "PROPOSED raw_tcnn_pad266 (zero-padded 266-D)", "status": "proposed_not_run", "input_dim": 266, "hidden": 128,
            "params": tcnn_raw_pad266_params, "param_delta_vs_ref": tcnn_raw_pad266_params - count_parameters(tcnn_hgn),
            "pct_delta": 0.0,
            "test_macro_f1": None, "mobile_macro_f1": None, "webcam_macro_f1": None, "cross_device_macro_f1": None,
            "notes": "Exact 0-delta input-layer parameter match (awaiting approval)",
        },
        {
            "family": "Transformer", "model": "raw_transformer (hidden=128)", "status": "completed_5seed", "input_dim": 126, "hidden": 128,
            "params": count_parameters(tr_raw), "param_delta_vs_ref": count_parameters(tr_raw) - count_parameters(tr_hgn),
            "pct_delta": round(100.0 * (count_parameters(tr_raw) - count_parameters(tr_hgn)) / count_parameters(tr_hgn), 2),
            **dict(zip(["test_macro_f1", "mobile_macro_f1", "webcam_macro_f1", "cross_device_macro_f1"], get_5seed(p_tr_df, "raw_transformer"))),
            "notes": "5-seed mean; 17,920 fewer params than hgn_transformer",
        },
        {
            "family": "Transformer", "model": "hgn_transformer (HGN-5, hidden=128)", "status": "completed_5seed", "input_dim": 266, "hidden": 128,
            "params": count_parameters(tr_hgn), "param_delta_vs_ref": 0, "pct_delta": 0.0,
            **dict(zip(["test_macro_f1", "mobile_macro_f1", "webcam_macro_f1", "cross_device_macro_f1"], get_5seed(p_tr_df, "hgn_transformer"))),
            "notes": "5-seed mean reference",
        },
        {
            "family": "Transformer", "model": f"PROPOSED raw_transformer_wide (hidden={best_tr[0]})", "status": "proposed_not_run", "input_dim": 126, "hidden": best_tr[0],
            "params": best_tr[1], "param_delta_vs_ref": best_tr[1] - count_parameters(tr_hgn),
            "pct_delta": round(100.0 * (best_tr[1] - count_parameters(tr_hgn)) / count_parameters(tr_hgn), 2),
            "test_macro_f1": None, "mobile_macro_f1": None, "webcam_macro_f1": None, "cross_device_macro_f1": None,
            "notes": "Proposed width-matched control (awaiting approval)",
        },
        {
            "family": "Transformer", "model": "PROPOSED raw_transformer_pad266 (zero-padded 266-D)", "status": "proposed_not_run", "input_dim": 266, "hidden": 128,
            "params": tr_raw_pad266_params, "param_delta_vs_ref": tr_raw_pad266_params - count_parameters(tr_hgn),
            "pct_delta": 0.0,
            "test_macro_f1": None, "mobile_macro_f1": None, "webcam_macro_f1": None, "cross_device_macro_f1": None,
            "notes": "Exact 0-delta input-layer parameter match (awaiting approval)",
        },
    ]
    out_ctrl = ROOT / "PARAMETER_CONTROLLED_COMPARISON.csv"
    pd.DataFrame(ctrl_rows).to_csv(out_ctrl, index=False)
    print(f"Wrote {out_ctrl}")
    print(f"Proposed TCNN wide: hidden={best_tcnn[0]} -> {best_tcnn[1]:,} params (delta={best_tcnn[1]-count_parameters(tcnn_hgn):+,})")
    print(f"Proposed Trans wide: hidden={best_tr[0]} -> {best_tr[1]:,} params (delta={best_tr[1]-count_parameters(tr_hgn):+,})")
    print(f"Exact pad266: TCNN={tcnn_raw_pad266_params:,} (delta=0), Trans={tr_raw_pad266_params:,} (delta=0)")

    # 3. Publication-quality figures (PNG + PDF)
    fig_dir = ROOT / "journal_upgrade" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    inc_df = pd.DataFrame(rows)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))
    x = np.arange(len(order))
    ax1.plot(x, inc_df["mobile_macro_f1"], marker="o", lw=2.3, color="#b83b5e", label="Mobile-67 Macro-F1")
    ax1.plot(x, inc_df["webcam_macro_f1"], marker="s", lw=2.3, color="#1f6f8b", label="Webcam-61 Macro-F1")
    ax1.plot(x, inc_df["cross_device_macro_f1"], marker="D", lw=2.3, color="#2a9d8f", label="External Mean Macro-F1")
    # Highlight exact parameter-matched region HGN-0..HGN-2
    ax1.axvspan(-0.3, 2.3, color="#e9f5db", alpha=0.55, label="Exact 380,900 params")
    ax1.set_xticks(x)
    ax1.set_xticklabels(order, fontsize=9.5)
    ax1.set_ylim(0.42, 0.96)
    ax1.set_ylabel("Macro-F1 (seed 42)", fontsize=10)
    ax1.set_title("HGN Progression (Single-Seed Controlled Ablation)", fontsize=11, fontweight="bold")
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(fontsize=8.2, loc="lower right")

    bar_colors = ["#1f6f8b" if v >= 0 else "#b83b5e" for v in inc_df["delta_mobile_vs_prev"]]
    ax2.bar(x[1:], inc_df["delta_mobile_vs_prev"].iloc[1:], color=bar_colors[1:], edgecolor="#222222", lw=0.7)
    ax2.axhline(0.0, color="#333333", lw=1.0)
    for xi, val in zip(x[1:], inc_df["delta_mobile_vs_prev"].iloc[1:]):
        va = "bottom" if val >= 0 else "top"
        off = 0.006 if val >= 0 else -0.006
        ax2.text(xi, val + off, f"{val:+.3f}", ha="center", va=va, fontsize=8.5, fontweight="bold")
    ax2.set_xticks(x[1:])
    ax2.set_xticklabels(["Wrist\n(H1-H0)", "Palm\n(H2-H1)", "Traj\n(H3-H2)", "Vel\n(H4-H3)", "Pres\n(H5-H4)"], fontsize=8.8)
    ax2.set_ylabel("Δ Mobile-67 Macro-F1 (vs. prev step)", fontsize=10)
    ax2.set_title("Incremental Mobile-67 Contributions (Seed 42)", fontsize=11, fontweight="bold")
    ax2.set_ylim(-0.09, 0.27)
    ax2.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig_phase6_hgn_progression.png", dpi=220, bbox_inches="tight")
    fig.savefig(fig_dir / "fig_phase6_hgn_progression.pdf", bbox_inches="tight")
    plt.close(fig)

    # Figure 2: Parameter count vs Mobile Macro-F1
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    pts = [
        ("HGN-0 (s42)", rows[0]["params"]/1e3, rows[0]["mobile_macro_f1"], "#b83b5e", "o"),
        ("HGN-1 (s42)", rows[1]["params"]/1e3, rows[1]["mobile_macro_f1"], "#e76f51", "o"),
        ("HGN-2 (s42)", rows[2]["params"]/1e3, rows[2]["mobile_macro_f1"], "#2a9d8f", "o"),
        ("HGN-3 (s42)", rows[3]["params"]/1e3, rows[3]["mobile_macro_f1"], "#2a9d8f", "o"),
        ("HGN-4 (s42)", rows[4]["params"]/1e3, rows[4]["mobile_macro_f1"], "#1f6f8b", "o"),
        ("HGN-5 (s42)", rows[5]["params"]/1e3, rows[5]["mobile_macro_f1"], "#1f6f8b", "o"),
        ("Raw TCNN (5s)", count_parameters(tcnn_raw)/1e3, get_5seed(p_tcnn_df, "raw_tcnn")[1], "#b83b5e", "s"),
        ("HGN-5 TCNN (5s)", count_parameters(tcnn_hgn)/1e3, get_5seed(p_tcnn_df, "hgn_tcnn")[1], "#1f6f8b", "s"),
        ("Raw Trans (5s)", count_parameters(tr_raw)/1e3, get_5seed(p_tr_df, "raw_transformer")[1], "#b83b5e", "^"),
        ("HGN-5 Trans (5s)", count_parameters(tr_hgn)/1e3, get_5seed(p_tr_df, "hgn_transformer")[1], "#1f6f8b", "^"),
    ]
    for lbl, px, py, col, mk in pts:
        ax.scatter([px], [py], color=col, marker=mk, s=90, edgecolor="#222222", lw=0.6, zorder=4)
        ax.annotate(lbl, (px, py), textcoords="offset points", xytext=(5, 4), fontsize=7.8)
    ax.set_xlabel("Trainable Parameters (Thousands)", fontsize=10)
    ax.set_ylabel("Mobile-67 Macro-F1", fontsize=10)
    ax.set_title("Parameter Count vs. Mobile-67 Generalization", fontsize=11, fontweight="bold")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig_phase6_params_vs_f1.png", dpi=220, bbox_inches="tight")
    fig.savefig(fig_dir / "fig_phase6_params_vs_f1.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote figures to {fig_dir}.")


if __name__ == "__main__":
    main()
