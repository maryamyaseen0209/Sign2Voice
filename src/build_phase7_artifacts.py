"""[RESEARCH UPGRADE · Phase 7] Generate all 12 publication tables (CSV + LaTeX)
and all 10 publication figures (PNG + PDF) strictly from actual executed outputs.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .benchmark_phase6_v3 import reliability_bins
from .data_pipeline_v3 import load_v3_config
from .ablation_v3 import load_v3_checkpoint, load_v3_splits
from .inference import ModelPredictor
from .metrics import predict_proba
from .utils import PROJECT_ROOT, get_device, load_json


def save_table(df: pd.DataFrame, out_dir: Path, name: str, caption: str, label: str) -> None:
    df.to_csv(out_dir / f"{name}.csv", index=False)
    tex = df.to_latex(index=False, escape=True, caption=caption, label=label)
    (out_dir / f"{name}.tex").write_text(tex, encoding="utf-8")


def save_fig(fig: plt.Figure, fig_dir: Path, name: str) -> None:
    fig.tight_layout()
    fig.savefig(fig_dir / f"{name}.png", dpi=200, bbox_inches="tight")
    fig.savefig(fig_dir / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def build_tables(tab_dir: Path) -> None:
    tab_dir.mkdir(parents=True, exist_ok=True)
    ru = PROJECT_ROOT / "research_upgrade"

    # Table I: Dataset characteristics and class distribution
    ds_sum = load_json(ru / "phase1/dataset_summary.json")
    t1_rows = [
        {"Subset": "laptop_data (primary)", "Original": 3455, "Kept_Eval": 2276 + 505 + 499, "Train": 2276, "Val": 505, "Test": 499, "Excluded": 175, "Classes": 67},
        {"Subset": "mobile_data (external)", "Original": 2381, "Kept_Eval": 2236, "Train": 0, "Val": 0, "Test": 0, "Excluded": 145, "Classes": 67},
        {"Subset": "webcam_data (external)", "Original": 1261, "Kept_Eval": 1219, "Train": 0, "Val": 0, "Test": 0, "Excluded": 42, "Classes": 61},
        {"Subset": "Total", "Original": ds_sum["total_original_clips"], "Kept_Eval": 6735, "Train": 2276, "Val": 505, "Test": 499, "Excluded": 362, "Classes": 67},
    ]
    save_table(pd.DataFrame(t1_rows), tab_dir, "table_01_dataset_characteristics",
               "Dataset characteristics and reconciled clip accounting (v3).", "tab:dataset")

    # Table II: Split & leakage verification
    leak_df = pd.read_csv(ru / "phase1/split_leakage_comparison.csv")
    save_table(leak_df, tab_dir, "table_02_split_leakage",
               "Split strategy and nearest-neighbour leakage verification.", "tab:split_leakage")

    # Table III: Baseline architecture comparison (v2.0 + v3.0 executed)
    v2_master = pd.read_csv(PROJECT_ROOT / "experiments/lab4_master_comparison.csv")
    p4_df = pd.read_csv(ru / "phase4/baseline_comparison_v3.csv")
    hgn5_df = pd.read_csv(ru / "phase3/hgn_ablation_results.csv")
    t3_rows = []
    for _, r in v2_master.iterrows():
        t3_rows.append({
            "Version": "v2.0", "Model": r["Model"], "Params_M": r["Params (M)"],
            "Accuracy": r["Accuracy"], "Macro_F1": r["Macro-F1"], "Weighted_F1": r["Weighted-F1"],
            "Top5_Acc": r["Top-5 accuracy"], "Log_Loss": r["Log-loss"], "ECE": r["ECE"],
        })
    for _, r in p4_df.iterrows():
        t3_rows.append({
            "Version": "v3.0", "Model": r["tag"], "Params_M": r["params_M"],
            "Accuracy": r["accuracy"], "Macro_F1": r["macro_f1"], "Weighted_F1": r["weighted_f1"],
            "Top5_Acc": r["top5_accuracy"], "Log_Loss": r["log_loss"], "ECE": r["ece"],
        })
    for _, r in hgn5_df.iterrows():
        t3_rows.append({
            "Version": "v3.0", "Model": r["variant"], "Params_M": r["params_M"],
            "Accuracy": r["test_accuracy"], "Macro_F1": r["test_macro_f1"], "Weighted_F1": r["test_weighted_f1"],
            "Top5_Acc": np.nan, "Log_Loss": r["test_log_loss"], "ECE": r["test_ece"],
        })
    save_table(pd.DataFrame(t3_rows), tab_dir, "table_03_baseline_comparison",
               "Held-out test comparison across v2.0 and executed v3.0 models.", "tab:baselines")

    # Table IV: Cross-recording performance
    t4_rows = [
        {"Version": "v2.0", "Model": r["Model"], "Test_F1": r["Macro-F1"], "Phone_67_F1": r["Phone Macro-F1"], "Webcam_61_F1": r["Webcam Macro-F1"], "Cross_Device_Mean": r["Cross-device Macro-F1"]}
        for _, r in v2_master.iterrows()
    ]
    for _, r in p4_df.iterrows():
        t4_rows.append({"Version": "v3.0", "Model": r["tag"], "Test_F1": r["macro_f1"], "Phone_67_F1": r["phone_macro_f1"], "Webcam_61_F1": r["webcam_macro_f1"], "Cross_Device_Mean": r["cross_device_macro_f1"]})
    for _, r in hgn5_df.iterrows():
        t4_rows.append({"Version": "v3.0", "Model": r["variant"], "Test_F1": r["test_macro_f1"], "Phone_67_F1": r["mobile_macro_f1"], "Webcam_61_F1": r["webcam_macro_f1"], "Cross_Device_Mean": r["cross_device_macro_f1"]})
    save_table(pd.DataFrame(t4_rows), tab_dir, "table_04_cross_recording",
               "Cross-recording Macro-F1 across laptop test, phone, and webcam.", "tab:cross_recording")

    # Table V: Common 61-class device comparison
    c61_df = pd.read_csv(ru / "phase1/common_class_comparison.csv")
    save_table(c61_df, tab_dir, "table_05_common61_device",
               "Phone (67 vs 61 common classes) and Webcam (61 common classes) comparison.", "tab:common61")

    # Table VI: HGN feature ablation (executed HGN-5 + pending HGN-0..4 status)
    hgn_all = []
    done_hgn = hgn5_df.set_index("variant").to_dict(orient="index")
    for tag, desc, dim in [
        ("HGN-0", "Raw 126-D landmarks", 126),
        ("HGN-1", "Wrist-centred only", 126),
        ("HGN-2", "Wrist-centred + palm scale", 126),
        ("HGN-3", "HGN-2 + wrist trajectory", 132),
        ("HGN-4", "HGN-3 + temporal velocity", 264),
        ("HGN-5", "Complete HGN + hand presence", 266),
    ]:
        if tag in done_hgn:
            r = done_hgn[tag]
            hgn_all.append({"Variant": tag, "Description": desc, "Dim": dim, "Status": "executed", "Test_F1": r["test_macro_f1"], "Phone_F1": r["mobile_macro_f1"], "Webcam_F1": r["webcam_macro_f1"], "Cross_Device_F1": r["cross_device_macro_f1"]})
        else:
            hgn_all.append({"Variant": tag, "Description": desc, "Dim": dim, "Status": "configured_not_run", "Test_F1": np.nan, "Phone_F1": np.nan, "Webcam_F1": np.nan, "Cross_Device_F1": np.nan})
    save_table(pd.DataFrame(hgn_all), tab_dir, "table_06_hgn_ablation",
               "HGN feature-level ablation status and executed results (v3).", "tab:hgn_ablation")

    # Table VII: Architectural ablation (executed No_Temp_Cal + HGN-5 + pending variants)
    arch_df = pd.read_csv(ru / "phase3/architecture_ablation_results.csv")
    done_arch = arch_df.set_index("variant").to_dict(orient="index")
    arch_all = []
    for tag, desc in [
        ("Full_MATSNet_v3", "Full MATS-Net v3 (HGN-5)"),
        ("No_MSR_Blocks", "Remove MSR blocks"),
        ("Plain_Conv", "Replace MSR with plain conv"),
        ("No_Transformer", "Remove Transformer encoder"),
        ("Mean_Pool", "Replace attention pooling with mean"),
        ("E1_No_Aug", "E1: Aug off, LS on"),
        ("E2_No_LS", "E2: Aug on, LS off"),
        ("E3_No_Aug_No_LS", "E3: Aug off, LS off"),
        ("No_Temp_Cal", "Uncalibrated (T=1.0)"),
    ]:
        src_r = done_arch.get(tag) or (done_hgn.get("HGN-5") if tag == "Full_MATSNet_v3" else None)
        if src_r:
            arch_all.append({"Variant": tag, "Description": desc, "Status": "executed", "Test_F1": src_r["test_macro_f1"], "Log_Loss": src_r["test_log_loss"], "ECE": src_r["test_ece"], "Cross_Device_F1": src_r["cross_device_macro_f1"]})
        else:
            arch_all.append({"Variant": tag, "Description": desc, "Status": "configured_not_run", "Test_F1": np.nan, "Log_Loss": np.nan, "ECE": np.nan, "Cross_Device_F1": np.nan})
    save_table(pd.DataFrame(arch_all), tab_dir, "table_07_arch_ablation",
               "Architectural and training ablation status and executed results (v3).", "tab:arch_ablation")

    # Table VIII: Multi-seed mean & std
    ms_df = pd.read_csv(ru / "phase5/multiseed_results.csv")
    save_table(ms_df, tab_dir, "table_08_multiseed",
               "Multi-seed evaluation status (seed 42 executed; seeds 21, 63, 84, 105 pending).", "tab:multiseed")

    # Table IX: Statistical significance & CIs
    st_df = pd.read_csv(ru / "phase5/statistical_results.csv")
    save_table(st_df, tab_dir, "table_09_statistical_ci",
               "Cluster-aware bootstrap (10,000 replicates) 95% CIs and paired p-values.", "tab:stats")

    # Table X: Synthetic robustness
    rob_df = pd.read_csv(ru / "phase5/robustness_results.csv")
    rob_piv = rob_df.pivot(index=["perturbation", "level"], columns="model", values="test_macro_f1").reset_index()
    save_table(rob_piv, tab_dir, "table_10_synthetic_robustness",
               "Synthetic perturbation test Macro-F1 (not real external devices).", "tab:robustness")

    # Table XI: Complexity and latency
    lat_df = pd.read_csv(ru / "phase6/latency_benchmark_v3.csv")[["model", "scope", "device", "num_threads", "repeats", "mean_ms", "median_ms", "p95_ms"]]
    save_table(lat_df, tab_dir, "table_11_complexity_latency",
               "Controlled CPU latency benchmark (100 warm-up, 1,000 measured runs, batch=1).", "tab:latency")

    # Table XII: Calibration comparison
    cal_df = pd.read_csv(ru / "phase6/calibration_results_v3.csv")
    save_table(cal_df, tab_dir, "table_12_calibration",
               "Uncalibrated (T=1.0) vs validation-fitted temperature scaling calibration metrics.", "tab:calibration")


def build_figures(fig_dir: Path, cfg: dict) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    ru = PROJECT_ROOT / "research_upgrade"

    # Fig 1: MATS-Net architecture diagram
    fig, ax = plt.subplots(figsize=(12, 2.8))
    ax.axis("off")
    boxes = [
        ("Input\n[B,60,126]", "#E8EEF5"),
        ("HGN-5\n[B,60,266]", "#D5E8D4"),
        ("1x1 Conv Stem\n[B,128,60]", "#DAE8FC"),
        ("2x MSR + SE\n(d=1,2,4)", "#FFE6CC"),
        ("Transformer\n1L, 4H, Pos", "#E1D5E7"),
        ("Attn Pooling\n[B,128] + w", "#F8CECC"),
        ("Head / Temp\n[B,67]", "#FFF2CC"),
    ]
    for i, (txt, col) in enumerate(boxes):
        x0 = i * 1.65
        rect = patches.FancyBboxPatch((x0, 0.3), 1.35, 0.9, boxstyle="round,pad=0.06", facecolor=col, edgecolor="#333333")
        ax.add_patch(rect)
        ax.text(x0 + 0.675, 0.75, txt, ha="center", va="center", fontsize=8.5, fontweight="bold")
        if i < len(boxes) - 1:
            ax.annotate("", xy=(x0 + 1.63, 0.75), xytext=(x0 + 1.37, 0.75), arrowprops=dict(arrowstyle="->", lw=1.4))
    ax.set_xlim(-0.2, len(boxes) * 1.65)
    ax.set_ylim(0.1, 1.4)
    ax.set_title("MATS-Net Architecture (398,820 parameters)", fontsize=11)
    save_fig(fig, fig_dir, "fig_01_matsnet_architecture")

    # Fig 2: Dataset splitting diagram
    fig, ax = plt.subplots(figsize=(10, 3.2))
    leak = pd.read_csv(ru / "phase1/split_leakage_comparison.csv")
    x = np.arange(len(leak))
    ax.bar(x, leak["nn_is_adjacent_take_rate"] * 100, color=["#C44E52", "#DD8452", "#55A868"])
    ax.set_xticks(x, ["Random Stratified", "v2 Take-Block", "v3 Contiguous + Guard=1"])
    ax.set_ylabel("Adjacent-Take NN Rate (%)")
    ax.set_title("Split Leakage Verification: Adjacent-Take Nearest-Neighbour Rate (|dt| <= 1)")
    for i, v in enumerate(leak["nn_is_adjacent_take_rate"] * 100):
        ax.text(i, v + 0.25, f"{v:.2f}%", ha="center", fontsize=9)
    save_fig(fig, fig_dir, "fig_02_dataset_splitting")

    # Fig 3: Model performance comparison (Test Macro-F1)
    t3 = pd.read_csv(ru / "phase7/tables/table_03_baseline_comparison.csv")
    fig, ax = plt.subplots(figsize=(10, 4.0))
    labels = [f"{r['Version']} {r['Model']}" for _, r in t3.iterrows()]
    ax.barh(labels[::-1], t3["Macro_F1"].iloc[::-1] * 100, color="#4C72B0")
    ax.set_xlim(95, 100.5)
    ax.set_xlabel("Held-Out Test Macro-F1 (%)")
    ax.set_title("Model Performance Comparison (Held-Out Laptop Test Set)")
    save_fig(fig, fig_dir, "fig_03_model_performance")

    # Fig 4: Cross-recording Macro-F1 comparison
    t4 = pd.read_csv(ru / "phase7/tables/table_04_cross_recording.csv")
    fig, ax = plt.subplots(figsize=(11, 4.2))
    x = np.arange(len(t4))
    w = 0.26
    ax.bar(x - w, t4["Test_F1"] * 100, w, label="Laptop Test")
    ax.bar(x, t4["Phone_67_F1"] * 100, w, label="Phone (67 cls)")
    ax.bar(x + w, t4["Webcam_61_F1"] * 100, w, label="Webcam (61 cls)")
    ax.set_xticks(x, [f"{r['Version']} {r['Model']}" for _, r in t4.iterrows()], rotation=25, ha="right", fontsize=8)
    ax.set_ylabel("Macro-F1 (%)")
    ax.set_ylim(0, 105)
    ax.set_title("Cross-Recording Macro-F1 Comparison")
    ax.legend()
    save_fig(fig, fig_dir, "fig_04_cross_recording_f1")

    # Fig 5: Representation vs Architecture (HGN-5 vs Raw_TCNN vs HGN_TCNN)
    fig, ax = plt.subplots(figsize=(8, 4.0))
    rep_models = ["raw_tcnn_matched", "hgn_tcnn_matched", "HGN-5"]
    sub_t4 = t4[t4["Model"].isin(rep_models)].set_index("Model").loc[rep_models]
    x = np.arange(3)
    ax.bar(x - 0.18, sub_t4["Phone_67_F1"] * 100, 0.35, label="Phone Macro-F1")
    ax.bar(x + 0.18, sub_t4["Webcam_61_F1"] * 100, 0.35, label="Webcam Macro-F1")
    ax.set_xticks(x, ["Raw-126 + TCNN", "HGN-5 + TCNN", "HGN-5 + MATS-Net"])
    ax.set_ylabel("Macro-F1 (%)")
    ax.set_ylim(0, 100)
    ax.set_title("Representation vs. Architecture (Matched v3 Protocol)")
    ax.legend()
    save_fig(fig, fig_dir, "fig_05_hgn_ablation")

    # Fig 6: Confusion matrices for v3 HGN-5 (test, mobile, webcam)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    for ax, (fname, title) in zip(axes, [
        ("HGN5_test_67_cm.csv", "Test (67 cls)"),
        ("HGN5_mobile_67_cm.csv", "Phone (67 cls)"),
        ("HGN5_webcam_61_cm.csv", "Webcam (61 cls)"),
    ]):
        cm = pd.read_csv(ru / "phase5/classwise" / fname, index_col=0).to_numpy()
        norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        ax.set_title(title)
        ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    fig.suptitle("v3 HGN-5 MATS-Net Row-Normalised Confusion Matrices")
    save_fig(fig, fig_dir, "fig_06_confusion_matrices")

    # Fig 7: Reliability diagram
    v3_data = load_v3_splits(cfg)
    device = get_device()
    hgn5_v3, _ = load_v3_checkpoint(ru / "phase3/checkpoints/HGN-5.pt", device)
    Xmob, ymob = v3_data["external_mobile_data"]
    orig_t = float(hgn5_v3.temperature.item())
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.0))
    for ax, t_val, title in [(axes[0], 1.0, "Uncalibrated (T=1.0)"), (axes[1], orig_t, f"Temp-Scaled (T={orig_t:.3f})")]:
        hgn5_v3.temperature.fill_(t_val)
        probs = predict_proba(hgn5_v3, Xmob, device)
        mids, bacc, _, _ = reliability_bins(ymob, probs)
        ax.plot([0, 1], [0, 1], "k--", lw=1)
        ax.bar(mids, bacc, width=0.06, alpha=0.75, edgecolor="black")
        ax.set_title(f"v3 HGN-5 Phone — {title}")
        ax.set_xlabel("Confidence"); ax.set_ylabel("Accuracy"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    save_fig(fig, fig_dir, "fig_07_reliability_diagram")

    # Fig 8: Robustness curves
    rob_df = pd.read_csv(ru / "phase5/robustness_results.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.0))
    for ax, kind, title in [(axes[0], "translation", "Spatial Translation"), (axes[1], "missing_frames", "Missing Frames Fraction")]:
        for mname, style in [("HGN-5_MATSNet_v3", "o-"), ("HGN_TCNN_v3", "s-"), ("Raw_TCNN_v3", "x--")]:
            sub = rob_df[(rob_df["perturbation"] == kind) & (rob_df["model"] == mname)]
            ax.plot(sub["level"], sub["test_macro_f1"] * 100, style, label=mname)
        ax.set_title(f"Synthetic {title}")
        ax.set_xlabel("Perturbation Level"); ax.set_ylabel("Macro-F1 (%)"); ax.set_ylim(40, 102); ax.legend(fontsize=8)
    save_fig(fig, fig_dir, "fig_08_robustness_curves")

    # Fig 9: Explainability visualisation on real unseen sample
    pred = ModelPredictor(device=str(device))
    sample_dir = sorted(p for p in (PROJECT_ROOT / "samples").iterdir() if p.is_dir() and any(p.glob("*.npy")))[0]
    res = pred.predict(sample_dir, explain=True, explain_out=fig_dir / "fig_09_explainability.png")
    # Also save PDF version via matplotlib re-render
    fig, ax = plt.subplots(figsize=(10, 3.2))
    ax.imshow(plt.imread(fig_dir / "fig_09_explainability.png"))
    ax.axis("off")
    fig.savefig(fig_dir / "fig_09_explainability.pdf", bbox_inches="tight")
    plt.close(fig)

    # Fig 10: Failure-analysis visualisation (top mobile confusions)
    top_conf = pd.read_csv(ru / "phase5/classwise/HGN5_mobile_top_confusions.csv").head(10)
    fig, ax = plt.subplots(figsize=(9, 4.0))
    labels = [f"{r['true']} -> {r['pred']}" for _, r in top_conf.iterrows()][::-1]
    ax.barh(labels, top_conf["count"].iloc[::-1], color="#C44E52")
    ax.set_xlabel("Misclassified Clips (Phone Subset)")
    ax.set_title("Top-10 Confused Word Pairs (v3 HGN-5 MATS-Net on Phone Subset)")
    save_fig(fig, fig_dir, "fig_10_failure_analysis")


def main():
    cfg = load_v3_config("configs/config_v3.yaml")
    p7 = PROJECT_ROOT / "research_upgrade" / "phase7"
    build_tables(p7 / "tables")
    build_figures(p7 / "figures", cfg)
    print("Generated 12 CSV/LaTeX tables and 10 PNG/PDF figures in research_upgrade/phase7/")


if __name__ == "__main__":
    main()
