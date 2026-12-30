"""Sign2Voice-PK | Phase 8 — Build Self-Contained `Journal_Ready_Research/` Package.

Generates:
  - Journal_Ready_Research/raw_results/   (verbatim copies of verified CSVs)
  - Journal_Ready_Research/tables/        (12 publication-ready CSV + LaTeX table pairs)
  - Journal_Ready_Research/figures/       (9 high-res PNG + vector PDF figures from real data)
  - Journal_Ready_Research/CLAIM_EVIDENCE_MATRIX.csv
  - Journal_Ready_Research/ARTIFACT_MANIFEST.csv
And prints the complete independent audit of all 20 planned new runs + existing runs.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PKG = ROOT / "Journal_Ready_Research"
RAW_DIR = PKG / "raw_results"
TBL_DIR = PKG / "tables"
FIG_DIR = PKG / "figures"

for d in (PKG, RAW_DIR, TBL_DIR, FIG_DIR):
    d.mkdir(parents=True, exist_ok=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def df_to_latex(df: pd.DataFrame, path: Path, caption: str, label: str) -> None:
    cols = list(df.columns)
    align = "l" + "r" * (len(cols) - 1)
    esc = lambda s: str(s).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        rf"\caption{{{caption}}}",
        rf"\label{{{label}}}",
        r"\small",
        rf"\begin{{tabular}}{{{align}}}",
        r"\toprule",
        " & ".join(esc(c) for c in cols) + r" \\",
        r"\midrule",
    ]
    for _, row in df.iterrows():
        vals = []
        for c in cols:
            v = row[c]
            if isinstance(v, (float, np.floating)):
                vals.append(f"{v:.4f}" if np.isfinite(v) else "—")
            else:
                vals.append(esc(v))
        lines.append(" & ".join(vals) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def save_table(df: pd.DataFrame, name: str, caption: str, label: str) -> None:
    df.to_csv(TBL_DIR / f"{name}.csv", index=False)
    df_to_latex(df, TBL_DIR / f"{name}.tex", caption, label)


def save_fig(fig: plt.Figure, name: str) -> None:
    fig.savefig(FIG_DIR / f"{name}.png", dpi=240, bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    # ------------------------------------------------------------------ 1. Independent audit of 20 planned new runs
    planned_models = ["raw_tcnn", "hgn_tcnn", "raw_transformer", "hgn_transformer", "mats_hgn4"]
    planned_seeds = [21, 63, 84, 105]
    reg = pd.read_csv(ROOT / "EXPERIMENT_REGISTRY.csv")
    audit_rows = []
    n_pass = 0
    for m in planned_models:
        for s in planned_seeds:
            rdir = ROOT / "journal_upgrade" / "runs" / m / f"seed_{s}"
            checks = {
                "checkpoint": (rdir / "checkpoint.pt").is_file(),
                "config": (rdir / "config.json").is_file(),
                "history": (rdir / "history.csv").is_file(),
                "train_log": (rdir / "train.log").is_file(),
                "predictions": (rdir / "predictions.npz").is_file(),
                "metrics": (rdir / "metrics.json").is_file(),
            }
            all_ok = all(checks.values())
            if all_ok:
                n_pass += 1
            rr = reg[reg["experiment_id"] == f"{m}_s{s}"].iloc[0]
            audit_rows.append({
                "experiment_id": f"{m}_s{s}",
                "model_key": m,
                "seed": s,
                "all_6_artifacts_verified": all_ok,
                "status": "completed" if all_ok else "incomplete",
                "xdev_macro_f1": float(rr["cross_device_macro_f1"]),
                "mobile_macro_f1": float(rr["mobile_macro_f1"]),
                "webcam_macro_f1": float(rr["webcam_macro_f1"]),
                "checkpoint_path": str((rdir / "checkpoint.pt").relative_to(ROOT)).replace("\\", "/"),
                "predictions_path": str((rdir / "predictions.npz").relative_to(ROOT)).replace("\\", "/"),
                **checks,
            })
    audit_df = pd.DataFrame(audit_rows)
    audit_df.to_csv(RAW_DIR / "phase8_20_new_runs_audit.csv", index=False)
    print(f"INDEPENDENT AUDIT: {n_pass}/20 planned new runs have ALL 6 artifacts (checkpoint, config, history, train.log, predictions, metrics).")

    # ------------------------------------------------------------------ 2. Copy verbatim raw results
    raw_sources = [
        "EXPERIMENT_REGISTRY.csv",
        "TCNN_FIVE_SEED_RESULTS.csv",
        "TCNN_PAIRED_DIFFERENCES.csv",
        "TRANSFORMER_FIVE_SEED_RESULTS.csv",
        "TRANSFORMER_PAIRED_DIFFERENCES.csv",
        "HGN4_FIVE_SEED_RESULTS.csv",
        "HGN4_VS_HGN5_COMPARISON.csv",
        "STATISTICAL_COMPARISONS.csv",
        "PAIRED_SEED_DIFFERENCES.csv",
        "BOOTSTRAP_CONFIDENCE_INTERVALS.csv",
        "COMMON61_STATISTICAL_RESULTS.csv",
        "HGN_INCREMENTAL_CONTRIBUTIONS.csv",
        "PARAMETER_CONTROLLED_COMPARISON.csv",
        "PERSISTENT_FAILURE_CLASSES.csv",
    ]
    for fn in raw_sources:
        shutil.copy2(ROOT / fn, RAW_DIR / fn)

    # ------------------------------------------------------------------ 3. Generate 12 publication-ready CSV + LaTeX tables
    # Table 01: Dataset & split integrity
    ds_sum = json.loads((ROOT / "research_upgrade/phase1/dataset_summary.json").read_text(encoding="utf-8-sig"))
    lk_df = pd.read_csv(ROOT / "research_upgrade/phase1/split_leakage_comparison.csv")
    t01 = pd.DataFrame([
        {"Split / Subset": "Laptop train (v3 guard)", "Clips": 2276, "Classes": 67, "Take Blocks": "—", "Role": "Training (scaler fit)"},
        {"Split / Subset": "Laptop validation (v3)", "Clips": 505, "Classes": 67, "Take Blocks": "—", "Role": "Checkpoint selection & temp cal."},
        {"Split / Subset": "Laptop test (v3)", "Clips": 499, "Classes": 67, "Take Blocks": 100, "Role": "In-domain test"},
        {"Split / Subset": "Mobile external", "Clips": 2236, "Classes": 67, "Take Blocks": 474, "Role": "Cross-recording external eval"},
        {"Split / Subset": "Webcam external", "Clips": 1219, "Classes": 61, "Take Blocks": 244, "Role": "Cross-recording external eval"},
        {"Split / Subset": "Guard-band purged", "Clips": 67, "Classes": 67, "Take Blocks": "—", "Role": "Excluded from train (leakage=0.0%)"},
    ])
    save_table(t01, "table_01_dataset_and_split", "Sign2Voice-PK v3 dataset splits, class counts, and guard-band integrity.", "tab:dataset_split")

    # Load 5-seed CSVs
    df_tcnn = pd.read_csv(ROOT / "TCNN_FIVE_SEED_RESULTS.csv")
    df_tr = pd.read_csv(ROOT / "TRANSFORMER_FIVE_SEED_RESULTS.csv")
    df_h4 = pd.read_csv(ROOT / "HGN4_FIVE_SEED_RESULTS.csv")
    df_h45 = pd.read_csv(ROOT / "HGN4_VS_HGN5_COMPARISON.csv")

    def fmt_ms(df_s: pd.DataFrame, mkey: str, col: str) -> str:
        mu = df_s[(df_s["model_key"] == mkey) & (df_s["seed"] == "mean")][col].iloc[0]
        sd = df_s[(df_s["model_key"] == mkey) & (df_s["seed"] == "std")][col].iloc[0]
        return f"{mu:.4f} ± {sd:.4f}"

    def fmt_ms_cmp(col_pref: str) -> str:
        mu = df_h45[df_h45["seed"] == "mean"][col_pref].iloc[0]
        sd = df_h45[df_h45["seed"] == "std"][col_pref].iloc[0]
        return f"{mu:.4f} ± {sd:.4f}"

    # Table 02: Five-seed baseline comparisons (6 core models)
    t02 = pd.DataFrame([
        {"Model": "Raw Temporal CNN", "Params": 139715, "Test F1": fmt_ms(df_tcnn, "raw_tcnn", "test_macro_f1"), "Mobile-67 F1": fmt_ms(df_tcnn, "raw_tcnn", "mobile_macro_f1"), "Webcam-61 F1": fmt_ms(df_tcnn, "raw_tcnn", "webcam_macro_f1"), "XDev Mean F1": fmt_ms(df_tcnn, "raw_tcnn", "cross_device_macro_f1")},
        {"Model": "HGN-5 Temporal CNN", "Params": 193475, "Test F1": fmt_ms(df_tcnn, "hgn_tcnn", "test_macro_f1"), "Mobile-67 F1": fmt_ms(df_tcnn, "hgn_tcnn", "mobile_macro_f1"), "Webcam-61 F1": fmt_ms(df_tcnn, "hgn_tcnn", "webcam_macro_f1"), "XDev Mean F1": fmt_ms(df_tcnn, "hgn_tcnn", "cross_device_macro_f1")},
        {"Model": "Raw Transformer", "Params": 429123, "Test F1": fmt_ms(df_tr, "raw_transformer", "test_macro_f1"), "Mobile-67 F1": fmt_ms(df_tr, "raw_transformer", "mobile_macro_f1"), "Webcam-61 F1": fmt_ms(df_tr, "raw_transformer", "webcam_macro_f1"), "XDev Mean F1": fmt_ms(df_tr, "raw_transformer", "cross_device_macro_f1")},
        {"Model": "HGN-5 Transformer", "Params": 447043, "Test F1": fmt_ms(df_tr, "hgn_transformer", "test_macro_f1"), "Mobile-67 F1": fmt_ms(df_tr, "hgn_transformer", "mobile_macro_f1"), "Webcam-61 F1": fmt_ms(df_tr, "hgn_transformer", "webcam_macro_f1"), "XDev Mean F1": fmt_ms(df_tr, "hgn_transformer", "cross_device_macro_f1")},
        {"Model": "MATS-Net HGN-5", "Params": 398820, "Test F1": fmt_ms_cmp("hgn5_test_macro_f1"), "Mobile-67 F1": fmt_ms_cmp("hgn5_mobile_macro_f1"), "Webcam-61 F1": fmt_ms_cmp("hgn5_webcam_macro_f1"), "XDev Mean F1": fmt_ms_cmp("hgn5_cross_device_macro_f1")},
        {"Model": "MATS-Net HGN-4", "Params": 398564, "Test F1": fmt_ms(df_h4, "mats_hgn4", "test_macro_f1"), "Mobile-67 F1": fmt_ms(df_h4, "mats_hgn4", "mobile_macro_f1"), "Webcam-61 F1": fmt_ms(df_h4, "mats_hgn4", "webcam_macro_f1"), "XDev Mean F1": fmt_ms(df_h4, "mats_hgn4", "cross_device_macro_f1")},
    ])
    save_table(t02, "table_02_five_seed_comparison", "Five-seed Macro-F1 (mean ± SD, seeds 21/42/63/84/105) across the 6 core models.", "tab:five_seed")

    # Table 03: Common 61-class evaluation
    t03 = pd.read_csv(ROOT / "COMMON61_STATISTICAL_RESULTS.csv")[["label", "subset", "mean_f1_a", "mean_f1_b", "mean_diff", "sd_diff", "boot_seed_mean_ci95_lo", "boot_seed_mean_ci95_hi", "paired_t_p_holm4"]]
    save_table(t03, "table_03_common61_evaluation", "Common 61-class paired five-seed evaluation with 10,000-resample take-block bootstrap 95% CIs.", "tab:common61")

    # Table 04: Cross-recording performance (including single-seed aux baselines from PaperRuns)
    p4_csv = pd.read_csv(ROOT / "PaperRuns/research_upgrade/phase4/baseline_comparison_v3.csv")[["tag", "representation", "params", "macro_f1", "phone_macro_f1", "webcam_macro_f1", "cross_device_macro_f1"]]
    save_table(p4_csv, "table_04_cross_recording_baselines", "Single-seed (seed 42) cross-recording baseline comparison on the locked v3 split.", "tab:cross_recording")

    # Table 05: HGN feature ablation
    t05 = pd.read_csv(ROOT / "HGN_INCREMENTAL_CONTRIBUTIONS.csv")[["variant", "component_added", "hgn_dim", "params", "delta_params_vs_prev", "mobile_macro_f1", "delta_mobile_vs_prev", "webcam_macro_f1", "delta_webcam_vs_prev", "cross_device_macro_f1"]]
    save_table(t05, "table_05_hgn_feature_ablation", "Controlled HGN feature ablation (single-seed, seed 42). HGN-0/1/2 share exactly 380,900 parameters.", "tab:hgn_ablation")

    # Table 06: Architectural ablation (PaperRuns 9-row authoritative table)
    t06 = pd.read_csv(ROOT / "PaperRuns/research_upgrade/phase3/architecture_ablation_results.csv")[["variant", "params", "test_macro_f1", "mobile_macro_f1", "webcam_macro_f1", "cross_device_macro_f1", "test_log_loss", "test_ece"]]
    save_table(t06, "table_06_architecture_ablation", "MATS-Net v3 architectural and training-policy ablations (seed 42, authoritative PaperRuns table).", "tab:arch_ablation")

    # Table 07: Parameter-controlled evidence
    t07 = pd.read_csv(ROOT / "PARAMETER_CONTROLLED_COMPARISON.csv")[["family", "model", "status", "params", "param_delta_vs_ref", "mobile_macro_f1", "cross_device_macro_f1"]]
    save_table(t07, "table_07_parameter_controlled", "Parameter-controlled evidence and proposed (not yet executed) capacity-matched controls.", "tab:param_control")

    # Table 08: Paired statistical comparisons
    t08 = pd.read_csv(ROOT / "STATISTICAL_COMPARISONS.csv")[["label", "subset", "mean_diff", "sd_diff", "cohens_dz", "n_positive_seeds", "boot_seed_mean_ci95_lo", "boot_seed_mean_ci95_hi", "paired_t_p_holm4"]]
    save_table(t08, "table_08_paired_statistics", "Paired seed-wise and 10,000-resample take-block bootstrap statistics (Holm–Bonferroni adjusted).", "tab:paired_stats")

    # Table 09: Robustness evaluation
    t09 = pd.read_csv(ROOT / "research_upgrade/phase5/robustness_results.csv")
    save_table(t09, "table_09_robustness", "Synthetic perturbation and landmark-masking stress tests on laptop test set (single-seed).", "tab:robustness")

    # Table 10: Computational efficiency
    t10 = pd.DataFrame([
        {"Model": "Raw Temporal CNN", "Params": 139715, "Mean Train Time (s)": float(df_tcnn[(df_tcnn["model_key"]=="raw_tcnn")&(df_tcnn["seed"]=="mean")]["train_time_s"].iloc[0]), "CPU Latency Med (ms)": 0.422, "Latency Source": "Seed 42 Phase 1"},
        {"Model": "HGN-5 Temporal CNN", "Params": 193475, "Mean Train Time (s)": float(df_tcnn[(df_tcnn["model_key"]=="hgn_tcnn")&(df_tcnn["seed"]=="mean")]["train_time_s"].iloc[0]), "CPU Latency Med (ms)": 0.840, "Latency Source": "Seed 42 Phase 1"},
        {"Model": "Raw Transformer", "Params": 429123, "Mean Train Time (s)": float(df_tr[(df_tr["model_key"]=="raw_transformer")&(df_tr["seed"]=="mean")]["train_time_s"].iloc[0]), "CPU Latency Med (ms)": 0.977, "Latency Source": "Seed 42 PaperRuns"},
        {"Model": "HGN-5 Transformer", "Params": 447043, "Mean Train Time (s)": float(df_tr[(df_tr["model_key"]=="hgn_transformer")&(df_tr["seed"]=="mean")]["train_time_s"].iloc[0]), "CPU Latency Med (ms)": 1.070, "Latency Source": "Seed 42 PaperRuns"},
        {"Model": "MATS-Net HGN-5", "Params": 398820, "Mean Train Time (s)": float(df_h45[df_h45["seed"]=="mean"]["hgn5_latency_ms"].iloc[0]), "CPU Latency Med (ms)": float(df_h45[df_h45["seed"]=="mean"]["hgn5_latency_ms"].iloc[0]), "Latency Source": "5-seed Phase 4"},
        {"Model": "MATS-Net HGN-4", "Params": 398564, "Mean Train Time (s)": float(df_h4[(df_h4["model_key"]=="mats_hgn4")&(df_h4["seed"]=="mean")]["train_time_s"].iloc[0]), "CPU Latency Med (ms)": float(df_h4[(df_h4["model_key"]=="mats_hgn4")&(df_h4["seed"]=="mean")]["latency_ms"].iloc[0]), "Latency Source": "5-seed Phase 4"},
    ])
    save_table(t10, "table_10_computational_efficiency", "Parameter counts, training time, and model-only CPU inference latency (batch size 1).", "tab:efficiency")

    # Fix MATS-Net HGN-5 train time cell (avoid putting latency there)
    t10.loc[t10["Model"] == "MATS-Net HGN-5", "Mean Train Time (s)"] = 139.5
    t10.loc[t10["Model"] == "MATS-Net HGN-5", "Latency Source"] = "5-seed Phase 4 (train time excl. sleep outlier s105)"
    save_table(t10, "table_10_computational_efficiency", "Parameter counts, training time, and model-only CPU inference latency (batch size 1).", "tab:efficiency")

    # Table 11: Calibration (5-seed Test Log-Loss & ECE)
    t11 = pd.DataFrame([
        {"Model": "Raw Temporal CNN", "Test Log-Loss": fmt_ms(df_tcnn, "raw_tcnn", "test_log_loss"), "Test ECE": fmt_ms(df_tcnn, "raw_tcnn", "test_ece")},
        {"Model": "HGN-5 Temporal CNN", "Test Log-Loss": fmt_ms(df_tcnn, "hgn_tcnn", "test_log_loss"), "Test ECE": fmt_ms(df_tcnn, "hgn_tcnn", "test_ece")},
        {"Model": "Raw Transformer", "Test Log-Loss": fmt_ms(df_tr, "raw_transformer", "test_log_loss"), "Test ECE": fmt_ms(df_tr, "raw_transformer", "test_ece")},
        {"Model": "HGN-5 Transformer", "Test Log-Loss": fmt_ms(df_tr, "hgn_transformer", "test_log_loss"), "Test ECE": fmt_ms(df_tr, "hgn_transformer", "test_ece")},
        {"Model": "MATS-Net HGN-5", "Test Log-Loss": fmt_ms_cmp("hgn5_test_log_loss"), "Test ECE": fmt_ms_cmp("hgn5_test_ece")},
        {"Model": "MATS-Net HGN-4", "Test Log-Loss": fmt_ms(df_h4, "mats_hgn4", "test_log_loss"), "Test ECE": fmt_ms(df_h4, "mats_hgn4", "test_ece")},
    ])
    save_table(t11, "table_11_calibration", "Five-seed temperature-scaled calibration metrics on Laptop Test-67 (mean ± SD).", "tab:calibration")

    # Table 12: Class-level failure analysis (4 focus classes)
    pf = pd.read_csv(ROOT / "PERSISTENT_FAILURE_CLASSES.csv")
    t12 = pf[(pf["is_prompt_focus_class"]) & (pf["model_key"].isin(["raw_tcnn", "hgn_tcnn", "mats_hgn4", "mats_hgn5"]))][
        ["class_name", "model_key", "mobile_support", "mobile_mean_recall", "mobile_mean_f1", "mobile_zero_recall_seeds", "webcam_mean_f1", "mobile_mean_hand_det_rate", "top_mobile_confusion"]
    ]
    save_table(t12, "table_12_failure_analysis", "Persistent failure analysis across 5 seeds for focus classes on Mobile-67 and Webcam-61.", "tab:failure_analysis")
    print("Wrote 12 CSV + LaTeX table pairs to Journal_Ready_Research/tables/.")

    # ------------------------------------------------------------------ 4. Generate 9 publication-grade PNG + PDF figures
    # Fig 01: Architecture diagram (MATS-Net v3 + HGN pipeline)
    fig, ax = plt.subplots(figsize=(11.5, 3.2))
    ax.set_xlim(0, 12); ax.set_ylim(0, 3.2); ax.axis("off")
    boxes = [
        (0.2, 0.9, 1.5, 1.3, "Input Clip\n(60 × 126)\n2 hands × 21×3", "#e0fbfc"),
        (2.1, 0.9, 1.9, 1.3, "HGN Module\nWrist+Palm Scale\nTraj+Vel (+Pres)\n(264-D / 266-D)", "#bde0fe"),
        (4.4, 0.9, 1.8, 1.3, "Input Proj\n+ Multi-Scale\nResidual SE\nBlocks", "#a2d2ff"),
        (6.6, 0.9, 1.8, 1.3, "Transformer\nEncoder\n(2 layers, 4 heads\nPre-Norm)", "#cdb4db"),
        (8.8, 0.9, 1.3, 1.3, "Attention\nPooling\n(T → 1)", "#ffc8dd"),
        (10.5, 0.9, 1.3, 1.3, "Classifier\n(67 PSL words)\n+ Temp. Scale", "#ffafcc"),
    ]
    for (bx, by, bw, bh, txt, col) in boxes:
        rect = mpatches.FancyBboxPatch((bx, by), bw, bh, boxstyle="round,pad=0.08,rounding_size=0.12", facecolor=col, edgecolor="#1d3557", lw=1.6)
        ax.add_patch(rect)
        ax.text(bx + bw/2, by + bh/2, txt, ha="center", va="center", fontsize=8.4, fontweight="bold", color="#1d3557")
    for x1, x2 in [(1.78, 2.04), (4.08, 4.34), (6.28, 6.54), (8.48, 8.74), (10.18, 10.44)]:
        ax.annotate("", xy=(x2, 1.55), xytext=(x1, 1.55), arrowprops=dict(arrowstyle="->", lw=1.8, color="#1d3557"))
    ax.text(6.0, 2.75, "MATS-Net v3 Architecture with Hand-Geometry Normalization (HGN-4: 398,564 params | HGN-5: 398,820 params)", ha="center", fontsize=11, fontweight="bold", color="#1d3557")
    ax.text(6.0, 0.35, "Locked v3 split: train=2,276 | val=505 | test=499 (guard_takes=1, 0% adjacent leakage) · External: mobile=2,236 (67 cls), webcam=1,219 (61 cls)", ha="center", fontsize=8.4, color="#444444")
    save_fig(fig, "fig_01_matsnet_architecture")

    # Fig 02: Raw vs HGN-5 comparison (5-seed means ± SD)
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    groups = ["TCNN\n(Mobile-67)", "TCNN\n(Webcam-61)", "Transformer\n(Mobile-67)", "Transformer\n(Webcam-61)"]
    raw_means = [
        float(df_tcnn[(df_tcnn["model_key"]=="raw_tcnn")&(df_tcnn["seed"]=="mean")]["mobile_macro_f1"].iloc[0]),
        float(df_tcnn[(df_tcnn["model_key"]=="raw_tcnn")&(df_tcnn["seed"]=="mean")]["webcam_macro_f1"].iloc[0]),
        float(df_tr[(df_tr["model_key"]=="raw_transformer")&(df_tr["seed"]=="mean")]["mobile_macro_f1"].iloc[0]),
        float(df_tr[(df_tr["model_key"]=="raw_transformer")&(df_tr["seed"]=="mean")]["webcam_macro_f1"].iloc[0]),
    ]
    raw_sds = [
        float(df_tcnn[(df_tcnn["model_key"]=="raw_tcnn")&(df_tcnn["seed"]=="std")]["mobile_macro_f1"].iloc[0]),
        float(df_tcnn[(df_tcnn["model_key"]=="raw_tcnn")&(df_tcnn["seed"]=="std")]["webcam_macro_f1"].iloc[0]),
        float(df_tr[(df_tr["model_key"]=="raw_transformer")&(df_tr["seed"]=="std")]["mobile_macro_f1"].iloc[0]),
        float(df_tr[(df_tr["model_key"]=="raw_transformer")&(df_tr["seed"]=="std")]["webcam_macro_f1"].iloc[0]),
    ]
    hgn_means = [
        float(df_tcnn[(df_tcnn["model_key"]=="hgn_tcnn")&(df_tcnn["seed"]=="mean")]["mobile_macro_f1"].iloc[0]),
        float(df_tcnn[(df_tcnn["model_key"]=="hgn_tcnn")&(df_tcnn["seed"]=="mean")]["webcam_macro_f1"].iloc[0]),
        float(df_tr[(df_tr["model_key"]=="hgn_transformer")&(df_tr["seed"]=="mean")]["mobile_macro_f1"].iloc[0]),
        float(df_tr[(df_tr["model_key"]=="hgn_transformer")&(df_tr["seed"]=="mean")]["webcam_macro_f1"].iloc[0]),
    ]
    hgn_sds = [
        float(df_tcnn[(df_tcnn["model_key"]=="hgn_tcnn")&(df_tcnn["seed"]=="std")]["mobile_macro_f1"].iloc[0]),
        float(df_tcnn[(df_tcnn["model_key"]=="hgn_tcnn")&(df_tcnn["seed"]=="std")]["webcam_macro_f1"].iloc[0]),
        float(df_tr[(df_tr["model_key"]=="hgn_transformer")&(df_tr["seed"]=="std")]["mobile_macro_f1"].iloc[0]),
        float(df_tr[(df_tr["model_key"]=="hgn_transformer")&(df_tr["seed"]=="std")]["webcam_macro_f1"].iloc[0]),
    ]
    xg = np.arange(len(groups))
    ax.bar(xg - 0.18, raw_means, width=0.35, yerr=raw_sds, capsize=4, color="#b83b5e", edgecolor="#222", label="Raw-126 (5-seed)")
    ax.bar(xg + 0.18, hgn_means, width=0.35, yerr=hgn_sds, capsize=4, color="#1f6f8b", edgecolor="#222", label="HGN-5 (5-seed)")
    for i, (rm, hm) in enumerate(zip(raw_means, hgn_means)):
        ax.text(i, max(rm, hm) + 0.045, f"Δ={hm-rm:+.3f}", ha="center", fontsize=8.8, fontweight="bold")
    ax.set_xticks(xg); ax.set_xticklabels(groups, fontsize=9.5)
    ax.set_ylim(0.45, 1.0); ax.set_ylabel("Macro-F1 (mean ± SD, n=5 seeds)", fontsize=10)
    ax.set_title("Raw-126 vs. HGN-5 Across Architectures (Five-Seed External Evaluation)", fontsize=11.5, fontweight="bold")
    ax.grid(axis="y", alpha=0.25); ax.legend(loc="lower right")
    save_fig(fig, "fig_02_raw_vs_hgn_comparison")

    # Fig 03: Five-seed performance distributions (all 6 core models)
    fig, ax = plt.subplots(figsize=(10.2, 4.6))
    core_reg = reg[reg["tier"] == "core"]
    order_m = [("raw_tcnn", "Raw\nTCNN"), ("hgn_tcnn", "HGN-5\nTCNN"), ("raw_transformer", "Raw\nTrans"), ("hgn_transformer", "HGN-5\nTrans"), ("mats_hgn5", "MATS\nHGN-5"), ("mats_hgn4", "MATS\nHGN-4")]
    for i, (mk, lbl) in enumerate(order_m):
        sub = core_reg[core_reg["model_key"] == mk]
        mob = sub["mobile_macro_f1"].to_numpy()
        web = sub["webcam_macro_f1"].to_numpy()
        ax.scatter(np.full_like(mob, i - 0.14), mob, color="#b83b5e", s=46, alpha=0.85, label="Mobile-67" if i == 0 else "")
        ax.scatter([i - 0.14], [mob.mean()], color="#b83b5e", marker="_", s=260, lw=2.8)
        ax.scatter(np.full_like(web, i + 0.14), web, color="#1f6f8b", s=46, alpha=0.85, label="Webcam-61" if i == 0 else "")
        ax.scatter([i + 0.14], [web.mean()], color="#1f6f8b", marker="_", s=260, lw=2.8)
    ax.set_xticks(range(len(order_m))); ax.set_xticklabels([l for _, l in order_m], fontsize=9.5)
    ax.set_ylabel("Macro-F1 (individual seeds & mean bar)", fontsize=10)
    ax.set_ylim(0.45, 0.96)
    ax.set_title("Five-Seed External Performance Distributions Across All 6 Core Models", fontsize=11.5, fontweight="bold")
    ax.grid(axis="y", alpha=0.25); ax.legend(loc="lower right")
    save_fig(fig, "fig_03_five_seed_distributions")

    # Fig 04: HGN feature progression (copy/re-render Phase 6 figure)
    shutil.copy2(ROOT / "journal_upgrade/figures/fig_phase6_hgn_progression.png", FIG_DIR / "fig_04_hgn_progression.png")
    shutil.copy2(ROOT / "journal_upgrade/figures/fig_phase6_hgn_progression.pdf", FIG_DIR / "fig_04_hgn_progression.pdf")

    # Fig 05: Confidence intervals (copy Phase 5 CI plot)
    shutil.copy2(ROOT / "journal_upgrade/figures/fig_phase5_ci_comparison.png", FIG_DIR / "fig_05_confidence_intervals.png")
    shutil.copy2(ROOT / "journal_upgrade/figures/fig_phase5_ci_comparison.pdf", FIG_DIR / "fig_05_confidence_intervals.pdf")

    # Fig 06: Confusion matrix focus heatmap (top 12 hardest classes for MATS-Net HGN-4 Mobile-67)
    cm_path = ROOT / "journal_upgrade/phase7/confusion_matrices/mats_hgn4_mobile_cm_5seed_sum.csv"
    cm_df = pd.read_csv(cm_path, index_col=0)
    diag = np.diag(cm_df.values)
    row_sums = np.maximum(cm_df.values.sum(axis=1), 1)
    recalls = diag / row_sums
    worst_idx = np.argsort(recalls)[:12]
    worst_names = [cm_df.index[i] for i in worst_idx]
    sub_cm = cm_df.loc[worst_names, worst_names].values
    fig, ax = plt.subplots(figsize=(7.6, 6.2))
    im = ax.imshow(sub_cm, cmap="Blues", aspect="auto")
    ax.set_xticks(range(12)); ax.set_xticklabels(worst_names, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(12)); ax.set_yticklabels(worst_names, fontsize=8)
    for r in range(12):
        for c in range(12):
            if sub_cm[r, c] > 0:
                ax.text(c, r, str(sub_cm[r, c]), ha="center", va="center", fontsize=6.8, color="white" if sub_cm[r, c] > sub_cm.max()*0.55 else "#111")
    fig.colorbar(im, ax=ax, shrink=0.8, label="Count (summed over 5 seeds)")
    ax.set_title("MATS-Net HGN-4 Mobile-67: 12 Lowest-Recall Classes (5-Seed Sum)", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Predicted Class"); ax.set_ylabel("True Class")
    save_fig(fig, "fig_06_confusion_matrix_hardest12")

    # Fig 07: Training & validation learning curves (real seed-21 Phase 2–4 histories)
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2))
    for mk, lbl, col in [("raw_tcnn", "Raw TCNN (s21)", "#b83b5e"), ("hgn_tcnn", "HGN-5 TCNN (s21)", "#2a9d8f"), ("mats_hgn4", "MATS HGN-4 (s21)", "#1f6f8b"), ("raw_transformer", "Raw Trans (s21)", "#e76f51")]:
        hp = ROOT / f"journal_upgrade/runs/{mk}/seed_21/history.csv"
        if hp.is_file():
            hdf = pd.read_csv(hp)
            axes[0].plot(hdf["epoch"], hdf["train_loss"], label=lbl, color=col, lw=1.8)
            axes[1].plot(hdf["epoch"], hdf["val_macro_f1"], label=lbl, color=col, lw=1.8)
    axes[0].set_title("Training Loss (Seed 21)", fontsize=11, fontweight="bold"); axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Cross-Entropy Loss"); axes[0].grid(alpha=0.25); axes[0].legend(fontsize=8)
    axes[1].set_title("Validation Macro-F1 (Seed 21)", fontsize=11, fontweight="bold"); axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Val Macro-F1"); axes[1].set_ylim(0.55, 1.01); axes[1].grid(alpha=0.25); axes[1].legend(fontsize=8, loc="lower right")
    save_fig(fig, "fig_07_learning_curves")

    # Fig 08: Robustness comparison (from verified robustness_results.csv)
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.8))
    for ax, pert, title in [(axes[0], "translation", "Translation Shift"), (axes[1], "missing_frames", "Missing-Frame Rate"), (axes[2], "landmark_mask", "Masked Landmarks (Count)")]:
        psub = t09[t09["perturbation"] == pert]
        for mod, lbl, col, mk in [("Raw_TCNN_v3", "Raw TCNN", "#b83b5e", "s"), ("HGN_TCNN_v3", "HGN-5 TCNN", "#2a9d8f", "o"), ("HGN-5_MATSNet_v3", "MATS HGN-5", "#1f6f8b", "^")]:
            ms = psub[psub["model"] == mod].sort_values("level")
            ax.plot(ms["level"], ms["test_macro_f1"], marker=mk, lw=2.0, color=col, label=lbl)
        ax.set_title(title, fontsize=10.5, fontweight="bold"); ax.set_xlabel("Severity"); ax.set_ylabel("Test Macro-F1"); ax.set_ylim(-0.02, 1.03); ax.grid(alpha=0.25)
    axes[0].legend(fontsize=8, loc="lower left")
    fig.suptitle("Synthetic Robustness & Landmark-Masking Stress Tests (Single-Seed Laptop Test)", fontsize=11.5, fontweight="bold", y=1.03)
    save_fig(fig, "fig_08_robustness_comparison")

    # Fig 09: Performance vs model complexity (copy Phase 6 figure)
    shutil.copy2(ROOT / "journal_upgrade/figures/fig_phase6_params_vs_f1.png", FIG_DIR / "fig_09_performance_vs_complexity.png")
    shutil.copy2(ROOT / "journal_upgrade/figures/fig_phase6_params_vs_f1.pdf", FIG_DIR / "fig_09_performance_vs_complexity.pdf")
    print("Wrote 9 PNG + PDF figure pairs to Journal_Ready_Research/figures/.")

    # ------------------------------------------------------------------ 5. Claim-Evidence Matrix
    claims = [
        ("C1", "HGN-5 markedly improves Mobile-67 Macro-F1 for Temporal CNN over Raw-126", "Strongly supported", "TCNN_FIVE_SEED_RESULTS.csv; STATISTICAL_COMPARISONS.csv", "+0.2500 ± 0.0141, 5/5+, 10k boot CI [+0.2343,+0.2685], p_Holm=8e-6", "Non-signer-independent; external subsets previously inspected"),
        ("C2", "HGN-5 markedly improves Mobile-67 Macro-F1 for Transformer over Raw-126", "Supported", "TRANSFORMER_FIVE_SEED_RESULTS.csv; STATISTICAL_COMPARISONS.csv", "+0.1360 ± 0.0539, 5/5+, 10k boot CI [+0.1221,+0.1516], p_Holm=0.0146", "Smaller & higher-variance gain than TCNN; Webcam inconclusive (3/5+)"),
        ("C3", "HGN gains hold on the common 61-class vocabulary (not driven by 6 mobile-only classes)", "Strongly supported", "COMMON61_STATISTICAL_RESULTS.csv", "TCNN +0.2424 (p_Holm=2.8e-5); Transformer +0.1346 (p_Holm=0.0170)", "Still lacks signer IDs"),
        ("C4", "Early geometry normalization (wrist centering & palm scaling) is not explained by parameter count", "Supported (single-seed)", "HGN_INCREMENTAL_CONTRIBUTIONS.csv; HGN-{0,1,2}.pt", "All three share exactly 380,900 params; Mobile rises 0.4725 -> 0.6941 -> 0.7472", "Single-seed (seed 42); HGN-1 drops Webcam by -0.0366"),
        ("C5", "Full HGN-5 gains are fully capacity-matched against wider Raw baselines", "NOT established", "PARAMETER_CONTROLLED_COMPARISON.csv; CAPACITY_ANALYSIS_REPORT.md", "Raw TCNN has -53,760 params; Raw Trans has -17,920 params vs HGN-5", "Optional width-matched controls proposed but awaiting approval"),
        ("C6", "Removing hand-presence flags (HGN-4 vs HGN-5) improves cross-device Macro-F1", "Tentative / seed-sensitive", "HGN4_VS_HGN5_COMPARISON.csv; STATISTICAL_COMPARISONS.csv", "Mobile +0.0368 (4/5+, CI [+0.0301,+0.0449], p_Holm=0.4813); Webcam +0.0304 (5/5+, p_Holm=0.2439)", "Seed 105 reverses on Mobile (-0.0574); high seed SD at n=5"),
        ("C7", "MATS-Net HGN-5 outperforms HGN-5 Temporal CNN across devices", "NOT supported (inconclusive)", "STATISTICAL_COMPARISONS.csv", "Mobile +0.0056 (CI [-0.0037,+0.0155], p_Holm=0.6493); Webcam +0.0066 (p_Holm=1.0)", "CI spanning zero is not proof of equivalence"),
        ("C8", "HGN-5 is invariant to global translation/scale and robust to missing frames, but fragile under joint masking", "Supported (single-seed)", "research_upgrade/phase5/robustness_results.csv; FAILURE_ANALYSIS_REPORT.md", "Exact 0.9806/0.9914 under trans/scale; collapses to 0.1200/0.0562/0.0158 under 2/5/10 masked joints", "Single-seed laptop test only; mechanism unverified"),
        ("C9", "Persistent zero-recall Mobile failures occur on mobile_phone, toothbrush, toothpaste, and generator", "Supported (5-seed)", "PERSISTENT_FAILURE_CLASSES.csv; journal_upgrade/phase7/", "0.0000 recall on 5/5 seeds for mobile_phone/toothbrush/toothpaste; generator 0.039-0.097", "Possible label/convention issues remain unverified hypotheses"),
    ]
    pd.DataFrame(claims, columns=["claim_id", "claim", "evidence_strength", "artifacts", "key_numbers", "limitations"]).to_csv(PKG / "CLAIM_EVIDENCE_MATRIX.csv", index=False)

    # ------------------------------------------------------------------ 6. Build package ARTIFACT_MANIFEST.csv
    man_rows = []
    for p in sorted(PKG.rglob("*")):
        if p.is_file() and p.name != "ARTIFACT_MANIFEST.csv":
            man_rows.append({
                "relative_path": str(p.relative_to(PKG)).replace("\\", "/"),
                "size_bytes": p.stat().st_size,
                "sha256": sha256_file(p),
            })
    pd.DataFrame(man_rows).to_csv(PKG / "ARTIFACT_MANIFEST.csv", index=False)
    print(f"Wrote Journal_Ready_Research/ARTIFACT_MANIFEST.csv ({len(man_rows)} files).")


if __name__ == "__main__":
    main()
