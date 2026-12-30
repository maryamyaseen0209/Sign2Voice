"""Sign2Voice-PK | Journal Research Upgrade (Phase 5) — Rigorous Statistical Analysis.

Performs paired seed-level and paired take-block bootstrap (B=10,000 resamples) analyses
using actual saved predictions for all 30 core runs (6 models x 5 seeds).

Prioritized comparisons (A - B):
  1. hgn_tcnn - raw_tcnn
  2. hgn_transformer - raw_transformer
  3. mats_hgn4 - mats_hgn5
  4. mats_hgn5 - hgn_tcnn

Strictly separates:
  - Test-sample uncertainty (paired take-block bootstrap 95% CI, B=10,000, preserving recording_group blocks)
  - Training-seed variability (mean, SD, min, max, Cohen's dz, paired t-test, Wilcoxon, Holm-Bonferroni across n=5 seeds)

Does NOT assume signer-level independence (signer IDs are unavailable).
Does NOT interpret CI containing zero as proof of equivalence.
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
from scipy import stats
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SEEDS = [21, 42, 63, 84, 105]
B_BOOT = 10_000
BOOT_SEED = 20261229

COMPARISONS = [
    ("HGN5_TCNN_vs_Raw_TCNN", "hgn_tcnn", "raw_tcnn", "HGN-5 TCNN vs. Raw TCNN"),
    ("HGN5_Trans_vs_Raw_Trans", "hgn_transformer", "raw_transformer", "HGN-5 Transformer vs. Raw Transformer"),
    ("MATS_HGN4_vs_MATS_HGN5", "mats_hgn4", "mats_hgn5", "MATS-Net HGN-4 vs. MATS-Net HGN-5"),
    ("MATS_HGN5_vs_HGN5_TCNN", "mats_hgn5", "hgn_tcnn", "MATS-Net HGN-5 vs. HGN-5 TCNN"),
]


def holm_bonferroni(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * pvals[idx]
        running_max = max(running_max, val)
        adj[idx] = min(1.0, running_max)
    return [float(x) for x in adj]


def load_ground_truth_and_blocks() -> dict[str, dict[str, Any]]:
    mf = pd.read_csv(ROOT / "research_upgrade" / "phase1" / "dataset_manifest.csv")
    cmap = json.loads((ROOT / "research_upgrade" / "phase1" / "preprocessors" / "class_map.json").read_text(encoding="utf-8-sig"))
    class_to_idx = {c: i for i, c in enumerate(cmap["class_names"])}
    split_obj = json.loads((ROOT / "research_upgrade" / "phase1" / "preprocessors" / "split_indices.json").read_text(encoding="utf-8-sig"))
    test_idx = np.asarray(split_obj["indices"]["test"], dtype=np.int64)

    with np.load(ROOT / "data" / "processed" / "dataset.npz", allow_pickle=False) as z:
        test_y = z["y"][test_idx]
        mob_y = z["mobile_data_y"]
        web_y = z["webcam_data_y"]

    common_61 = np.sort(np.unique(web_y))

    # Align recording_group blocks with dataset.npz label ordering
    s_mob = mf[(mf["source_subset"] == "mobile_data") & (mf["sample_status"] == "kept_for_external_evaluation")].reset_index(drop=True)
    mob_mf_y = np.array([class_to_idx[k] for k in s_mob["class_label"]], dtype=np.int64)
    if np.array_equal(mob_mf_y, mob_y):
        mob_groups = s_mob["recording_group"].to_numpy(dtype=str)
        mob_align = "exact_row_match"
    else:
        s_mob_sorted = s_mob.sort_values(["class_label", "take_number", "clip_id"]).reset_index(drop=True)
        mob_mf_y2 = np.array([class_to_idx[k] for k in s_mob_sorted["class_label"]], dtype=np.int64)
        if np.array_equal(mob_mf_y2, mob_y):
            mob_groups = s_mob_sorted["recording_group"].to_numpy(dtype=str)
            mob_align = "sorted_match"
        else:
            mob_groups = s_mob["recording_group"].to_numpy(dtype=str)
            mob_align = f"fallback_per_class_check(eq={np.sum(mob_mf_y == mob_y)}/{len(mob_y)})"

    s_web = mf[(mf["source_subset"] == "webcam_data") & (mf["sample_status"] == "kept_for_external_evaluation")].reset_index(drop=True)
    web_mf_y = np.array([class_to_idx[k] for k in s_web["class_label"]], dtype=np.int64)
    if np.array_equal(web_mf_y, web_y):
        web_groups = s_web["recording_group"].to_numpy(dtype=str)
        web_align = "exact_row_match"
    else:
        s_web_sorted = s_web.sort_values(["class_label", "take_number", "clip_id"]).reset_index(drop=True)
        web_mf_y2 = np.array([class_to_idx[k] for k in s_web_sorted["class_label"]], dtype=np.int64)
        web_groups = s_web_sorted["recording_group"].to_numpy(dtype=str)
        web_align = "sorted_match" if np.array_equal(web_mf_y2, web_y) else f"fallback(eq={np.sum(web_mf_y2 == web_y)}/{len(web_y)})"

    s_te = mf[(mf["source_subset"] == "laptop_data") & (mf["sample_status"] == "kept_for_testing")].reset_index(drop=True)
    te_mf_y = np.array([class_to_idx[k] for k in s_te["class_label"]], dtype=np.int64)
    if np.array_equal(te_mf_y, test_y):
        te_groups = s_te["recording_group"].to_numpy(dtype=str)
        te_align = "exact_row_match"
    else:
        s_te_sorted = s_te.sort_values(["class_label", "take_number", "clip_id"]).reset_index(drop=True)
        te_mf_y2 = np.array([class_to_idx[k] for k in s_te_sorted["class_label"]], dtype=np.int64)
        te_groups = s_te_sorted["recording_group"].to_numpy(dtype=str)
        te_align = "sorted_match" if np.array_equal(te_mf_y2, test_y) else f"fallback(eq={np.sum(te_mf_y2 == test_y)}/{len(test_y)})"

    print(f"Block alignment: mobile={mob_align} ({len(np.unique(mob_groups))} blocks), webcam={web_align} ({len(np.unique(web_groups))} blocks), test={te_align} ({len(np.unique(te_groups))} blocks)")

    # Build integer block codes and class mask for common 61
    def pack(y: np.ndarray, groups: np.ndarray, labels: np.ndarray, subset_name: str, align_note: str) -> dict[str, Any]:
        uniq_g, g_idx = np.unique(groups, return_inverse=True)
        return {
            "name": subset_name,
            "y": y,
            "groups": groups,
            "group_idx": g_idx,
            "n_groups": len(uniq_g),
            "labels": labels,
            "align": align_note,
        }

    mask_mob61 = np.isin(mob_y, common_61)
    mask_te61 = np.isin(test_y, common_61)
    return {
        "mobile_67": pack(mob_y, mob_groups, np.arange(67), "mobile_67", mob_align),
        "webcam_61": pack(web_y, web_groups, common_61, "webcam_61", web_align),
        "mobile_common61": pack(mob_y[mask_mob61], mob_groups[mask_mob61], common_61, "mobile_common61", mob_align),
        "webcam_common61": pack(web_y, web_groups, common_61, "webcam_common61", web_align),
        "laptop_test_67": pack(test_y, te_groups, np.arange(67), "laptop_test_67", te_align),
        "laptop_test_common61": pack(test_y[mask_te61], te_groups[mask_te61], common_61, "laptop_test_common61", te_align),
    }


def load_all_predictions(reg_df: pd.DataFrame, gt: dict[str, dict[str, Any]]) -> dict[tuple[str, int], dict[str, np.ndarray]]:
    """Load and verify prediction arrays for all 30 core runs."""
    preds: dict[tuple[str, int], dict[str, np.ndarray]] = {}
    core = reg_df[reg_df["tier"] == "core"]
    common_61 = gt["webcam_61"]["labels"]
    mask_mob61 = np.isin(gt["mobile_67"]["y"], common_61)
    mask_te61 = np.isin(gt["laptop_test_67"]["y"], common_61)

    for _, row in core.iterrows():
        m = str(row["model_key"])
        s = int(row["seed"])
        p = ROOT / str(row["predictions_path"])
        with np.load(p, allow_pickle=False) as z:
            te_p = z["test_prob"].argmax(axis=1)
            mo_p = z["mobile_prob"].argmax(axis=1)
            we_p = z["webcam_prob"].argmax(axis=1)
            if "test_y" in z.files:
                assert np.array_equal(z["test_y"], gt["laptop_test_67"]["y"]), f"test_y mismatch {m} s{s}"
            if "mobile_y" in z.files:
                assert np.array_equal(z["mobile_y"], gt["mobile_67"]["y"]), f"mobile_y mismatch {m} s{s}"
            if "webcam_y" in z.files:
                assert np.array_equal(z["webcam_y"], gt["webcam_61"]["y"]), f"webcam_y mismatch {m} s{s}"
        preds[(m, s)] = {
            "laptop_test_67": te_p,
            "laptop_test_common61": te_p[mask_te61],
            "mobile_67": mo_p,
            "mobile_common61": mo_p[mask_mob61],
            "webcam_61": we_p,
            "webcam_common61": we_p,
        }
    return preds


def block_tp_fp_fn(y_true: np.ndarray, y_pred: np.ndarray, group_idx: np.ndarray, n_groups: int, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-block TP, FP, FN matrices of shape (n_groups, n_classes) for fast exact bootstrap."""
    n_cls = len(labels)
    lbl_to_pos = {int(c): i for i, c in enumerate(labels)}
    tp = np.zeros((n_groups, n_cls), dtype=np.int32)
    fp = np.zeros((n_groups, n_cls), dtype=np.int32)
    fn = np.zeros((n_groups, n_cls), dtype=np.int32)
    for g, yt, yp in zip(group_idx, y_true, y_pred):
        ti = lbl_to_pos.get(int(yt), -1)
        pi = lbl_to_pos.get(int(yp), -1)
        if ti == pi and ti >= 0:
            tp[g, ti] += 1
        else:
            if ti >= 0:
                fn[g, ti] += 1
            if pi >= 0:
                fp[g, pi] += 1
    return tp, fp, fn


def bootstrap_macro_f1_diff(
    tp_a: np.ndarray, fp_a: np.ndarray, fn_a: np.ndarray,
    tp_b: np.ndarray, fp_b: np.ndarray, fn_b: np.ndarray,
    boot_weights: np.ndarray,
) -> np.ndarray:
    """Exact vectorized Macro-F1(A) - Macro-F1(B) over B bootstrap block weight matrices (B, n_groups)."""
    # Compute in chunks to keep RAM tiny
    B = boot_weights.shape[0]
    diffs = np.empty(B, dtype=np.float64)
    chunk = 1000
    for i in range(0, B, chunk):
        W = boot_weights[i : i + chunk].astype(np.float64)  # (c, G)
        tpa, fpa, fna = W @ tp_a, W @ fp_a, W @ fn_a
        tpb, fpb, fnb = W @ tp_b, W @ fp_b, W @ fn_b
        den_a = 2.0 * tpa + fpa + fna
        den_b = 2.0 * tpb + fpb + fnb
        # Absent classes (den == 0) excluded from macro denominator via NaN mean
        with np.errstate(divide="ignore", invalid="ignore"):
            f1_a = np.where(den_a > 0, (2.0 * tpa) / den_a, np.nan)
            f1_b = np.where(den_b > 0, (2.0 * tpb) / den_b, np.nan)
        diffs[i : i + chunk] = np.nanmean(f1_a, axis=1) - np.nanmean(f1_b, axis=1)
    return diffs


def main() -> None:
    reg = pd.read_csv(ROOT / "EXPERIMENT_REGISTRY.csv")
    gt = load_ground_truth_and_blocks()
    preds = load_all_predictions(reg, gt)
    print(f"Loaded & verified predictions for {len(preds)}/30 core runs.")

    rng = np.random.default_rng(BOOT_SEED)
    # Pre-generate deterministic paired take-block bootstrap weight matrices (shared across models/seeds!)
    boot_weights_by_subset: dict[str, np.ndarray] = {}
    for sub_name in ("mobile_67", "webcam_61", "mobile_common61", "laptop_test_67"):
        G = gt[sub_name]["n_groups"]
        draws = rng.integers(0, G, size=(B_BOOT, G))
        W = np.zeros((B_BOOT, G), dtype=np.int16)
        for b in range(B_BOOT):
            W[b] = np.bincount(draws[b], minlength=G)
        boot_weights_by_subset[sub_name] = W
    boot_weights_by_subset["webcam_common61"] = boot_weights_by_subset["webcam_61"]
    boot_weights_by_subset["laptop_test_common61"] = boot_weights_by_subset["laptop_test_67"]

    paired_seed_rows = []
    boot_rows = []
    stat_rows = []

    eval_subsets = ["mobile_67", "webcam_61", "mobile_common61", "webcam_common61", "laptop_test_67"]

    for cmp_id, mod_a, mod_b, label in COMPARISONS:
        print(f"\n=== {label} ({mod_a} - {mod_b}) ===")
        for sub_name in eval_subsets:
            info = gt[sub_name]
            y_true, g_idx, G, labels = info["y"], info["group_idx"], info["n_groups"], info["labels"]
            W = boot_weights_by_subset[sub_name]

            seed_diffs = []
            seed_boot_sum = np.zeros(B_BOOT, dtype=np.float64)
            f1_a_list, f1_b_list = [], []
            for seed in SEEDS:
                pa = preds[(mod_a, seed)][sub_name]
                pb = preds[(mod_b, seed)][sub_name]
                f1_a = float(f1_score(y_true, pa, labels=labels, average="macro", zero_division=0))
                f1_b = float(f1_score(y_true, pb, labels=labels, average="macro", zero_division=0))
                d = f1_a - f1_b
                f1_a_list.append(f1_a)
                f1_b_list.append(f1_b)
                seed_diffs.append(d)

                tp_a, fp_a, fn_a = block_tp_fp_fn(y_true, pa, g_idx, G, labels)
                tp_b, fp_b, fn_b = block_tp_fp_fn(y_true, pb, g_idx, G, labels)
                bd = bootstrap_macro_f1_diff(tp_a, fp_a, fn_a, tp_b, fp_b, fn_b, W)
                seed_boot_sum += bd
                ci_lo, ci_hi = float(np.percentile(bd, 2.5)), float(np.percentile(bd, 97.5))

                paired_seed_rows.append({
                    "comparison_id": cmp_id, "label": label, "model_a": mod_a, "model_b": mod_b,
                    "subset": sub_name, "seed": seed,
                    "f1_a": round(f1_a, 4), "f1_b": round(f1_b, 4), "diff_a_minus_b": round(d, 4),
                    "boot_ci95_lo": round(ci_lo, 4), "boot_ci95_hi": round(ci_hi, 4),
                    "boot_ci_excludes_zero": bool(ci_lo > 0 or ci_hi < 0),
                })
                boot_rows.append({
                    "comparison_id": cmp_id, "subset": sub_name, "seed": str(seed),
                    "n_samples": len(y_true), "n_take_blocks": G, "n_resamples": B_BOOT,
                    "point_diff": round(d, 4), "boot_mean": round(float(bd.mean()), 4),
                    "boot_sd": round(float(bd.std(ddof=1)), 4),
                    "ci95_lo": round(ci_lo, 4), "ci95_hi": round(ci_hi, 4),
                    "ci_excludes_zero": bool(ci_lo > 0 or ci_hi < 0),
                })

            # Seed-averaged paired take-block bootstrap CI
            avg_bd = seed_boot_sum / len(SEEDS)
            avg_lo, avg_hi = float(np.percentile(avg_bd, 2.5)), float(np.percentile(avg_bd, 97.5))
            arr = np.asarray(seed_diffs, dtype=float)
            mean_d = float(arr.mean())
            sd_d = float(arr.std(ddof=1))
            dz = mean_d / sd_d if sd_d > 0 else float("inf")
            t_stat, t_p = stats.ttest_1samp(arr, 0.0)
            try:
                w_stat, w_p = stats.wilcoxon(arr)
            except Exception:
                w_stat, w_p = float("nan"), float("nan")

            direction = "A>B" if mean_d > 0 else ("A<B" if mean_d < 0 else "tie")
            n_pos = int(np.sum(arr > 0))
            boot_rows.append({
                "comparison_id": cmp_id, "subset": sub_name, "seed": "seed_mean",
                "n_samples": len(y_true), "n_take_blocks": G, "n_resamples": B_BOOT,
                "point_diff": round(mean_d, 4), "boot_mean": round(float(avg_bd.mean()), 4),
                "boot_sd": round(float(avg_bd.std(ddof=1)), 4),
                "ci95_lo": round(avg_lo, 4), "ci95_hi": round(avg_hi, 4),
                "ci_excludes_zero": bool(avg_lo > 0 or avg_hi < 0),
            })
            stat_rows.append({
                "comparison_id": cmp_id, "label": label, "model_a": mod_a, "model_b": mod_b,
                "subset": sub_name, "n_samples": len(y_true), "n_take_blocks": G, "n_seeds": len(SEEDS),
                "mean_f1_a": round(float(np.mean(f1_a_list)), 4), "sd_f1_a": round(float(np.std(f1_a_list, ddof=1)), 4),
                "mean_f1_b": round(float(np.mean(f1_b_list)), 4), "sd_f1_b": round(float(np.std(f1_b_list, ddof=1)), 4),
                "mean_diff": round(mean_d, 4), "sd_diff": round(sd_d, 4),
                "min_diff": round(float(arr.min()), 4), "max_diff": round(float(arr.max()), 4),
                "cohens_dz": round(dz, 3), "direction": direction, "n_positive_seeds": n_pos,
                "paired_t_stat": round(float(t_stat), 4), "paired_t_p_raw": round(float(t_p), 6),
                "wilcoxon_p_raw": round(float(w_p), 6) if np.isfinite(w_p) else None,
                "boot_seed_mean_ci95_lo": round(avg_lo, 4), "boot_seed_mean_ci95_hi": round(avg_hi, 4),
                "boot_ci_excludes_zero": bool(avg_lo > 0 or avg_hi < 0),
                "align_method": info["align"],
            })
            print(f"  {sub_name:<16} | diff={mean_d:+.4f} +/- {sd_d:.4f} (dz={dz:+.2f}, {n_pos}/5+) | 10k block boot 95% CI=[{avg_lo:+.4f}, {avg_hi:+.4f}] | t_p={t_p:.5f}")

    stat_df = pd.DataFrame(stat_rows)
    # Holm-Bonferroni correction across the 4 prioritized comparisons within each subset
    adj_p_col = np.zeros(len(stat_df), dtype=float)
    for sub_name in eval_subsets:
        mask = stat_df["subset"] == sub_name
        raw_ps = stat_df.loc[mask, "paired_t_p_raw"].tolist()
        adj_p_col[mask.to_numpy()] = holm_bonferroni(raw_ps)
    stat_df["paired_t_p_holm4"] = np.round(adj_p_col, 6)

    out_stat = ROOT / "STATISTICAL_COMPARISONS.csv"
    out_paired = ROOT / "PAIRED_SEED_DIFFERENCES.csv"
    out_boot = ROOT / "BOOTSTRAP_CONFIDENCE_INTERVALS.csv"
    out_c61 = ROOT / "COMMON61_STATISTICAL_RESULTS.csv"

    stat_df.to_csv(out_stat, index=False)
    pd.DataFrame(paired_seed_rows).to_csv(out_paired, index=False)
    pd.DataFrame(boot_rows).to_csv(out_boot, index=False)
    stat_df[stat_df["subset"].isin(["mobile_common61", "webcam_common61"])].to_csv(out_c61, index=False)
    print(f"\nWrote CSVs:\n  {out_stat}\n  {out_paired}\n  {out_boot}\n  {out_c61}")

    # Publication-ready LaTeX tables
    tbl_dir = ROOT / "journal_upgrade" / "tables"
    tbl_dir.mkdir(parents=True, exist_ok=True)
    def write_latex(df_sub: pd.DataFrame, path: Path, caption: str, label_tex: str) -> None:
        lines = [
            r"\begin{table*}[t]",
            r"\centering",
            rf"\caption{{{caption}}}",
            rf"\label{{{label_tex}}}",
            r"\begin{tabular}{llrrrrrl}",
            r"\toprule",
            r"Comparison (A $-$ B) & Subset & Mean $\Delta$ & Seed SD & $d_z$ & 95\% Block-Boot CI & $p_{\text{Holm}}$ & Seeds $+$ \\",
            r"\midrule",
        ]
        for _, r in df_sub.iterrows():
            sub_lbl = r["subset"].replace("_", r"\_")
            lines.append(
                f"{r['label']} & {sub_lbl} & {r['mean_diff']:+.4f} & {r['sd_diff']:.4f} & "
                f"{r['cohens_dz']:+.2f} & [{r['boot_seed_mean_ci95_lo']:+.4f}, {r['boot_seed_mean_ci95_hi']:+.4f}] & "
                f"{r['paired_t_p_holm4']:.4f} & {int(r['n_positive_seeds'])}/5 \\\\"
            )
        lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    write_latex(
        stat_df[stat_df["subset"].isin(["mobile_67", "webcam_61"])],
        tbl_dir / "table_phase5_main.tex",
        "Paired five-seed Macro-F1 differences with 10,000-resample take-block bootstrap 95\\% CIs and Holm--Bonferroni adjusted paired $t$-test $p$-values (Mobile-67 and Webcam-61).",
        "tab:phase5_main_stats",
    )
    write_latex(
        stat_df[stat_df["subset"].isin(["mobile_common61", "webcam_common61"])],
        tbl_dir / "table_phase5_common61.tex",
        "Common 61-class paired five-seed Macro-F1 differences with 10,000-resample take-block bootstrap 95\\% CIs and Holm--Bonferroni adjusted paired $t$-test $p$-values.",
        "tab:phase5_common61_stats",
    )

    # Figures (PNG + PDF)
    fig_dir = ROOT / "journal_upgrade" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # Figure 1: Bootstrap 95% CIs (Mobile-67 & Webcam-61)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), sharey=True)
    short_labels = [c[3] for c in COMPARISONS][::-1]
    y_pos = np.arange(len(COMPARISONS))
    for ax, sub_name, title in [(axes[0], "mobile_67", "Mobile Subset (67 classes, 474 blocks)"), (axes[1], "webcam_61", "Webcam Subset (61 classes, 244 blocks)")]:
        sub_df = stat_df[stat_df["subset"] == sub_name].set_index("comparison_id")
        for i, (cid, _, _, _) in enumerate(reversed(COMPARISONS)):
            r = sub_df.loc[cid]
            color = "#1f6f8b" if r["mean_diff"] > 0 else "#b83b5e"
            ax.plot([r["boot_seed_mean_ci95_lo"], r["boot_seed_mean_ci95_hi"]], [i, i], color=color, lw=3.0, solid_capstyle="round")
            ax.scatter([r["mean_diff"]], [i], color=color, s=65, zorder=4)
            # Also show seed-level ±1 SD as thin dashed bar
            ax.plot([r["mean_diff"] - r["sd_diff"], r["mean_diff"] + r["sd_diff"]], [i - 0.16, i - 0.16], color="#555555", lw=1.3, ls="--")
        ax.axvline(0.0, color="#333333", lw=1.0, ls=":")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Paired Macro-F1 Difference (A − B)", fontsize=10)
        ax.grid(axis="x", alpha=0.25)
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(short_labels, fontsize=9.5)
    fig.suptitle("Phase 5: Paired Take-Block Bootstrap 95% CIs (solid) vs. Seed ±1 SD (dashed)", fontsize=12, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig_phase5_ci_comparison.png", dpi=220, bbox_inches="tight")
    fig.savefig(fig_dir / "fig_phase5_ci_comparison.pdf", bbox_inches="tight")
    plt.close(fig)

    # Figure 2: Individual seed paired differences strip plot
    p_df = pd.DataFrame(paired_seed_rows)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), sharey=True)
    for ax, sub_name, title in [(axes[0], "mobile_67", "Mobile-67: Per-Seed Paired Differences"), (axes[1], "webcam_61", "Webcam-61: Per-Seed Paired Differences")]:
        for i, (cid, _, _, _) in enumerate(reversed(COMPARISONS)):
            vals = p_df[(p_df["comparison_id"] == cid) & (p_df["subset"] == sub_name)]["diff_a_minus_b"].to_numpy()
            ax.scatter(vals, np.full_like(vals, i, dtype=float), s=48, color="#2a9d8f", edgecolor="#1d3557", zorder=4)
            ax.scatter([vals.mean()], [i], s=95, marker="D", color="#e76f51", edgecolor="#1d3557", zorder=5)
        ax.axvline(0.0, color="#333333", lw=1.0, ls=":")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Paired Δ Macro-F1 (dots = 5 seeds, diamond = mean)", fontsize=9.5)
        ax.grid(axis="x", alpha=0.25)
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(short_labels, fontsize=9.5)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig_phase5_seed_paired_diffs.png", dpi=220, bbox_inches="tight")
    fig.savefig(fig_dir / "fig_phase5_seed_paired_diffs.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote LaTeX tables to {tbl_dir} and figures to {fig_dir}.")


if __name__ == "__main__":
    main()
