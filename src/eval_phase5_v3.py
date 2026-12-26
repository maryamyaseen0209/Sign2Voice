"""[RESEARCH UPGRADE · Phase 5] Statistical analysis (10,000-rep cluster bootstrap),
synthetic robustness evaluation, StratifiedGroupKFold verification, and class-wise analysis.

Preserves all v2.0 checkpoints and `experiments/*` untouched.
Writes outputs to `research_upgrade/phase5/`.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold

from .ablation_v3 import load_v3_checkpoint, load_v3_splits
from .data_pipeline_v3 import load_v3_config
from .metrics import load_checkpoint_model, predict_proba
from .modern_baselines_v3 import HGNWrappedModel
from .baselines import build_model
from .utils import PROJECT_ROOT, get_device, load_json, resample, save_json


def _present_macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    present = np.unique(y_true)
    f1s = []
    for c in present:
        yt_c = y_true == c
        yp_c = y_pred == c
        tp = int(np.sum(yt_c & yp_c))
        denom = int(np.sum(yt_c) + np.sum(yp_c))
        f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)
    return float(np.mean(f1s))


def cluster_bootstrap_ci(
    y_true: np.ndarray,
    y_pred_a: np.ndarray,
    y_pred_b: np.ndarray | None,
    groups: np.ndarray,
    n_boot: int = 10000,
    seed: int = 42,
) -> dict:
    """Cluster-aware bootstrap resampling over `groups` (recording take-blocks)."""
    rng = np.random.default_rng(seed)
    unique_groups = np.unique(groups)
    group_to_idx = [np.flatnonzero(groups == g) for g in unique_groups]
    n_g = len(unique_groups)

    f1_a = _present_macro_f1(y_true, y_pred_a)
    f1_b = _present_macro_f1(y_true, y_pred_b) if y_pred_b is not None else None

    boot_a = np.empty(n_boot, dtype=np.float64)
    boot_diff = np.empty(n_boot, dtype=np.float64) if y_pred_b is not None else None

    for b in range(n_boot):
        sampled = rng.integers(0, n_g, size=n_g)
        idx = np.concatenate([group_to_idx[g] for g in sampled])
        yt = y_true[idx]
        fa = _present_macro_f1(yt, y_pred_a[idx])
        boot_a[b] = fa
        if y_pred_b is not None:
            fb = _present_macro_f1(yt, y_pred_b[idx])
            boot_diff[b] = fa - fb

    out = {
        "macro_f1_a": round(f1_a, 4),
        "ci95_low_a": round(float(np.percentile(boot_a, 2.5)), 4),
        "ci95_high_a": round(float(np.percentile(boot_a, 97.5)), 4),
    }
    if y_pred_b is not None and boot_diff is not None:
        diff_obs = f1_a - f1_b
        p_val = float(2.0 * min(np.mean(boot_diff <= 0), np.mean(boot_diff >= 0)))
        out.update({
            "macro_f1_b": round(f1_b, 4),
            "diff_a_minus_b": round(diff_obs, 4),
            "diff_ci95_low": round(float(np.percentile(boot_diff, 2.5)), 4),
            "diff_ci95_high": round(float(np.percentile(boot_diff, 97.5)), 4),
            "paired_bootstrap_p": round(min(p_val, 1.0), 6),
        })
    return out


# --------------------------------------------------------------------------- synthetic perturbations
def apply_synthetic_perturbation(raw_X: np.ndarray, kind: str, level: float, seed: int = 42) -> np.ndarray:
    """Apply controlled synthetic perturbations to raw [N, T, 126] landmarks (no mirroring)."""
    rng = np.random.default_rng(seed)
    N, T, _ = raw_X.shape
    out = raw_X.reshape(N, T, 2, 21, 3).copy()
    present = np.abs(out).sum(axis=(-1, -2)) > 1e-4  # [N, T, 2]

    if kind == "clean":
        return raw_X.copy()
    elif kind == "translation":
        shifts = rng.uniform(-level, level, size=(N, 1, 1, 1, 2)).astype(np.float32)
        out[..., :2] += shifts
    elif kind == "scale":
        # scale around each frame's present mean
        for i in range(N):
            if present[i].any():
                c = out[i][present[i]][..., :2].reshape(-1, 2).mean(0)
                out[i, ..., :2] = (out[i, ..., :2] - c) * level + c
                out[i, ..., 2] *= level
    elif kind == "rotation":
        rad = np.deg2rad(rng.uniform(-level, level, size=N))
        for i in range(N):
            if present[i].any():
                c = out[i][present[i]][..., :2].reshape(-1, 2).mean(0)
                ca, sa = np.cos(rad[i]), np.sin(rad[i])
                rot = np.array([[ca, -sa], [sa, ca]], dtype=np.float32)
                out[i, ..., :2] = (out[i, ..., :2] - c) @ rot.T + c
    elif kind == "coord_noise":
        out += rng.normal(0.0, level, size=out.shape).astype(np.float32)
    elif kind == "landmark_mask":
        k_drop = int(level)
        for i in range(N):
            for h in range(2):
                joints = rng.choice(21, size=k_drop, replace=False)
                out[i, :, h, joints, :] = 0.0
    elif kind == "missing_frames":
        for i in range(N):
            drop = rng.random(T) < level
            out[i, drop] = 0.0
            present[i, drop] = False
    elif kind == "temporal_drop":
        flat = out.reshape(N, T, 126)
        res = np.empty_like(flat)
        for i in range(N):
            keep = rng.random(T) >= level
            keep[0] = True
            keep[-1] = True
            res[i] = resample(flat[i, keep], T)
        return res
    elif kind == "speed_variation":
        flat = out.reshape(N, T, 126)
        res = np.empty_like(flat)
        for i in range(N):
            a0 = int(round(level * T))
            a1 = max(a0 + 5, T - int(round(level * T)))
            res[i] = resample(flat[i, a0:a1], T)
        return res
    else:
        raise ValueError(f"Unknown perturbation kind '{kind}'")

    out *= present[..., None, None]
    return out.reshape(N, T, 126).astype(np.float32)


def verify_stratified_group_kfold(split_csv: Path, n_splits: int = 5) -> pd.DataFrame:
    df = pd.read_csv(split_csv)
    y = df["label_key"].to_numpy()
    groups = df["group"].to_numpy()
    sgkf = StratifiedGroupKFold(n_splits=n_splits)
    rows = []
    for fold, (tr, va) in enumerate(sgkf.split(np.zeros(len(y)), y, groups), start=1):
        overlap = len(set(groups[tr]) & set(groups[va]))
        assert overlap == 0
        rows.append({
            "fold": fold,
            "train_clips": int(len(tr)),
            "val_clips": int(len(va)),
            "train_groups": int(len(set(groups[tr]))),
            "val_groups": int(len(set(groups[va]))),
            "group_overlap": overlap,
            "val_classes_present": int(len(np.unique(y[va]))),
            "total_classes": int(len(np.unique(y))),
        })
    return pd.DataFrame(rows)


def load_p4_model(ckpt_path: Path, scaler, device):
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    arch, use_hgn = ck["arch"], ck["use_hgn"]
    hgn_dim = 266 if use_hgn else 126
    core = build_model(arch, hgn_dim, 67, hidden=128, dropout=0.2, sequence_length=60)
    if use_hgn:
        model = HGNWrappedModel(core, scaler.mean_, scaler.scale_, hgn_mode="hgn5")
    else:
        core.register_buffer("temperature", torch.ones(1))
        model = core
    model.load_state_dict(ck["state_dict"])
    return model.to(device).eval()


def run_phase5_eval(cfg: dict, n_boot: int = 10000):
    p5_dir = PROJECT_ROOT / "research_upgrade" / "phase5"
    fig_dir = p5_dir / "figures"
    cw_dir = p5_dir / "classwise"
    for d in (p5_dir, fig_dir, cw_dir):
        d.mkdir(parents=True, exist_ok=True)

    device = get_device()
    data = load_v3_splits(cfg)
    scaler = data["scaler"]
    names = data["class_names"]
    K = len(names)
    Xte, yte = data["test"]
    Xmob, ymob = data["external_mobile_data"]
    Xweb, yweb = data["external_webcam_data"]

    # Recording groups for test, mobile, webcam
    sa_v3 = pd.read_csv(PROJECT_ROOT / "research_upgrade/phase1/split_assignments.csv")
    test_groups = sa_v3.loc[sa_v3["v3_split"] == "test", "group"].to_numpy()
    # External groups: 5-take blocks from data_manifest.csv
    dm = pd.read_csv(PROJECT_ROOT / "research_upgrade/phase1/dataset_manifest.csv")
    ext_mob_df = dm[(dm["source_subset"] == "mobile_data") & (dm["sample_status"] == "kept_for_external_evaluation")].sort_values(["label_key", "take_number"])
    ext_web_df = dm[(dm["source_subset"] == "webcam_data") & (dm["sample_status"] == "kept_for_external_evaluation")].sort_values(["label_key", "take_number"])
    mob_groups = ext_mob_df["recording_group"].to_numpy()
    web_groups = ext_web_df["recording_group"].to_numpy()

    # Load executed models
    hgn5_model, _ = load_v3_checkpoint(PROJECT_ROOT / "research_upgrade/phase3/checkpoints/HGN-5.pt", device)
    hgn_tcnn = load_p4_model(PROJECT_ROOT / "research_upgrade/phase4/checkpoints/hgn_tcnn_matched.pt", scaler, device)
    raw_tcnn = load_p4_model(PROJECT_ROOT / "research_upgrade/phase4/checkpoints/raw_tcnn_matched.pt", scaler, device)
    v2_mats, _ = load_checkpoint_model(PROJECT_ROOT / "saved_models/proposed/best_model.pt", device)
    v2_trans, _ = load_checkpoint_model(PROJECT_ROOT / "saved_models/baselines/baseline_4_transformer_best.pt", device)

    models = {
        "HGN-5_MATSNet_v3": hgn5_model,
        "HGN_TCNN_v3": hgn_tcnn,
        "Raw_TCNN_v3": raw_tcnn,
    }
    preds = {
        name: {
            "test": predict_proba(m, Xte, device).argmax(1),
            "mobile": predict_proba(m, Xmob, device).argmax(1),
            "webcam": predict_proba(m, Xweb, device).argmax(1),
        }
        for name, m in models.items()
    }
    # Also get v2.0 predictions using v2.0's own StandardScaler (load_splits)
    from .data_pipeline import load_splits
    from .utils import load_config
    v2_data = load_splits(load_config())
    preds["v2_MATSNet"] = {
        "test": predict_proba(v2_mats, v2_data["test"][0], device).argmax(1),
        "mobile": predict_proba(v2_mats, v2_data["external_mobile_data"][0], device).argmax(1),
        "webcam": predict_proba(v2_mats, v2_data["external_webcam_data"][0], device).argmax(1),
    }
    preds["v2_Transformer"] = {
        "test": predict_proba(v2_trans, v2_data["test"][0], device).argmax(1),
        "mobile": predict_proba(v2_trans, v2_data["external_mobile_data"][0], device).argmax(1),
        "webcam": predict_proba(v2_trans, v2_data["external_webcam_data"][0], device).argmax(1),
    }

    # 1. Statistical cluster-bootstrap comparisons (Part C)
    stat_rows = []
    comparisons = [
        ("HGN-5_MATSNet_v3", "Raw_TCNN_v3", "test", yte, test_groups),
        ("HGN-5_MATSNet_v3", "HGN_TCNN_v3", "test", yte, test_groups),
        ("HGN-5_MATSNet_v3", "Raw_TCNN_v3", "mobile", ymob, mob_groups),
        ("HGN-5_MATSNet_v3", "HGN_TCNN_v3", "mobile", ymob, mob_groups),
        ("HGN-5_MATSNet_v3", "Raw_TCNN_v3", "webcam", yweb, web_groups),
        ("HGN-5_MATSNet_v3", "HGN_TCNN_v3", "webcam", yweb, web_groups),
        ("v2_MATSNet", "v2_Transformer", "mobile", ymob, mob_groups),
        ("v2_MATSNet", "v2_Transformer", "webcam", yweb, web_groups),
    ]
    for ma, mb, split_name, y_arr, grp_arr in comparisons:
        res = cluster_bootstrap_ci(y_arr, preds[ma][split_name], preds[mb][split_name], grp_arr, n_boot=n_boot, seed=cfg["seed"])
        stat_rows.append({"model_a": ma, "model_b": mb, "eval_set": split_name, "n_clips": len(y_arr), "n_clusters": len(np.unique(grp_arr)), "n_boot": n_boot, **res})
    stat_df = pd.DataFrame(stat_rows)
    stat_df.to_csv(p5_dir / "statistical_results.csv", index=False)

    # 2. Synthetic robustness evaluation (Part D)
    raw_Xte = Xte * scaler.scale_.astype(np.float32) + scaler.mean_.astype(np.float32)
    perturb_grid = [
        ("clean", [0.0]),
        ("translation", [0.05, 0.15, 0.30]),
        ("scale", [0.70, 1.30, 1.60]),
        ("rotation", [10.0, 25.0, 45.0]),
        ("coord_noise", [0.005, 0.015, 0.030]),
        ("landmark_mask", [2, 5, 10]),
        ("missing_frames", [0.10, 0.30, 0.50]),
        ("temporal_drop", [0.15, 0.30, 0.50]),
        ("speed_variation", [0.10, 0.20, 0.30]),
    ]
    rob_rows = []
    for kind, levels in perturb_grid:
        for lvl in levels:
            pert_raw = apply_synthetic_perturbation(raw_Xte, kind, lvl, seed=cfg["seed"])
            pert_std = ((pert_raw - scaler.mean_) / scaler.scale_).astype(np.float32)
            for mname, m in models.items():
                yp = predict_proba(m, pert_std, device).argmax(1)
                rob_rows.append({
                    "model": mname,
                    "perturbation": kind,
                    "level": lvl,
                    "test_accuracy": round(float((yp == yte).mean()), 4),
                    "test_macro_f1": round(_present_macro_f1(yte, yp), 4),
                })
    rob_df = pd.DataFrame(rob_rows)
    rob_df.to_csv(p5_dir / "robustness_results.csv", index=False)

    # 3. StratifiedGroupKFold verification (Part B)
    cv_df = verify_stratified_group_kfold(PROJECT_ROOT / "research_upgrade/phase1/split_assignments.csv", n_splits=5)
    cv_df.to_csv(p5_dir / "cross_validation_results.csv", index=False)

    # 4. Class-wise analysis for HGN-5_MATSNet_v3 (Part E)
    common_61 = sorted(set(np.unique(ymob).tolist()) & set(np.unique(yweb).tolist()))
    mob_mask = np.isin(ymob, common_61)
    for split_name, y_arr, p_arr in [
        ("test_67", yte, preds["HGN-5_MATSNet_v3"]["test"]),
        ("mobile_67", ymob, preds["HGN-5_MATSNet_v3"]["mobile"]),
        ("mobile_61_common", ymob[mob_mask], preds["HGN-5_MATSNet_v3"]["mobile"][mob_mask]),
        ("webcam_61", yweb, preds["HGN-5_MATSNet_v3"]["webcam"]),
    ]:
        present = np.unique(y_arr)
        rep = pd.DataFrame(classification_report(y_arr, p_arr, labels=present, target_names=[names[i] for i in present], output_dict=True, zero_division=0)).T
        rep.to_csv(cw_dir / f"HGN5_{split_name}_per_class.csv")
        cm = confusion_matrix(y_arr, p_arr, labels=np.arange(K))
        pd.DataFrame(cm, index=names, columns=names).to_csv(cw_dir / f"HGN5_{split_name}_cm.csv")

    # Top confused pairs on mobile_67
    mob_pairs = pd.DataFrame({"true": [names[i] for i in ymob], "pred": [names[i] for i in preds["HGN-5_MATSNet_v3"]["mobile"]]})
    top_conf = mob_pairs[mob_pairs.true != mob_pairs.pred].groupby(["true", "pred"]).size().sort_values(ascending=False).head(15).reset_index(name="count")
    top_conf.to_csv(cw_dir / "HGN5_mobile_top_confusions.csv", index=False)

    # 5. Publication-quality plots
    fig, ax = plt.subplots(figsize=(10, 4.2))
    for kind in ("translation", "scale", "rotation", "coord_noise"):
        sub = rob_df[(rob_df["perturbation"] == kind) & (rob_df["model"] == "HGN-5_MATSNet_v3")]
        ax.plot(range(len(sub)), sub["test_macro_f1"] * 100, marker="o", label=f"HGN-5 ({kind})")
        sub_r = rob_df[(rob_df["perturbation"] == kind) & (rob_df["model"] == "Raw_TCNN_v3")]
        ax.plot(range(len(sub_r)), sub_r["test_macro_f1"] * 100, marker="x", ls="--", label=f"Raw-TCNN ({kind})")
    ax.set_xticks([0, 1, 2], ["Low", "Medium", "High"])
    ax.set_ylabel("Synthetic Test Macro-F1 (%)")
    ax.set_ylim(0, 105)
    ax.set_title("Synthetic Robustness: HGN-5 vs Raw-TCNN (not real external devices)")
    ax.legend(ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "synthetic_robustness_spatial.png", dpi=150)
    plt.close(fig)

    return stat_df, rob_df, cv_df


def main():
    parser = argparse.ArgumentParser(description="Run Phase 5 statistical, robustness, and class-wise evaluation")
    parser.add_argument("--config", default="configs/config_v3.yaml")
    parser.add_argument("--n-boot", type=int, default=10000)
    args = parser.parse_args()
    cfg = load_v3_config(args.config)
    stat_df, rob_df, cv_df = run_phase5_eval(cfg, n_boot=args.n_boot)
    print("=== Statistical Cluster Bootstrap (10,000 reps) ===")
    print(stat_df[["model_a", "model_b", "eval_set", "macro_f1_a", "macro_f1_b", "diff_a_minus_b", "diff_ci95_low", "diff_ci95_high", "paired_bootstrap_p"]].to_string(index=False))
    print("\n=== Synthetic Robustness Summary ===")
    print(rob_df.pivot(index=["perturbation", "level"], columns="model", values="test_macro_f1").to_string())


if __name__ == "__main__":
    main()
