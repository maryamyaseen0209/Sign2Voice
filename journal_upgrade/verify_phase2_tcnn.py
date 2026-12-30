"""Sign2Voice-PK | Journal Research Upgrade (Phase 2) — Independent Verification & Aggregation.

Loads all 10 Temporal CNN checkpoints (Raw & HGN-5 across seeds 21, 42, 63, 84, 105):
1. For reused seed-42 checkpoints from Phase 1 (`research_upgrade/phase4/checkpoints/`), runs
   inference-only evaluation to materialize `predictions.npz` (with labels & sample IDs) and
   `metrics.json` under `journal_upgrade/runs/<model>/seed_42_reused/` (never modifying originals).
2. For all 8 newly trained runs under `journal_upgrade/runs/<model>/seed_<seed>/`, independently
   loads each checkpoint, verifies finite tensors, reloads saved `predictions.npz`, recomputes
   all 67-class and common 61-class metrics from scratch, and asserts agreement with `metrics.json`.
3. Generates:
   - TCNN_FIVE_SEED_RESULTS.csv
   - TCNN_PAIRED_DIFFERENCES.csv
4. Updates EXPERIMENT_REGISTRY.csv ONLY for verified runs.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from journal_upgrade.run_experiment import (
    DEFAULT_CONFIG,
    DEFAULT_RUNS_ROOT,
    MODEL_SPECS,
    atomic_write_json,
    build_model_for_key,
    compute_all_eval_metrics,
    evaluate_run_status,
    get_split_fingerprint,
    load_locked_v3_data,
    read_json,
    sha256_file,
    utc_now,
    validate_checkpoint_file,
)
from src.data_pipeline_v3 import load_v3_config
from src.metrics import classification_metrics, count_parameters, predict_proba
from src.utils import get_device

SEEDS = [21, 42, 63, 84, 105]
MODELS = ["raw_tcnn", "hgn_tcnn"]

LEGACY_SEED42 = {
    "raw_tcnn": ROOT / "research_upgrade" / "phase4" / "checkpoints" / "raw_tcnn_matched.pt",
    "hgn_tcnn": ROOT / "research_upgrade" / "phase4" / "checkpoints" / "hgn_tcnn_matched.pt",
}
LEGACY_PHASE4_CSV = ROOT / "PaperRuns" / "research_upgrade" / "phase4" / "baseline_comparison_v3.csv"


def verify_seed42_reused(model_key: str, data: dict[str, Any], tc: dict[str, Any], device) -> dict[str, Any]:
    ckpt_path = LEGACY_SEED42[model_key]
    ok, errs = validate_checkpoint_file(ckpt_path, expected_seed=42)
    if not ok:
        raise RuntimeError(f"Seed-42 checkpoint failed integrity check for {model_key}: {errs}")

    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    model, _ = build_model_for_key(model_key, data, tc, device)
    model.load_state_dict(ck["state_dict"])
    model.eval()

    test_prob = predict_proba(model, data["test"][0], device)
    mobile_prob = predict_proba(model, data["external_mobile_data"][0], device)
    webcam_prob = predict_proba(model, data["external_webcam_data"][0], device)

    out_dir = DEFAULT_RUNS_ROOT / model_key / "seed_42_reused"
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_path = out_dir / "predictions.npz"
    np.savez_compressed(
        pred_path,
        test_prob=test_prob,
        test_y=data["test"][1],
        test_ids=data["test_ids"],
        mobile_prob=mobile_prob,
        mobile_y=data["external_mobile_data"][1],
        mobile_ids=data["external_mobile_data_ids"],
        webcam_prob=webcam_prob,
        webcam_y=data["external_webcam_data"][1],
        webcam_ids=data["external_webcam_data_ids"],
    )

    eval_metrics = compute_all_eval_metrics(data, test_prob, mobile_prob, webcam_prob, classification_metrics)
    p4_df = pd.read_csv(LEGACY_PHASE4_CSV)
    legacy_tag = MODEL_SPECS[model_key]["legacy_tag"]
    row_p4 = p4_df[p4_df["tag"] == legacy_tag].iloc[0]

    # Assert agreement with Phase 1 reported seed-42 metrics
    for k_new, k_old in [("test_macro_f1", "macro_f1"), ("mobile_macro_f1", "phone_macro_f1"), ("webcam_macro_f1", "webcam_macro_f1")]:
        diff = abs(float(eval_metrics[k_new]) - float(row_p4[k_old]))
        if diff > 1e-3:
            raise AssertionError(f"Seed-42 metric mismatch for {model_key} {k_new}: recomputed={eval_metrics[k_new]} vs p4={row_p4[k_old]}")

    n_params = count_parameters(model)
    rec = {
        "model_key": model_key,
        "seed": 42,
        "source": "reused_phase1_verified",
        "params": int(n_params),
        "params_M": round(n_params / 1e6, 4),
        "best_val_epoch": int(ck["best_epoch"]),
        "val_macro_f1": round(float(ck["val_metrics"]["macro_f1"]), 4),
        "train_time_s": round(float(row_p4["train_time_s"]), 1),
        "temperature": round(float(ck["temperature"]), 4),
        **eval_metrics,
        "checkpoint_path": str(ckpt_path.relative_to(ROOT)).replace("\\", "/"),
        "predictions_path": str(pred_path.relative_to(ROOT)).replace("\\", "/"),
        "checkpoint_sha256": sha256_file(ckpt_path),
        "predictions_sha256": sha256_file(pred_path),
        "history_path": "",
        "config_path": "configs/config_v3.yaml",
        "metrics_path": str((out_dir / "metrics.json").relative_to(ROOT)).replace("\\", "/"),
        "verified_at": utc_now(),
    }
    atomic_write_json(out_dir / "metrics.json", rec)
    return rec


def verify_new_run(model_key: str, seed: int, data: dict[str, Any], tc: dict[str, Any], device) -> dict[str, Any]:
    run_dir = DEFAULT_RUNS_ROOT / model_key / f"seed_{seed}"
    rep = evaluate_run_status(run_dir, expected_seed=seed)
    if rep["status"] != "completed":
        raise RuntimeError(f"Run {model_key} seed={seed} is NOT completed: {rep['status']} {rep['reasons']}")

    ckpt_path = run_dir / "checkpoint.pt"
    pred_path = run_dir / "predictions.npz"
    met_path = run_dir / "metrics.json"
    saved_metrics = read_json(met_path)

    # 1. Reload checkpoint & confirm fresh inference matches saved predictions
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    model, _ = build_model_for_key(model_key, data, tc, device)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    fresh_test_prob = predict_proba(model, data["test"][0], device)

    with np.load(pred_path, allow_pickle=False) as z:
        test_prob = z["test_prob"]
        mobile_prob = z["mobile_prob"]
        webcam_prob = z["webcam_prob"]
        # Confirm labels and IDs are present & match locked v3 data
        assert np.array_equal(z["test_y"], data["test"][1]), "test_y mismatch"
        assert np.array_equal(z["mobile_y"], data["external_mobile_data"][1]), "mobile_y mismatch"
        assert np.array_equal(z["webcam_y"], data["external_webcam_data"][1]), "webcam_y mismatch"
        assert len(z["test_ids"]) == 499 and len(z["mobile_ids"]) == 2236 and len(z["webcam_ids"]) == 1219

    max_abs_diff = float(np.max(np.abs(fresh_test_prob - test_prob)))
    if max_abs_diff > 1e-4:
        raise AssertionError(f"Checkpoint inference != saved predictions for {model_key} s{seed}: max_diff={max_abs_diff}")

    # 2. Independently recompute all metrics from saved predictions
    recomp = compute_all_eval_metrics(data, test_prob, mobile_prob, webcam_prob, classification_metrics)
    for k, v in recomp.items():
        if k in saved_metrics and abs(float(v) - float(saved_metrics[k])) > 1e-4:
            raise AssertionError(f"Metric mismatch for {model_key} s{seed} {k}: recomp={v} vs saved={saved_metrics[k]}")

    n_params = count_parameters(model)
    return {
        "model_key": model_key,
        "seed": int(seed),
        "source": "trained_phase2",
        "params": int(n_params),
        "params_M": round(n_params / 1e6, 4),
        "best_val_epoch": int(ck["best_epoch"]),
        "val_macro_f1": round(float(saved_metrics["val_macro_f1"]), 4),
        "train_time_s": round(float(saved_metrics["train_time_s"]), 1),
        "temperature": round(float(ck["temperature"]), 4),
        **recomp,
        "checkpoint_path": str(ckpt_path.relative_to(ROOT)).replace("\\", "/"),
        "predictions_path": str(pred_path.relative_to(ROOT)).replace("\\", "/"),
        "checkpoint_sha256": sha256_file(ckpt_path),
        "predictions_sha256": sha256_file(pred_path),
        "history_path": str((run_dir / "history.csv").relative_to(ROOT)).replace("\\", "/"),
        "config_path": str((run_dir / "config.json").relative_to(ROOT)).replace("\\", "/"),
        "metrics_path": str(met_path.relative_to(ROOT)).replace("\\", "/"),
        "max_prob_repro_diff": round(max_abs_diff, 8),
        "verified_at": utc_now(),
    }


def main() -> None:
    cfg = load_v3_config(DEFAULT_CONFIG)
    tc = cfg["training_v3"]
    device = get_device()
    data = load_locked_v3_data()

    records: list[dict[str, Any]] = []
    for model_key in MODELS:
        for seed in SEEDS:
            print(f"Verifying {model_key} seed={seed}...", flush=True)
            if seed == 42:
                rec = verify_seed42_reused(model_key, data, tc, device)
            else:
                rec = verify_new_run(model_key, seed, data, tc, device)
            records.append(rec)
            print(f"  PASS | testF1={rec['test_macro_f1']:.4f} mobF1={rec['mobile_macro_f1']:.4f} webF1={rec['webcam_macro_f1']:.4f} xdevF1={rec['cross_device_macro_f1']:.4f} mob61F1={rec['mobile_common61_macro_f1']:.4f}")

    df = pd.DataFrame(records)
    # Append summary mean/std rows
    metric_cols = [
        "val_macro_f1", "train_time_s",
        "test_accuracy", "test_macro_f1", "test_weighted_f1", "test_macro_precision", "test_macro_recall",
        "test_log_loss", "test_ece",
        "mobile_accuracy", "mobile_macro_f1", "mobile_weighted_f1", "mobile_macro_precision", "mobile_macro_recall",
        "webcam_accuracy", "webcam_macro_f1", "webcam_weighted_f1", "webcam_macro_precision", "webcam_macro_recall",
        "cross_device_macro_f1",
        "test_common61_accuracy", "test_common61_macro_f1", "test_common61_weighted_f1", "test_common61_macro_precision", "test_common61_macro_recall",
        "mobile_common61_accuracy", "mobile_common61_macro_f1", "mobile_common61_weighted_f1", "mobile_common61_macro_precision", "mobile_common61_macro_recall",
        "webcam_common61_accuracy", "webcam_common61_macro_f1", "webcam_common61_weighted_f1", "webcam_common61_macro_precision", "webcam_common61_macro_recall",
        "cross_device_common61_macro_f1",
    ]
    summary_rows = []
    for model_key in MODELS:
        sub = df[df["model_key"] == model_key]
        mean_row = {"model_key": model_key, "seed": "mean", "source": "summary_5seed", "params": int(sub["params"].iloc[0]), "params_M": float(sub["params_M"].iloc[0])}
        std_row = {"model_key": model_key, "seed": "std", "source": "summary_5seed", "params": int(sub["params"].iloc[0]), "params_M": float(sub["params_M"].iloc[0])}
        for c in metric_cols:
            mean_row[c] = round(float(sub[c].mean()), 4)
            std_row[c] = round(float(sub[c].std(ddof=1)), 4)
        summary_rows.extend([mean_row, std_row])

    full_df = pd.concat([df, pd.DataFrame(summary_rows)], ignore_index=True)
    out_results = ROOT / "TCNN_FIVE_SEED_RESULTS.csv"
    full_df.to_csv(out_results, index=False)
    print(f"Wrote {out_results}")

    # Paired differences: HGN-5 Temporal CNN - Raw Temporal CNN
    diff_metrics = [
        "val_macro_f1",
        "test_accuracy", "test_macro_f1", "test_weighted_f1",
        "mobile_accuracy", "mobile_macro_f1",
        "webcam_accuracy", "webcam_macro_f1",
        "cross_device_macro_f1",
        "test_common61_macro_f1",
        "mobile_common61_macro_f1",
        "webcam_common61_macro_f1",
        "cross_device_common61_macro_f1",
        "test_log_loss", "test_ece",
    ]
    paired_rows = []
    for seed in SEEDS:
        r_raw = df[(df["model_key"] == "raw_tcnn") & (df["seed"] == seed)].iloc[0]
        r_hgn = df[(df["model_key"] == "hgn_tcnn") & (df["seed"] == seed)].iloc[0]
        pr = {"seed": seed}
        for c in diff_metrics:
            pr[f"delta_{c}"] = round(float(r_hgn[c]) - float(r_raw[c]), 4)
        paired_rows.append(pr)
    pdf = pd.DataFrame(paired_rows)
    mean_d = {"seed": "mean"}
    std_d = {"seed": "std"}
    min_d = {"seed": "min"}
    max_d = {"seed": "max"}
    for c in diff_metrics:
        col = f"delta_{c}"
        mean_d[col] = round(float(pdf[col].mean()), 4)
        std_d[col] = round(float(pdf[col].std(ddof=1)), 4)
        min_d[col] = round(float(pdf[col].min()), 4)
        max_d[col] = round(float(pdf[col].max()), 4)
    pdf = pd.concat([pdf, pd.DataFrame([mean_d, std_d, min_d, max_d])], ignore_index=True)
    out_paired = ROOT / "TCNN_PAIRED_DIFFERENCES.csv"
    pdf.to_csv(out_paired, index=False)
    print(f"Wrote {out_paired}")

    # Update EXPERIMENT_REGISTRY.csv ONLY for verified runs
    reg_path = ROOT / "EXPERIMENT_REGISTRY.csv"
    reg = pd.read_csv(reg_path)
    for rec in records:
        exp_id = f"{rec['model_key']}_s{rec['seed']}"
        mask = reg["experiment_id"] == exp_id
        if not mask.any():
            continue
        if rec["source"] == "trained_phase2":
            reg.loc[mask, "status"] = "completed"
            reg.loc[mask, "checkpoint_exists"] = True
            reg.loc[mask, "checkpoint_valid"] = True
            reg.loc[mask, "history_exists"] = True
            reg.loc[mask, "config_exists"] = True
            reg.loc[mask, "predictions_exists"] = True
            reg.loc[mask, "metrics_exists"] = True
            reg.loc[mask, "history_path"] = rec["history_path"]
            reg.loc[mask, "config_path"] = rec["config_path"]
            reg.loc[mask, "notes"] = "Phase 2 trained, independently verified from checkpoint & predictions"
        else:
            # Reused seed 42: checkpoint+config+predictions+metrics verified; no per-run training history CSV
            reg.loc[mask, "status"] = "invalid"
            reg.loc[mask, "predictions_exists"] = True
            reg.loc[mask, "notes"] = "Seed 42 reused (verified ckpt+preds+metrics; missing original history.csv)"
        reg.loc[mask, "checkpoint_sha256"] = rec["checkpoint_sha256"]
        reg.loc[mask, "best_val_epoch"] = rec["best_val_epoch"]
        reg.loc[mask, "val_macro_f1"] = rec["val_macro_f1"]
        reg.loc[mask, "test_macro_f1"] = rec["test_macro_f1"]
        reg.loc[mask, "mobile_macro_f1"] = rec["mobile_macro_f1"]
        reg.loc[mask, "webcam_macro_f1"] = rec["webcam_macro_f1"]
        reg.loc[mask, "cross_device_macro_f1"] = rec["cross_device_macro_f1"]
        reg.loc[mask, "checkpoint_path"] = rec["checkpoint_path"]
        reg.loc[mask, "predictions_path"] = rec["predictions_path"]
        reg.loc[mask, "metrics_path"] = rec["metrics_path"]

    reg.to_csv(reg_path, index=False)
    print(f"Updated {reg_path}")


if __name__ == "__main__":
    main()
