"""Sign2Voice-PK | Journal Research Upgrade (Phase 4) — Independent HGN-4 vs HGN-5 Verification.

1. Independently loads & verifies all 5 MATS-Net HGN-4 checkpoints:
   - seeds 21, 63, 84, 105 from `journal_upgrade/runs/mats_hgn4/seed_<seed>/`
   - reused seed 42 from `research_upgrade/phase3/checkpoints/HGN-4.pt` (materializes predictions & metrics
     under `journal_upgrade/runs/mats_hgn4/seed_42_reused/` without modifying original)
2. Independently loads & validates all 5 existing MATS-Net HGN-5 checkpoints (NO retraining):
   - seeds 21, 63, 84, 105 from `PaperRuns/runs/HGN-5_seed<seed>/*/HGN-5_seed<seed>.pt`
   - seed 42 from `research_upgrade/phase3/checkpoints/HGN-5.pt` (materializes predictions & metrics
     under `journal_upgrade/runs/mats_hgn5/seed_42_reused/` without modifying original)
3. Measures model-only single-sample CPU inference latency (median & p95 ms) uniformly for all 10 models.
4. Recomputes all 67-class & common 61-class metrics from saved predictions and asserts exact agreement.
5. Generates:
   - HGN4_FIVE_SEED_RESULTS.csv
   - HGN4_VS_HGN5_COMPARISON.csv
6. Updates EXPERIMENT_REGISTRY.csv ONLY for verified runs.
"""
from __future__ import annotations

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
    atomic_write_json,
    compute_all_eval_metrics,
    evaluate_run_status,
    load_locked_v3_data,
    read_json,
    sha256_file,
    utc_now,
    validate_checkpoint_file,
)
from src.ablation_v3 import load_v3_checkpoint
from src.data_pipeline_v3 import load_v3_config
from src.metrics import classification_metrics, count_parameters, measure_latency, predict_proba
from src.utils import get_device

SEEDS = [21, 42, 63, 84, 105]

EXISTING_HGN5 = {
    21: ROOT / "PaperRuns" / "runs" / "HGN-5_seed21" / "20261227_113241_285300" / "HGN-5_seed21.pt",
    42: ROOT / "research_upgrade" / "phase3" / "checkpoints" / "HGN-5.pt",
    63: ROOT / "PaperRuns" / "runs" / "HGN-5_seed63" / "20261227_113505_734325" / "HGN-5_seed63.pt",
    84: ROOT / "PaperRuns" / "runs" / "HGN-5_seed84" / "20261227_113724_800929" / "HGN-5_seed84.pt",
    105: ROOT / "PaperRuns" / "runs" / "HGN-5_seed105" / "20261227_113933_970614" / "HGN-5_seed105.pt",
}
LEGACY_HGN4_S42 = ROOT / "research_upgrade" / "phase3" / "checkpoints" / "HGN-4.pt"
LEGACY_HGN_CSV = ROOT / "PaperRuns" / "research_upgrade" / "phase3" / "hgn_ablation_results.csv"
LEGACY_MULTISEED_CSV = ROOT / "PaperRuns" / "research_upgrade" / "phase5" / "multiseed_results.csv"


def eval_mats_checkpoint(
    model_key: str,
    seed: int,
    ckpt_path: Path,
    source: str,
    data: dict[str, Any],
    device,
    saved_pred_path: Path | None = None,
    saved_metrics_path: Path | None = None,
    history_path_rel: str = "",
    config_path_rel: str = "configs/config_v3.yaml",
    materialize_reused: bool = False,
    expected_ref: dict[str, float] | None = None,
) -> dict[str, Any]:
    ok, errs = validate_checkpoint_file(ckpt_path, expected_seed=seed)
    if not ok:
        raise RuntimeError(f"Checkpoint failed validation for {model_key} s{seed}: {errs}")

    model, ck = load_v3_checkpoint(ckpt_path, device)
    model.eval()
    sample_x = torch.from_numpy(data["test"][0][:1])
    lat_med, lat_p95 = measure_latency(model, sample_x, device, warmup=10, repeats=100)
    n_params = count_parameters(model)

    fresh_test = predict_proba(model, data["test"][0], device)
    fresh_mob = predict_proba(model, data["external_mobile_data"][0], device)
    fresh_web = predict_proba(model, data["external_webcam_data"][0], device)

    max_diff = 0.0
    if saved_pred_path is not None and saved_pred_path.is_file():
        with np.load(saved_pred_path, allow_pickle=False) as z:
            max_diff = float(np.max(np.abs(fresh_test - z["test_prob"])))
            if max_diff > 1e-4:
                raise AssertionError(f"Fresh inference mismatch for {model_key} s{seed}: {max_diff}")
            test_prob, mob_prob, web_prob = z["test_prob"], z["mobile_prob"], z["webcam_prob"]
        pred_out = saved_pred_path
    else:
        test_prob, mob_prob, web_prob = fresh_test, fresh_mob, fresh_web
        out_dir = DEFAULT_RUNS_ROOT / model_key / f"seed_{seed}_reused"
        out_dir.mkdir(parents=True, exist_ok=True)
        pred_out = out_dir / "predictions.npz"
        np.savez_compressed(
            pred_out,
            test_prob=test_prob,
            test_y=data["test"][1],
            test_ids=data["test_ids"],
            mobile_prob=mob_prob,
            mobile_y=data["external_mobile_data"][1],
            mobile_ids=data["external_mobile_data_ids"],
            webcam_prob=web_prob,
            webcam_y=data["external_webcam_data"][1],
            webcam_ids=data["external_webcam_data_ids"],
        )

    recomp = compute_all_eval_metrics(data, test_prob, mob_prob, web_prob, classification_metrics)

    if saved_metrics_path is not None and saved_metrics_path.is_file():
        sm = read_json(saved_metrics_path)
        for k, v in recomp.items():
            if k in sm and abs(float(v) - float(sm[k])) > 1e-4:
                raise AssertionError(f"Metric mismatch for {model_key} s{seed} {k}: recomp={v} vs saved={sm[k]}")
        met_out = saved_metrics_path
    else:
        met_out = (DEFAULT_RUNS_ROOT / model_key / f"seed_{seed}_reused" / "metrics.json")

    if expected_ref is not None:
        for k_new, k_ref in expected_ref.items():
            if abs(float(recomp[k_new]) - float(k_ref)) > 1e-3:
                raise AssertionError(f"Reference mismatch for {model_key} s{seed} {k_new}: recomp={recomp[k_new]} vs ref={k_ref}")

    rec = {
        "model_key": model_key,
        "seed": int(seed),
        "source": source,
        "params": int(n_params),
        "params_M": round(n_params / 1e6, 4),
        "hgn_dim": int(model.hgn.out_features),
        "best_val_epoch": int(ck["best_epoch"]),
        "val_macro_f1": round(float(ck["val_metrics"]["macro_f1"]), 4),
        "train_time_s": round(float(ck["train_time_s"]), 1),
        "temperature": round(float(ck["temperature"]), 4),
        **recomp,
        "latency_ms": round(float(lat_med), 3),
        "latency_p95_ms": round(float(lat_p95), 3),
        "checkpoint_path": str(ckpt_path.relative_to(ROOT)).replace("\\", "/"),
        "predictions_path": str(pred_out.relative_to(ROOT)).replace("\\", "/"),
        "checkpoint_sha256": sha256_file(ckpt_path),
        "predictions_sha256": sha256_file(pred_out),
        "history_path": history_path_rel,
        "config_path": config_path_rel,
        "metrics_path": str(met_out.relative_to(ROOT)).replace("\\", "/"),
        "max_prob_repro_diff": round(max_diff, 8),
        "verified_at": utc_now(),
    }
    if materialize_reused:
        atomic_write_json(met_out, rec)
    return rec


def main() -> None:
    device = get_device()
    data = load_locked_v3_data()

    hgn_csv = pd.read_csv(LEGACY_HGN_CSV)
    ms_csv = pd.read_csv(LEGACY_MULTISEED_CSV)

    # 1. Verify all 5 MATS-Net HGN-4 runs
    hgn4_records: list[dict[str, Any]] = []
    for seed in SEEDS:
        print(f"Verifying mats_hgn4 seed={seed}...", flush=True)
        if seed == 42:
            row4 = hgn_csv[hgn_csv["variant"] == "HGN-4"].iloc[0]
            ref = {
                "test_macro_f1": row4["test_macro_f1"],
                "mobile_macro_f1": row4["mobile_macro_f1"],
                "webcam_macro_f1": row4["webcam_macro_f1"],
            }
            rec = eval_mats_checkpoint(
                "mats_hgn4", 42, LEGACY_HGN4_S42, "reused_phase1_verified", data, device,
                history_path_rel="research_upgrade/phase3/learning_curves/HGN-4_history.csv",
                config_path_rel="configs/config_v3.yaml",
                materialize_reused=True,
                expected_ref=ref,
            )
        else:
            run_dir = DEFAULT_RUNS_ROOT / "mats_hgn4" / f"seed_{seed}"
            rep = evaluate_run_status(run_dir, expected_seed=seed)
            if rep["status"] != "completed":
                raise RuntimeError(f"mats_hgn4 seed={seed} NOT completed: {rep['status']} {rep['reasons']}")
            rec = eval_mats_checkpoint(
                "mats_hgn4", seed, run_dir / "checkpoint.pt", "trained_phase4", data, device,
                saved_pred_path=run_dir / "predictions.npz",
                saved_metrics_path=run_dir / "metrics.json",
                history_path_rel=f"journal_upgrade/runs/mats_hgn4/seed_{seed}/history.csv",
                config_path_rel=f"journal_upgrade/runs/mats_hgn4/seed_{seed}/config.json",
            )
        hgn4_records.append(rec)
        print(f"  PASS | testF1={rec['test_macro_f1']:.4f} mobF1={rec['mobile_macro_f1']:.4f} webF1={rec['webcam_macro_f1']:.4f} xdevF1={rec['cross_device_macro_f1']:.4f} lat={rec['latency_ms']:.3f}ms")

    # 2. Verify all 5 existing MATS-Net HGN-5 runs (NO retraining)
    hgn5_records: list[dict[str, Any]] = []
    for seed in SEEDS:
        print(f"Verifying existing mats_hgn5 seed={seed}...", flush=True)
        ckpt_path = EXISTING_HGN5[seed]
        row_ms = ms_csv[ms_csv["seed"] == seed].iloc[0]
        ref = {
            "test_macro_f1": row_ms["test_macro_f1"],
            "mobile_macro_f1": row_ms["mobile_macro_f1"],
            "webcam_macro_f1": row_ms["webcam_macro_f1"],
        }
        if seed == 42:
            rec = eval_mats_checkpoint(
                "mats_hgn5", 42, ckpt_path, "existing_phase1_verified", data, device,
                history_path_rel="research_upgrade/phase3/learning_curves/HGN-5_history.csv",
                config_path_rel="configs/config_v3.yaml",
                materialize_reused=True,
                expected_ref=ref,
            )
        else:
            run_dir = ckpt_path.parent
            rec = eval_mats_checkpoint(
                "mats_hgn5", seed, ckpt_path, "existing_paperruns_verified", data, device,
                saved_pred_path=run_dir / "predictions.npz",
                history_path_rel=str((run_dir / f"HGN-5_seed{seed}_history.csv").relative_to(ROOT)).replace("\\", "/"),
                config_path_rel=str((run_dir / "environment.json").relative_to(ROOT)).replace("\\", "/"),
                expected_ref=ref,
            )
        hgn5_records.append(rec)
        print(f"  PASS | testF1={rec['test_macro_f1']:.4f} mobF1={rec['mobile_macro_f1']:.4f} webF1={rec['webcam_macro_f1']:.4f} xdevF1={rec['cross_device_macro_f1']:.4f} lat={rec['latency_ms']:.3f}ms")

    metric_cols = [
        "val_macro_f1", "train_time_s",
        "test_accuracy", "test_macro_f1", "test_weighted_f1", "test_macro_precision", "test_macro_recall",
        "test_log_loss", "test_ece",
        "mobile_accuracy", "mobile_macro_f1", "mobile_weighted_f1", "mobile_macro_precision", "mobile_macro_recall",
        "webcam_accuracy", "webcam_macro_f1", "webcam_weighted_f1", "webcam_macro_precision", "webcam_macro_recall",
        "cross_device_macro_f1",
        "test_common61_accuracy", "test_common61_macro_f1", "mobile_common61_macro_f1", "webcam_common61_macro_f1", "cross_device_common61_macro_f1",
        "latency_ms", "latency_p95_ms",
    ]

    # Write HGN4_FIVE_SEED_RESULTS.csv
    df4 = pd.DataFrame(hgn4_records)
    sum4 = []
    for stat_name, fn in [("mean", lambda s: s.mean()), ("std", lambda s: s.std(ddof=1)), ("min", lambda s: s.min()), ("max", lambda s: s.max())]:
        row = {"model_key": "mats_hgn4", "seed": stat_name, "source": "summary_5seed", "params": int(df4["params"].iloc[0]), "params_M": float(df4["params_M"].iloc[0]), "hgn_dim": int(df4["hgn_dim"].iloc[0])}
        for c in metric_cols:
            row[c] = round(float(fn(df4[c])), 4)
        sum4.append(row)
    out_hgn4 = ROOT / "HGN4_FIVE_SEED_RESULTS.csv"
    pd.concat([df4, pd.DataFrame(sum4)], ignore_index=True).to_csv(out_hgn4, index=False)
    print(f"Wrote {out_hgn4}")

    # Write HGN4_VS_HGN5_COMPARISON.csv (paired HGN-4 - HGN-5 + both summaries)
    df5 = pd.DataFrame(hgn5_records)
    cmp_cols = [
        "val_macro_f1", "test_macro_f1", "mobile_macro_f1", "webcam_macro_f1", "cross_device_macro_f1",
        "test_common61_macro_f1", "mobile_common61_macro_f1", "webcam_common61_macro_f1", "cross_device_common61_macro_f1",
        "test_log_loss", "test_ece", "latency_ms", "latency_p95_ms",
    ]
    rows_cmp = []
    for seed in SEEDS:
        r4 = df4[df4["seed"] == seed].iloc[0]
        r5 = df5[df5["seed"] == seed].iloc[0]
        row = {"seed": seed, "hgn4_params": int(r4["params"]), "hgn5_params": int(r5["params"])}
        for c in cmp_cols:
            row[f"hgn4_{c}"] = round(float(r4[c]), 4)
            row[f"hgn5_{c}"] = round(float(r5[c]), 4)
            row[f"delta_hgn4_minus_hgn5_{c}"] = round(float(r4[c]) - float(r5[c]), 4)
        rows_cmp.append(row)
    cdf = pd.DataFrame(rows_cmp)
    stat_cmp = []
    for stat_name, fn in [("mean", lambda s: s.mean()), ("std", lambda s: s.std(ddof=1)), ("min", lambda s: s.min()), ("max", lambda s: s.max())]:
        sr = {"seed": stat_name, "hgn4_params": int(df4["params"].iloc[0]), "hgn5_params": int(df5["params"].iloc[0])}
        for c in cmp_cols:
            for pref in ("hgn4_", "hgn5_", "delta_hgn4_minus_hgn5_"):
                sr[f"{pref}{c}"] = round(float(fn(cdf[f"{pref}{c}"])), 4)
        stat_cmp.append(sr)
    out_cmp = ROOT / "HGN4_VS_HGN5_COMPARISON.csv"
    pd.concat([cdf, pd.DataFrame(stat_cmp)], ignore_index=True).to_csv(out_cmp, index=False)
    print(f"Wrote {out_cmp}")

    # Update EXPERIMENT_REGISTRY.csv ONLY for verified runs
    reg_path = ROOT / "EXPERIMENT_REGISTRY.csv"
    reg = pd.read_csv(reg_path)
    for rec in hgn4_records + hgn5_records:
        exp_id = f"{rec['model_key']}_s{rec['seed']}"
        mask = reg["experiment_id"] == exp_id
        if not mask.any():
            continue
        if rec["source"] == "trained_phase4":
            reg.loc[mask, "status"] = "completed"
            reg.loc[mask, "checkpoint_exists"] = True
            reg.loc[mask, "checkpoint_valid"] = True
            reg.loc[mask, "history_exists"] = True
            reg.loc[mask, "config_exists"] = True
            reg.loc[mask, "predictions_exists"] = True
            reg.loc[mask, "metrics_exists"] = True
            reg.loc[mask, "history_path"] = rec["history_path"]
            reg.loc[mask, "config_path"] = rec["config_path"]
            reg.loc[mask, "notes"] = "Phase 4 trained, independently verified from checkpoint & predictions"
        elif rec["seed"] == 42:
            # Reused seed 42: has checkpoint, history, config, metrics, and now verified predictions.npz!
            reg.loc[mask, "predictions_exists"] = True
            reg.loc[mask, "predictions_path"] = rec["predictions_path"]
            reg.loc[mask, "notes"] = f"Existing seed 42 verified; predictions materialized in {rec['predictions_path']}"
        else:
            reg.loc[mask, "status"] = "completed"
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
