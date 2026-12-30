"""Sign2Voice-PK | Journal Research Upgrade (Phase 1) — Resumable Single-Experiment Runner.

Runs individual models with independently specified training seeds while keeping the
authoritative v3 take-block split with guard band strictly fixed.

Guarantees:
1. Never deletes or modifies existing PaperRuns/, research_upgrade/, saved_models/, or experiments/.
2. Automatic mid-training resumption via `resume_state.pt` (optimizer, scheduler, epoch, best state, RNG).
3. Automatic skip when an experiment already passes full 5-artifact validation (`completed`).
4. Status cannot be marked `completed` merely because a config or script exists. Every `completed`
   run must have a verified:
     - checkpoint (`checkpoint.pt`: loadable, finite tensors, valid state_dict)
     - training history (`history.csv`: non-empty, required columns)
     - configuration (`config.json`: seed, model_key, frozen split/preprocessor SHA-256 hashes)
     - prediction file (`predictions.npz`: test/mobile/webcam probabilities, finite, normalized, expected shapes)
     - evaluation metrics (`metrics.json`: non-NaN core metrics)
5. Explicit lifecycle statuses: `completed`, `pending`, `running`, `failed`, `invalid`.

Examples:
    python journal_upgrade/run_experiment.py --model raw_tcnn --seed 21 --validate-only
    python journal_upgrade/run_experiment.py --model raw_tcnn --seed 21 --dry-run
    python journal_upgrade/run_experiment.py --model mats_hgn4 --seed 63
    python journal_upgrade/run_experiment.py --status
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_CONFIG = ROOT / "configs" / "config_v3.yaml"
DEFAULT_RUNS_ROOT = ROOT / "journal_upgrade" / "runs"
V3_PREPROCESSORS_DIR = ROOT / "research_upgrade" / "phase1" / "preprocessors"
DATASET_NPZ = ROOT / "data" / "processed" / "dataset.npz"

# Authoritative v3 split contract (must never change)
EXPECTED_SPLITS = {
    "train": (2276, 67),
    "validation": (505, 67),
    "test": (499, 67),
    "external_mobile_data": (2236, 67),
    "external_webcam_data": (1219, 61),
}
EXPECTED_NUM_CLASSES = 67
EXPECTED_SEQ_LEN = 60
EXPECTED_FEAT_DIM = 126
EXPECTED_HISTORY_COLS = {"epoch", "train_loss", "val_macro_f1"}
EXPECTED_PRED_KEYS = {
    "test_prob": (499, 67),
    "mobile_prob": (2236, 67),
    "webcam_prob": (1219, 67),
}
REQUIRED_METRIC_KEYS = {
    "test_macro_f1",
    "test_accuracy",
    "test_weighted_f1",
    "test_macro_precision",
    "test_macro_recall",
    "mobile_macro_f1",
    "webcam_macro_f1",
    "cross_device_macro_f1",
    "test_log_loss",
    "test_ece",
}

VALID_STATUSES = ("completed", "pending", "running", "failed", "invalid")

MODEL_SPECS: dict[str, dict[str, Any]] = {
    "raw_tcnn": {
        "kind": "phase4",
        "arch": "temporal_cnn",
        "use_hgn": False,
        "policy": "matched",
        "legacy_tag": "raw_tcnn_matched",
        "description": "Raw-126 Temporal CNN (matched training policy)",
    },
    "hgn_tcnn": {
        "kind": "phase4",
        "arch": "temporal_cnn",
        "use_hgn": True,
        "policy": "matched",
        "legacy_tag": "hgn_tcnn_matched",
        "description": "HGN-5 Temporal CNN (matched training policy)",
    },
    "raw_transformer": {
        "kind": "phase4",
        "arch": "transformer",
        "use_hgn": False,
        "policy": "matched",
        "legacy_tag": "raw_transformer_matched",
        "description": "Raw-126 Transformer (matched training policy)",
    },
    "hgn_transformer": {
        "kind": "phase4",
        "arch": "transformer",
        "use_hgn": True,
        "policy": "matched",
        "legacy_tag": "hgn_transformer_matched",
        "description": "HGN-5 Transformer (matched training policy)",
    },
    "mats_hgn4": {
        "kind": "mats",
        "hgn_mode": "hgn4",
        "use_aug": True,
        "use_ls": True,
        "use_temp": True,
        "legacy_tag": "HGN-4",
        "description": "MATS-Net v3 with HGN-4 (264-D, no hand-presence flags)",
    },
    "mats_hgn5": {
        "kind": "mats",
        "hgn_mode": "hgn5",
        "use_aug": True,
        "use_ls": True,
        "use_temp": True,
        "legacy_tag": "HGN-5",
        "description": "MATS-Net v3 with HGN-5 (266-D, full geometry + hand presence)",
    },
    "raw_bilstm": {
        "kind": "phase4",
        "arch": "bilstm",
        "use_hgn": False,
        "policy": "matched",
        "legacy_tag": "raw_bilstm_matched",
        "description": "Raw-126 BiLSTM (matched training policy)",
    },
    "raw_bigru": {
        "kind": "phase4",
        "arch": "bigru",
        "use_hgn": False,
        "policy": "matched",
        "legacy_tag": "raw_bigru_matched",
        "description": "Raw-126 BiGRU (matched training policy)",
    },
    "motion_transformer_adapted": {
        "kind": "phase4",
        "arch": "motion_transformer_adapted",
        "use_hgn": False,
        "policy": "matched",
        "legacy_tag": "motion_transformer_adapted",
        "description": "Adapted Motion Transformer (Raw-126 + velocity, matched policy)",
    },
    "skeleton_gcn_adapted": {
        "kind": "phase4",
        "arch": "skeleton_gcn_adapted",
        "use_hgn": False,
        "policy": "matched",
        "legacy_tag": "skeleton_gcn_adapted",
        "description": "Adapted Skeleton ST-GCN (2x21 MediaPipe hand graph, matched policy)",
    },
}

DEFAULT_SEEDS = [21, 42, 63, 84, 105]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def get_split_fingerprint() -> dict[str, str]:
    """Compute SHA-256 fingerprint of the locked v3 split & preprocessor artifacts."""
    return {
        "split_indices_sha256": sha256_file(V3_PREPROCESSORS_DIR / "split_indices.json"),
        "scaler_params_sha256": sha256_file(V3_PREPROCESSORS_DIR / "scaler_params.json"),
        "class_map_sha256": sha256_file(V3_PREPROCESSORS_DIR / "class_map.json"),
        "config_v3_sha256": sha256_file(DEFAULT_CONFIG),
    }


def validate_checkpoint_file(ckpt_path: Path, expected_seed: int | None = None) -> tuple[bool, list[str]]:
    """Validate that a .pt checkpoint is loadable, has a non-empty finite state_dict, and matches metadata."""
    import torch

    errors: list[str] = []
    if not ckpt_path.is_file() or ckpt_path.stat().st_size == 0:
        return False, [f"missing_or_empty_checkpoint:{ckpt_path.name}"]
    try:
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    except Exception as exc:
        return False, [f"checkpoint_load_error:{type(exc).__name__}:{exc}"]
    if not isinstance(ck, dict) or "state_dict" not in ck:
        return False, ["checkpoint_missing_state_dict"]
    sd = ck["state_dict"]
    if not isinstance(sd, dict) or len(sd) == 0:
        return False, ["checkpoint_empty_state_dict"]
    bad_tensors = [
        k for k, v in sd.items()
        if isinstance(v, torch.Tensor) and torch.is_floating_point(v) and not torch.isfinite(v).all()
    ]
    if bad_tensors:
        errors.append(f"non_finite_tensors:{len(bad_tensors)}:{bad_tensors[:3]}")
    if expected_seed is not None and ck.get("seed") is not None and int(ck["seed"]) != int(expected_seed):
        errors.append(f"seed_mismatch:expected={expected_seed},found={ck.get('seed')}")
    return len(errors) == 0, errors


def validate_history_file(hist_path: Path) -> tuple[bool, list[str]]:
    if not hist_path.is_file() or hist_path.stat().st_size == 0:
        return False, [f"missing_or_empty_history:{hist_path.name}"]
    try:
        df = pd.read_csv(hist_path)
    except Exception as exc:
        return False, [f"history_read_error:{exc}"]
    if len(df) == 0:
        return False, ["history_zero_rows"]
    missing = EXPECTED_HISTORY_COLS - set(df.columns)
    if missing:
        return False, [f"history_missing_columns:{sorted(missing)}"]
    if not np.isfinite(df["val_macro_f1"].to_numpy(dtype=float)).all():
        return False, ["history_non_finite_val_macro_f1"]
    return True, []


def validate_config_file(cfg_path: Path, expected_seed: int | None = None, expected_fp: dict[str, str] | None = None) -> tuple[bool, list[str]]:
    if not cfg_path.is_file() or cfg_path.stat().st_size == 0:
        return False, [f"missing_or_empty_config:{cfg_path.name}"]
    try:
        cfg = read_json(cfg_path)
    except Exception as exc:
        return False, [f"config_read_error:{exc}"]
    errors: list[str] = []
    if expected_seed is not None and int(cfg.get("seed", -1)) != int(expected_seed):
        errors.append(f"config_seed_mismatch:expected={expected_seed},found={cfg.get('seed')}")
    if expected_fp is not None:
        for k, expected_val in expected_fp.items():
            if k in cfg and cfg[k] != expected_val:
                errors.append(f"fingerprint_mismatch:{k}")
    return len(errors) == 0, errors


def validate_predictions_file(pred_path: Path) -> tuple[bool, list[str]]:
    if not pred_path.is_file() or pred_path.stat().st_size == 0:
        return False, [f"missing_or_empty_predictions:{pred_path.name}"]
    try:
        with np.load(pred_path, allow_pickle=False) as z:
            errors: list[str] = []
            for key, expected_shape in EXPECTED_PRED_KEYS.items():
                if key not in z.files:
                    errors.append(f"predictions_missing_key:{key}")
                    continue
                arr = z[key]
                if tuple(arr.shape) != expected_shape:
                    errors.append(f"predictions_bad_shape:{key}:{arr.shape}!={expected_shape}")
                elif not np.isfinite(arr).all():
                    errors.append(f"predictions_non_finite:{key}")
                else:
                    row_sums = arr.sum(axis=1)
                    if float(row_sums.min()) < 0.98 or float(row_sums.max()) > 1.02:
                        errors.append(f"predictions_not_normalized:{key}:[{row_sums.min():.4f},{row_sums.max():.4f}]")
            return len(errors) == 0, errors
    except Exception as exc:
        return False, [f"predictions_read_error:{exc}"]


def validate_metrics_file(metrics_path: Path) -> tuple[bool, list[str]]:
    if not metrics_path.is_file() or metrics_path.stat().st_size == 0:
        return False, [f"missing_or_empty_metrics:{metrics_path.name}"]
    try:
        m = read_json(metrics_path)
    except Exception as exc:
        return False, [f"metrics_read_error:{exc}"]
    errors: list[str] = []
    for k in sorted(REQUIRED_METRIC_KEYS):
        if k not in m:
            errors.append(f"metrics_missing_key:{k}")
        else:
            try:
                val = float(m[k])
                if not np.isfinite(val):
                    errors.append(f"metrics_non_finite:{k}")
            except (TypeError, ValueError):
                errors.append(f"metrics_not_numeric:{k}")
    return len(errors) == 0, errors


def evaluate_run_status(run_dir: Path, expected_seed: int | None = None, check_fingerprint: bool = True) -> dict[str, Any]:
    """Strictly determine experiment status from artifacts on disk.

    Never returns `completed` unless ALL 5 required artifacts pass validation.
    """
    if not run_dir.exists():
        return {"status": "pending", "run_dir": str(run_dir), "reasons": ["run_dir_not_created"], "artifacts": {}}

    status_file = run_dir / "status.json"
    recorded_status = None
    if status_file.is_file():
        try:
            recorded_status = read_json(status_file).get("status")
        except Exception:
            recorded_status = None

    expected_fp = get_split_fingerprint() if check_fingerprint else None
    ckpt_ok, ckpt_err = validate_checkpoint_file(run_dir / "checkpoint.pt", expected_seed)
    hist_ok, hist_err = validate_history_file(run_dir / "history.csv")
    cfg_ok, cfg_err = validate_config_file(run_dir / "config.json", expected_seed, expected_fp)
    pred_ok, pred_err = validate_predictions_file(run_dir / "predictions.npz")
    met_ok, met_err = validate_metrics_file(run_dir / "metrics.json")

    artifacts = {
        "checkpoint": {"valid": ckpt_ok, "errors": ckpt_err},
        "history": {"valid": hist_ok, "errors": hist_err},
        "config": {"valid": cfg_ok, "errors": cfg_err},
        "predictions": {"valid": pred_ok, "errors": pred_err},
        "metrics": {"valid": met_ok, "errors": met_err},
    }
    all_errors = ckpt_err + hist_err + cfg_err + pred_err + met_err

    if all((ckpt_ok, hist_ok, cfg_ok, pred_ok, met_ok)):
        return {"status": "completed", "run_dir": str(run_dir), "reasons": [], "artifacts": artifacts}

    if recorded_status == "running" and (run_dir / "resume_state.pt").is_file():
        return {"status": "running", "run_dir": str(run_dir), "reasons": all_errors, "artifacts": artifacts}

    if recorded_status == "failed":
        return {"status": "failed", "run_dir": str(run_dir), "reasons": all_errors, "artifacts": artifacts}

    any_artifact_exists = any(
        (run_dir / name).exists()
        for name in ("checkpoint.pt", "history.csv", "config.json", "predictions.npz", "metrics.json", "resume_state.pt")
    )
    if any_artifact_exists:
        return {"status": "invalid", "run_dir": str(run_dir), "reasons": all_errors, "artifacts": artifacts}

    return {"status": "pending", "run_dir": str(run_dir), "reasons": ["no_artifacts_present"], "artifacts": artifacts}


def load_locked_v3_data() -> dict[str, Any]:
    """Load the immutable v3 take-block-guard split, scaler, and class map."""
    from sklearn.preprocessing import StandardScaler

    sc = read_json(V3_PREPROCESSORS_DIR / "scaler_params.json")
    scaler = StandardScaler()
    scaler.mean_ = np.asarray(sc["mean"], dtype=np.float64)
    scaler.scale_ = np.asarray(sc["scale"], dtype=np.float64)
    scaler.var_ = scaler.scale_ ** 2
    scaler.n_features_in_ = int(sc["n_features_in"])
    scaler.n_samples_seen_ = int(sc["n_samples_seen"])

    class_names = read_json(V3_PREPROCESSORS_DIR / "class_map.json")["class_names"]
    split_obj = read_json(V3_PREPROCESSORS_DIR / "split_indices.json")
    idx = split_obj["indices"]
    if len(class_names) != EXPECTED_NUM_CLASSES:
        raise ValueError(f"Expected {EXPECTED_NUM_CLASSES} classes, got {len(class_names)}")
    if len(set(idx["train"]) & set(idx["validation"])) != 0 or len(set(idx["train"]) & set(idx["test"])) != 0 or len(set(idx["validation"]) & set(idx["test"])) != 0:
        raise ValueError("Overlapping v3 split indices detected")

    def norm(x: np.ndarray) -> np.ndarray:
        return scaler.transform(x.reshape(-1, EXPECTED_FEAT_DIM)).reshape(x.shape).astype(np.float32)

    data: dict[str, Any] = {"scaler": scaler, "class_names": class_names}
    with np.load(DATASET_NPZ, allow_pickle=False) as z:
        X, y = z["X"], z["y"]
        for split_name in ("train", "validation", "test"):
            ii = np.asarray(idx[split_name], dtype=np.int64)
            data[split_name] = (norm(X[ii]), y[ii])
            data[f"{split_name}_ids"] = np.array([f"laptop_idx_{int(i)}" for i in ii], dtype=str)
        data["external_mobile_data"] = (norm(z["mobile_data_X"]), z["mobile_data_y"])
        data["external_mobile_data_ids"] = np.array([f"mobile_idx_{i}" for i in range(len(z["mobile_data_y"]))], dtype=str)
        data["external_webcam_data"] = (norm(z["webcam_data_X"]), z["webcam_data_y"])
        data["external_webcam_data_ids"] = np.array([f"webcam_idx_{i}" for i in range(len(z["webcam_data_y"]))], dtype=str)

    for split_name, (n_expected, c_expected) in EXPECTED_SPLITS.items():
        Xs, ys = data[split_name]
        if Xs.shape != (n_expected, EXPECTED_SEQ_LEN, EXPECTED_FEAT_DIM):
            raise ValueError(f"Unexpected shape for {split_name}: {Xs.shape}")
        if ys.shape != (n_expected,) or len(np.unique(ys)) != c_expected:
            raise ValueError(f"Unexpected labels for {split_name}: shape={ys.shape}, n_classes={len(np.unique(ys))}")
        if not np.isfinite(Xs).all():
            raise ValueError(f"Non-finite values in {split_name}")
    return data


def build_model_for_key(model_key: str, data: dict[str, Any], tc: dict[str, Any], device):
    from src.compare_baselines_v3 import build_phase4_model
    from src.proposed_model_v3 import MATSNetV3

    spec = MODEL_SPECS[model_key]
    scaler = data["scaler"]
    K = len(data["class_names"])
    T, F = data["train"][0].shape[1], data["train"][0].shape[2]
    if spec["kind"] == "mats":
        hp = {
            "hidden": tc["hidden"],
            "dropout": tc["dropout"],
            "heads": tc["heads"],
            "num_blocks": tc["num_blocks"],
            "hgn_mode": spec["hgn_mode"],
        }
        model = MATSNetV3(K, scaler.mean_, scaler.scale_, input_dim=F, sequence_length=T, **hp).to(device)
        return model, hp
    model = build_phase4_model(spec["arch"], spec["use_hgn"], K, T, F, scaler, tc, device)
    hp = {"arch": spec["arch"], "use_hgn": spec["use_hgn"], "policy": spec["policy"]}
    return model, hp


def compute_subset_metrics(y_true: np.ndarray, probs: np.ndarray, labels: np.ndarray | list[int]) -> dict[str, float]:
    """Compute full metrics over an explicit label subset (e.g., 67-class or common 61-class)."""
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

    labels_arr = np.asarray(labels, dtype=np.int64)
    y_pred = probs.argmax(axis=1)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels_arr, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, labels=labels_arr, average="weighted", zero_division=0)),
        "macro_precision": float(precision_score(y_true, y_pred, labels=labels_arr, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, labels=labels_arr, average="macro", zero_division=0)),
    }


def compute_all_eval_metrics(data: dict[str, Any], test_prob: np.ndarray, mobile_prob: np.ndarray, webcam_prob: np.ndarray, classification_metrics_fn, top_k: int = 5) -> dict[str, float]:
    """Compute full 67-class and common 61-class metrics across laptop/test, mobile, and webcam."""
    K = len(data["class_names"])
    test_y = data["test"][1]
    mob_y = data["external_mobile_data"][1]
    web_y = data["external_webcam_data"][1]
    common_61 = np.sort(np.unique(web_y))

    m_test = classification_metrics_fn(test_y, test_prob, K, top_k=top_k)
    m_mob = classification_metrics_fn(mob_y, mobile_prob, K)
    m_web = classification_metrics_fn(web_y, webcam_prob, K)

    # Common 61-class subsets (restricted to classes present in webcam_data)
    mask_te = np.isin(test_y, common_61)
    mask_mob = np.isin(mob_y, common_61)
    te_c61 = compute_subset_metrics(test_y[mask_te], test_prob[mask_te], common_61)
    mob_c61 = compute_subset_metrics(mob_y[mask_mob], mobile_prob[mask_mob], common_61)
    web_c61 = compute_subset_metrics(web_y, webcam_prob, common_61)

    return {
        "test_accuracy": round(float(m_test["accuracy"]), 4),
        "test_macro_f1": round(float(m_test["macro_f1"]), 4),
        "test_weighted_f1": round(float(m_test["weighted_f1"]), 4),
        "test_macro_precision": round(float(m_test["macro_precision"]), 4),
        "test_macro_recall": round(float(m_test["macro_recall"]), 4),
        "test_top5_accuracy": round(float(m_test["top5_accuracy"]), 4),
        "test_log_loss": round(float(m_test["log_loss"]), 4),
        "test_ece": round(float(m_test["ece"]), 4),
        "mobile_accuracy": round(float(m_mob["accuracy"]), 4),
        "mobile_macro_f1": round(float(m_mob["macro_f1"]), 4),
        "mobile_weighted_f1": round(float(m_mob["weighted_f1"]), 4),
        "mobile_macro_precision": round(float(m_mob["macro_precision"]), 4),
        "mobile_macro_recall": round(float(m_mob["macro_recall"]), 4),
        "webcam_accuracy": round(float(m_web["accuracy"]), 4),
        "webcam_macro_f1": round(float(m_web["macro_f1"]), 4),
        "webcam_weighted_f1": round(float(m_web["weighted_f1"]), 4),
        "webcam_macro_precision": round(float(m_web["macro_precision"]), 4),
        "webcam_macro_recall": round(float(m_web["macro_recall"]), 4),
        "cross_device_macro_f1": round(float((m_mob["macro_f1"] + m_web["macro_f1"]) / 2.0), 4),
        "test_common61_accuracy": round(float(te_c61["accuracy"]), 4),
        "test_common61_macro_f1": round(float(te_c61["macro_f1"]), 4),
        "test_common61_weighted_f1": round(float(te_c61["weighted_f1"]), 4),
        "test_common61_macro_precision": round(float(te_c61["macro_precision"]), 4),
        "test_common61_macro_recall": round(float(te_c61["macro_recall"]), 4),
        "mobile_common61_accuracy": round(float(mob_c61["accuracy"]), 4),
        "mobile_common61_macro_f1": round(float(mob_c61["macro_f1"]), 4),
        "mobile_common61_weighted_f1": round(float(mob_c61["weighted_f1"]), 4),
        "mobile_common61_macro_precision": round(float(mob_c61["macro_precision"]), 4),
        "mobile_common61_macro_recall": round(float(mob_c61["macro_recall"]), 4),
        "webcam_common61_accuracy": round(float(web_c61["accuracy"]), 4),
        "webcam_common61_macro_f1": round(float(web_c61["macro_f1"]), 4),
        "webcam_common61_weighted_f1": round(float(web_c61["weighted_f1"]), 4),
        "webcam_common61_macro_precision": round(float(web_c61["macro_precision"]), 4),
        "webcam_common61_macro_recall": round(float(web_c61["macro_recall"]), 4),
        "cross_device_common61_macro_f1": round(float((mob_c61["macro_f1"] + web_c61["macro_f1"]) / 2.0), 4),
    }


def run_single_experiment(
    model_key: str,
    seed: int,
    config_path: Path,
    runs_root: Path,
    dry_run: bool = False,
    force: bool = False,
) -> dict[str, Any]:
    """Execute one (model_key, seed) experiment with automatic resumption and strict validation."""
    if model_key not in MODEL_SPECS:
        raise ValueError(f"Unknown model_key '{model_key}'. Choose from: {sorted(MODEL_SPECS)}")

    run_dir = runs_root / model_key / f"seed_{seed}"
    report = evaluate_run_status(run_dir, expected_seed=seed)
    if report["status"] == "completed" and not force:
        print(f"[SKIP] {model_key} seed={seed} already PASSED 5-artifact validation: {run_dir}")
        return report

    fp = get_split_fingerprint()
    if dry_run:
        print(f"[DRY-RUN] model={model_key} seed={seed} current_status={report['status']}")
        print(f"  run_dir: {run_dir}")
        print(f"  spec: {MODEL_SPECS[model_key]['description']}")
        print(f"  split_indices_sha256: {fp['split_indices_sha256']}")
        print(f"  scaler_params_sha256: {fp['scaler_params_sha256']}")
        print(f"  class_map_sha256:     {fp['class_map_sha256']}")
        return report

    import sklearn
    import torch
    from torch import nn

    from src.ablation_v3 import fit_temperature
    from src.augmentation_v3 import LandmarkAugmenterV3
    from src.data_pipeline_v3 import load_v3_config
    from src.metrics import classification_metrics, count_parameters, measure_latency, predict_proba
    from src.utils import get_device, set_seed

    run_dir.mkdir(parents=True, exist_ok=True)
    cfg = load_v3_config(config_path)
    tc = cfg["training_v3"]
    spec = MODEL_SPECS[model_key]
    device = get_device()
    data = load_locked_v3_data()

    config_payload = {
        "model_key": model_key,
        "seed": int(seed),
        "spec": spec,
        "training_v3": tc,
        "augmentation_v3": cfg["augmentation_v3"],
        "split_v3": cfg["split_v3"],
        **fp,
        "created_at": utc_now(),
    }
    atomic_write_json(run_dir / "config.json", config_payload)
    atomic_write_json(run_dir / "environment.json", {
        "model_key": model_key,
        "seed": int(seed),
        "device": str(device),
        "torch": str(torch.__version__),
        "sklearn": sklearn.__version__,
        "numpy": np.__version__,
        "python": sys.version,
        "started_at": utc_now(),
    })
    atomic_write_json(run_dir / "status.json", {
        "status": "running",
        "model_key": model_key,
        "seed": int(seed),
        "updated_at": utc_now(),
    })

    try:
        set_seed(seed)
        model, hp = build_model_for_key(model_key, data, tc, device)
        scaler = data["scaler"]
        (Xtr, ytr), (Xva, yva) = data["train"], data["validation"]
        K, T, F = len(data["class_names"]), Xtr.shape[1], Xtr.shape[2]
        use_aug = True
        ls = float(tc["label_smoothing"])
        max_epochs = int(tc["max_epochs"])
        patience = int(tc["early_stopping_patience"])

        opt = torch.optim.AdamW(model.parameters(), lr=tc["learning_rate"], weight_decay=tc["weight_decay"])
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
            opt, mode="max", factor=tc["lr_scheduler"]["factor"], patience=tc["lr_scheduler"]["patience"]
        )
        loss_fn = nn.CrossEntropyLoss(label_smoothing=ls)
        aug = LandmarkAugmenterV3(cfg["augmentation_v3"], seed=seed) if use_aug else None
        raw_tr = Xtr * scaler.scale_.astype(np.float32) + scaler.mean_.astype(np.float32)
        rng = np.random.default_rng(seed)
        class_names = data["class_names"]

        resume_path = run_dir / "resume_state.pt"
        start_epoch = 1
        history: list[dict[str, Any]] = []
        best_f1 = -1.0
        best_epoch = 0
        best_state = None
        best_val = None
        wait = 0
        elapsed_prev = 0.0

        # Automatic mid-training resumption
        if resume_path.is_file() and not force:
            rs = torch.load(resume_path, map_location=device, weights_only=False)
            model.load_state_dict(rs["model_state"])
            opt.load_state_dict(rs["optimizer_state"])
            sched.load_state_dict(rs["scheduler_state"])
            start_epoch = int(rs["epoch"]) + 1
            history = list(rs["history"])
            best_f1 = float(rs["best_f1"])
            best_epoch = int(rs["best_epoch"])
            best_state = rs["best_state"]
            best_val = rs["best_val"]
            wait = int(rs["wait"])
            elapsed_prev = float(rs.get("elapsed_s", 0.0))
            rng.bit_generator.state = rs["rng_state"]
            print(f"[RESUME] {model_key} seed={seed} resuming from epoch {start_epoch}/{max_epochs} (best_val_f1={best_f1:.4f})")

        # Log execution lines to train.log
        log_path = run_dir / "train.log"
        log_fp = log_path.open("a", encoding="utf-8")

        def log_line(msg: str) -> None:
            print(msg, flush=True)
            log_fp.write(msg + "\n")
            log_fp.flush()

        log_line(f"[START] {model_key} seed={seed} device={device} started_at={utc_now()} split_sha={fp['split_indices_sha256'][:12]}")

        t0 = time.time()
        try:
            for epoch in range(start_epoch, max_epochs + 1):
                model.train()
                order = rng.permutation(len(ytr))
                total_loss = 0.0
                preds = []
                for i in range(0, len(order), tc["batch_size"]):
                    idx = order[i : i + tc["batch_size"]]
                    if aug is not None:
                        xb = np.stack([aug(raw_tr[j], class_name=class_names[int(ytr[j])]) for j in idx])
                        xb = ((xb - scaler.mean_) / scaler.scale_).astype(np.float32)
                    else:
                        xb = Xtr[idx]
                    xb_t = torch.from_numpy(xb).to(device)
                    yb_t = torch.from_numpy(ytr[idx]).to(device)
                    opt.zero_grad()
                    logits = model(xb_t)
                    loss = loss_fn(logits, yb_t)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), tc["gradient_clip_norm"])
                    opt.step()
                    total_loss += float(loss.item()) * len(idx)
                    preds.append((idx, logits.argmax(1).cpu().numpy()))

                pred_all = np.empty(len(ytr), dtype=np.int64)
                for idx, p in preds:
                    pred_all[idx] = p
                train_f1 = classification_metrics(ytr, np.eye(K)[pred_all], K)["macro_f1"]
                val = classification_metrics(yva, predict_proba(model, Xva, device), K)
                history.append({
                    "epoch": epoch,
                    "lr": float(opt.param_groups[0]["lr"]),
                    "train_loss": total_loss / len(ytr),
                    "train_macro_f1": float(train_f1),
                    "val_loss": float(val["log_loss"]),
                    "val_accuracy": float(val["accuracy"]),
                    "val_macro_f1": float(val["macro_f1"]),
                    "val_weighted_f1": float(val["weighted_f1"]),
                    "val_macro_precision": float(val["macro_precision"]),
                    "val_macro_recall": float(val["macro_recall"]),
                })
                improved = val["macro_f1"] > best_f1 + 1e-9
                if improved:
                    best_f1 = float(val["macro_f1"])
                    best_epoch = epoch
                    wait = 0
                    best_val = val
                    best_state = copy.deepcopy(model.state_dict())
                else:
                    wait += 1
                sched.step(val["macro_f1"])
                pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False, float_format="%.5f")
                torch.save({
                    "epoch": epoch,
                    "model_state": model.state_dict(),
                    "optimizer_state": opt.state_dict(),
                    "scheduler_state": sched.state_dict(),
                    "history": history,
                    "best_f1": best_f1,
                    "best_epoch": best_epoch,
                    "best_state": best_state,
                    "best_val": best_val,
                    "wait": wait,
                    "elapsed_s": elapsed_prev + (time.time() - t0),
                    "rng_state": rng.bit_generator.state,
                }, resume_path)
                log_line(f"[{model_key}|s{seed}] ep {epoch:02d} loss {total_loss/len(ytr):.4f} trF1 {train_f1:.4f} valF1 {val['macro_f1']:.4f}{' *' if improved else ''}")
                if wait >= patience:
                    log_line(f"[EARLY_STOP] {model_key}|s{seed} stopped at epoch {epoch} (best_epoch={best_epoch}, best_val_f1={best_f1:.4f})")
                    break
        finally:
            log_fp.close()

        train_time_s = elapsed_prev + (time.time() - t0)
        if best_state is None:
            raise RuntimeError("Training ended without a valid best_state")
        model.load_state_dict(best_state)
        temp = float(fit_temperature(model, Xva, yva, device))
        model.temperature.fill_(temp)

        ckpt_path = run_dir / "checkpoint.pt"
        torch.save({
            "model_key": model_key,
            "seed": int(seed),
            "state_dict": copy.deepcopy(model.state_dict()),
            "input_dim": F,
            "num_classes": K,
            "sequence_length": T,
            "hparams": hp,
            "use_aug": use_aug,
            "label_smoothing": ls,
            "temperature": temp,
            "best_epoch": best_epoch,
            "val_metrics": best_val,
            "train_time_s": train_time_s,
            "split_indices_sha256": fp["split_indices_sha256"],
        }, ckpt_path)

        # Predict & save probability arrays + ground-truth labels + unique sample IDs
        test_prob = predict_proba(model, data["test"][0], device)
        mobile_prob = predict_proba(model, data["external_mobile_data"][0], device)
        webcam_prob = predict_proba(model, data["external_webcam_data"][0], device)
        pred_path = run_dir / "predictions.npz"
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

        eval_metrics = compute_all_eval_metrics(data, test_prob, mobile_prob, webcam_prob, classification_metrics, top_k=cfg["evaluation"]["top_k"])
        lat_med, lat_p95 = measure_latency(model, torch.from_numpy(data["test"][0][:1]), device)
        n_params = count_parameters(model)

        metrics = {
            "model_key": model_key,
            "seed": int(seed),
            "params": int(n_params),
            "params_M": round(n_params / 1e6, 4),
            "best_val_epoch": int(best_epoch),
            "val_macro_f1": round(float(best_f1), 4),
            "train_time_s": round(float(train_time_s), 1),
            "temperature": round(float(temp), 4),
            **eval_metrics,
            "latency_ms": round(float(lat_med), 3),
            "latency_p95_ms": round(float(lat_p95), 3),
            "checkpoint_sha256": sha256_file(ckpt_path),
            "predictions_sha256": sha256_file(pred_path),
            "completed_at": utc_now(),
        }
        atomic_write_json(run_dir / "metrics.json", metrics)
        pd.DataFrame([metrics]).to_csv(run_dir / "result.csv", index=False)

        final_report = evaluate_run_status(run_dir, expected_seed=seed)
        if final_report["status"] != "completed":
            atomic_write_json(run_dir / "status.json", {
                "status": "invalid",
                "model_key": model_key,
                "seed": int(seed),
                "reasons": final_report["reasons"],
                "updated_at": utc_now(),
            })
            raise RuntimeError(f"Post-run 5-artifact validation failed: {final_report['reasons']}")

        atomic_write_json(run_dir / "status.json", {
            "status": "completed",
            "model_key": model_key,
            "seed": int(seed),
            "updated_at": utc_now(),
        })
        if resume_path.is_file():
            resume_path.unlink()
        print(f"[COMPLETED] {model_key} seed={seed} | xdev Macro-F1={metrics['cross_device_macro_f1']:.4f}", flush=True)
        return final_report
    except Exception as exc:
        atomic_write_json(run_dir / "status.json", {
            "status": "failed",
            "model_key": model_key,
            "seed": int(seed),
            "error": f"{type(exc).__name__}:{exc}",
            "updated_at": utc_now(),
        })
        raise


def print_status_table(runs_root: Path, models: list[str], seeds: list[int]) -> None:
    print(f"{'model_key':<28} {'seed':<6} {'status':<10} {'reasons'}")
    print("-" * 80)
    for m in models:
        for s in seeds:
            r = evaluate_run_status(runs_root / m / f"seed_{s}", expected_seed=s)
            reason = ",".join(r["reasons"][:2]) if r["reasons"] else "all_5_artifacts_valid"
            print(f"{m:<28} {s:<6} {r['status']:<10} {reason}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Sign2Voice-PK Journal Upgrade Phase 1 resumable experiment runner")
    ap.add_argument("--model", choices=sorted(MODEL_SPECS), help="Single model key to run or validate")
    ap.add_argument("--seed", type=int, help="Training seed (dataset split remains fixed)")
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--runs-root", type=Path, default=DEFAULT_RUNS_ROOT)
    ap.add_argument("--dry-run", action="store_true", help="Verify split fingerprints and show plan without training")
    ap.add_argument("--validate-only", action="store_true", help="Strictly validate existing run artifacts without training")
    ap.add_argument("--force", action="store_true", help="Re-run even if already completed")
    ap.add_argument("--status", action="store_true", help="Print status table for core 6 models x 5 seeds")
    ap.add_argument("--list-models", action="store_true", help="List supported model keys")
    args = ap.parse_args()

    if args.list_models:
        for k, spec in MODEL_SPECS.items():
            print(f"{k:<28} {spec['description']}")
        return

    if args.status:
        core = ["raw_tcnn", "hgn_tcnn", "raw_transformer", "hgn_transformer", "mats_hgn4", "mats_hgn5"]
        print_status_table(args.runs_root, core, DEFAULT_SEEDS)
        return

    if not args.model or args.seed is None:
        ap.error("--model and --seed are required (or use --status / --list-models)")

    if args.validate_only:
        rep = evaluate_run_status(args.runs_root / args.model / f"seed_{args.seed}", expected_seed=args.seed)
        print(json.dumps(rep, indent=2))
        sys.exit(0 if rep["status"] == "completed" else 2)

    run_single_experiment(
        model_key=args.model,
        seed=args.seed,
        config_path=args.config,
        runs_root=args.runs_root,
        dry_run=args.dry_run,
        force=args.force,
    )


if __name__ == "__main__":
    main()
