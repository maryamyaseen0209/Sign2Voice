"""Automated integrity tests for the Sign2Voice-PK journal research upgrade (Phase 7).

Tests:
1. No invalid split overlaps across v3 train/validation/test indices.
2. No exact duplicate clip SHA-256 across v3 train vs validation/test splits.
3. Class label mapping parity between v2, v3, and dataset_manifest.csv.
4. Locked v3 config parity between configs/config_v3.yaml and PaperRuns/config_v3.yaml.
5. Dataset tensor finiteness and expected shapes in data/processed/dataset.npz.
6. All 30 core matrix runs have valid checkpoints, predictions, and metrics on disk.
7. No accidental checkpoint reuse across the 30 core runs (all 30 SHA-256 hashes unique).
8. Every core run's checkpoint internal seed matches the registry seed.
9. Recomputed Mobile-67 & Webcam-61 Macro-F1 from saved predictions matches EXPERIMENT_REGISTRY.csv.
10. Recomputed paired differences in STATISTICAL_COMPARISONS.csv match PAIRED_SEED_DIFFERENCES.csv.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parent.parent


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def test_v3_split_no_overlap_and_exact_counts():
    idx = json.loads((ROOT / "research_upgrade/phase1/preprocessors/split_indices.json").read_text(encoding="utf-8-sig"))["indices"]
    tr, va, te = set(idx["train"]), set(idx["validation"]), set(idx["test"])
    assert len(tr) == 2276
    assert len(va) == 505
    assert len(te) == 499
    assert len(tr & va) == 0
    assert len(tr & te) == 0
    assert len(va & te) == 0
    assert len(tr | va | te) == 3280


def test_no_duplicate_sha256_across_v3_splits():
    mf = pd.read_csv(ROOT / "research_upgrade/phase1/dataset_manifest.csv")
    tr_h = set(mf[mf["sample_status"] == "kept_for_training"]["sha256"].dropna())
    va_h = set(mf[mf["sample_status"] == "kept_for_validation"]["sha256"].dropna())
    te_h = set(mf[mf["sample_status"] == "kept_for_testing"]["sha256"].dropna())
    assert len(tr_h & va_h) == 0
    assert len(tr_h & te_h) == 0
    assert len(va_h & te_h) == 0


def test_label_mapping_parity():
    v2_c = json.loads((ROOT / "saved_models/preprocessors/class_map.json").read_text(encoding="utf-8-sig"))
    v3_c = json.loads((ROOT / "research_upgrade/phase1/preprocessors/class_map.json").read_text(encoding="utf-8-sig"))
    assert len(v3_c["class_names"]) == 67
    assert v2_c["class_names"] == v3_c["class_names"]
    mf = pd.read_csv(ROOT / "research_upgrade/phase1/dataset_manifest.csv")
    kept_mob = mf[(mf["source_subset"] == "mobile_data") & (mf["sample_status"] == "kept_for_external_evaluation")]
    assert len(set(kept_mob["class_label"]) - set(v3_c["class_names"])) == 0


def test_config_v3_parity():
    assert _sha256(ROOT / "configs/config_v3.yaml") == _sha256(ROOT / "PaperRuns/config_v3.yaml")


def test_dataset_npz_shapes_and_finiteness():
    with np.load(ROOT / "data/processed/dataset.npz", allow_pickle=False) as z:
        assert z["X"].shape == (3347, 60, 126) and np.isfinite(z["X"]).all()
        assert z["mobile_data_X"].shape == (2236, 60, 126) and np.isfinite(z["mobile_data_X"]).all()
        assert z["webcam_data_X"].shape == (1219, 60, 126) and np.isfinite(z["webcam_data_X"]).all()
        assert len(np.unique(z["mobile_data_y"])) == 67
        assert len(np.unique(z["webcam_data_y"])) == 61


def test_core_30_artifacts_and_unique_checkpoints():
    reg = pd.read_csv(ROOT / "EXPERIMENT_REGISTRY.csv")
    core = reg[reg["tier"] == "core"]
    assert len(core) == 30
    seen_hashes = set()
    for _, row in core.iterrows():
        ckpt = ROOT / str(row["checkpoint_path"])
        pred = ROOT / str(row["predictions_path"])
        met = ROOT / str(row["metrics_path"])
        assert ckpt.is_file(), f"Missing checkpoint {ckpt}"
        assert pred.is_file(), f"Missing predictions {pred}"
        assert met.is_file(), f"Missing metrics {met}"
        h = _sha256(ckpt)
        assert h == str(row["checkpoint_sha256"]), f"SHA mismatch for {row['experiment_id']}"
        assert h not in seen_hashes, f"Duplicate checkpoint reused for {row['experiment_id']}"
        seen_hashes.add(h)
        ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        assert int(ck["seed"]) == int(row["seed"]), f"Seed mismatch for {row['experiment_id']}"


def test_recomputed_metrics_match_registry():
    reg = pd.read_csv(ROOT / "EXPERIMENT_REGISTRY.csv")
    core = reg[reg["tier"] == "core"]
    with np.load(ROOT / "data/processed/dataset.npz", allow_pickle=False) as z:
        mob_y = z["mobile_data_y"]
        web_y = z["webcam_data_y"]
    web_labels = np.sort(np.unique(web_y))
    for _, row in core.iterrows():
        with np.load(ROOT / str(row["predictions_path"]), allow_pickle=False) as z:
            mp = z["mobile_prob"].argmax(axis=1)
            wp = z["webcam_prob"].argmax(axis=1)
        m_f1 = f1_score(mob_y, mp, labels=np.arange(67), average="macro", zero_division=0)
        w_f1 = f1_score(web_y, wp, labels=web_labels, average="macro", zero_division=0)
        assert abs(m_f1 - float(row["mobile_macro_f1"])) < 2e-3, f"Mobile F1 mismatch {row['experiment_id']}"
        assert abs(w_f1 - float(row["webcam_macro_f1"])) < 2e-3, f"Webcam F1 mismatch {row['experiment_id']}"


def test_statistical_tables_consistent():
    sc = pd.read_csv(ROOT / "STATISTICAL_COMPARISONS.csv")
    ps = pd.read_csv(ROOT / "PAIRED_SEED_DIFFERENCES.csv")
    for _, row in sc.iterrows():
        sub = ps[(ps["comparison_id"] == row["comparison_id"]) & (ps["subset"] == row["subset"])]
        assert len(sub) == 5
        assert abs(sub["diff_a_minus_b"].mean() - float(row["mean_diff"])) < 2e-4
