"""Phase 1 (v3) dataset integrity and split verification tests."""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
P1 = ROOT / "research_upgrade" / "phase1"


def test_phase1_manifest_accounting_reconciles():
    df = pd.read_csv(P1 / "dataset_manifest.csv")
    assert len(df) == 7097
    required_cols = {
        "clip_id", "class_label", "source_subset", "recording_group",
        "take_number", "device_type", "split", "sample_status",
        "sha256", "frame_count", "hand_detection_rate",
    }
    assert required_cols.issubset(df.columns)
    assert df["sample_status"].notna().all()
    ext = df[df["sample_status"] == "kept_for_external_evaluation"]
    assert len(ext) == 2236 + 1219


def test_phase1_split_zero_overlap_and_zero_adjacent_nn():
    summary = json.loads((P1 / "dataset_summary.json").read_text(encoding="utf-8"))
    assert summary["total_original_clips"] == 7097
    assert summary["v3_group_overlap"] == 0
    assert summary["v3_exact_duplicate_overlap"] == 0
    assert summary["v3_adjacent_nn_cases_count"] == 0
    assert summary["v3_split_counts"] == {"train": 2276, "validation": 505, "test": 499}
    assert summary["v3_guard_purged_count"] == 67


def test_phase1_common_class_table():
    df = pd.read_csv(P1 / "common_class_comparison.csv")
    assert set(df["eval_id"]) == {"mobile_67_all", "mobile_61_common", "webcam_61_all", "common_61_average"}
    assert len(df) == 20
