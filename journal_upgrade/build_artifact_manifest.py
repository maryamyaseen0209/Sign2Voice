"""Sign2Voice-PK | Journal Research Upgrade (Phase 7 · Part B) — Artifact Manifest Builder.

Generates ARTIFACT_MANIFEST.csv containing exact relative paths, categories, byte sizes,
and SHA-256 checksums for all authoritative dataset/split/config, checkpoint, prediction,
metrics, CSV, LaTeX, figure, and report artifacts.
"""
from __future__ import annotations

import hashlib
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
import torch
import matplotlib

ROOT = Path(__file__).resolve().parent.parent


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    rows = []

    def add(category: str, path: Path, notes: str = "") -> None:
        if not path.is_file():
            return
        rows.append({
            "category": category,
            "path": str(path.relative_to(ROOT)).replace("\\", "/"),
            "size_bytes": path.stat().st_size,
            "sha256": sha256_file(path),
            "notes": notes,
        })

    # Configs, dataset, split & preprocessors
    add("config", ROOT / "configs" / "config_v3.yaml", "Authoritative v3 config")
    add("config", ROOT / "PaperRuns" / "config_v3.yaml", "Frozen PaperRuns v3 config mirror")
    add("dataset", ROOT / "data" / "processed" / "dataset.npz", "Cached tensor dataset (3347/2236/1219 clips)")
    add("manifest", ROOT / "research_upgrade" / "phase1" / "dataset_manifest.csv", "Full 7097-clip manifest with recording_group & hand_detection_rate")
    add("manifest", ROOT / "research_upgrade" / "phase1" / "dataset_summary.json", "Dataset summary & leakage stats")
    for fn in ["split_indices.json", "scaler_params.json", "class_map.json", "scaler.pkl"]:
        add("preprocessor", ROOT / "research_upgrade" / "phase1" / "preprocessors" / fn, "Locked v3 preprocessor")

    # Core 30 runs from EXPERIMENT_REGISTRY.csv
    reg = pd.read_csv(ROOT / "EXPERIMENT_REGISTRY.csv")
    core = reg[reg["tier"] == "core"]
    for _, r in core.iterrows():
        eid = r["experiment_id"]
        for col, cat in [
            ("checkpoint_path", "checkpoint"),
            ("predictions_path", "predictions"),
            ("history_path", "history"),
            ("config_path", "run_config"),
            ("metrics_path", "metrics"),
        ]:
            val = r.get(col)
            if isinstance(val, str) and val.strip():
                p = ROOT / val.strip()
                if p.is_file():
                    # Avoid duplicating configs/config_v3.yaml 6 times
                    if col == "config_path" and val.strip() == "configs/config_v3.yaml":
                        continue
                    add(cat, p, f"{eid} ({r['status']})")

    # Top-level CSVs and reports
    for csv_name in [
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
    ]:
        add("result_csv", ROOT / csv_name, "Journal upgrade output table")

    for p in sorted((ROOT / "journal_upgrade" / "tables").glob("*")):
        add("latex_table", p, "Publication-ready LaTeX table")
    for p in sorted((ROOT / "journal_upgrade" / "figures").glob("*")):
        add("figure", p, "Publication figure")

    out_csv = ROOT / "ARTIFACT_MANIFEST.csv"
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"Wrote {out_csv} ({len(rows)} artifacts)")

    # Print environment info for REPRODUCIBILITY_GUIDE.md
    env = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "processor": platform.processor(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "sklearn": sklearn.__version__,
        "matplotlib": matplotlib.__version__,
    }
    print("ENV:", env)


if __name__ == "__main__":
    main()
