# Integrity Test Report — Sign2Voice-PK (Phase 7 · Part B)

**Command executed:** `pytest tests/test_journal_integrity.py -v`  
**Test file:** [`tests/test_journal_integrity.py`](file:///d:/University%20work/7th%20semester/ANN%20and%20DL/ANN%20project%20final/Sign2Voice_Final/tests/test_journal_integrity.py)  
**Environment:** Python `3.13.17`, `pytest-9.2.0`, Windows 11 CPU

---

## 1. Real Defect Caught & Fixed During First Test Run

- **Run 1 (`1 failed, 7 passed`, 16.28s):** `test_core_30_artifacts_and_unique_checkpoints` caught 4 stale `metrics_path` pointers in `EXPERIMENT_REGISTRY.csv` for the 4 existing `PaperRuns` `HGN-5` runs (`mats_hgn5_s21`, `s63`, `s84`, `s105`), which pointed to non-existent `journal_upgrade/runs/mats_hgn5/seed_<S>_reused/metrics.json` instead of their real `PaperRuns/runs/HGN-5_seed<S>/<stamp>/result.csv` files.
- **Fix applied:** Updated those 4 `metrics_path` entries to their verified `PaperRuns/runs/.../result.csv` paths and rebuilt `ARTIFACT_MANIFEST.csv` (`171 → 175` artifacts).

---

## 2. Final Verified Test Run (`8 passed in 8.77s`, exit code `0`)

| Test Name | Check Covered | Actual Result |
|---|---|---|
| `test_v3_split_no_overlap_and_exact_counts` | Zero train/val/test index overlap & exact `2276/505/499` counts | **PASSED** |
| `test_no_duplicate_sha256_across_v3_splits` | Zero exact duplicate clip SHA-256 across train vs. val/test | **PASSED** |
| `test_label_mapping_parity` | `v2 == v3` 67-class mapping & zero unmapped manifest labels | **PASSED** |
| `test_config_v3_parity` | `configs/config_v3.yaml` == `PaperRuns/config_v3.yaml` SHA-256 | **PASSED** |
| `test_dataset_npz_shapes_and_finiteness` | Tensor shapes & zero NaN/Inf across train/mobile/webcam | **PASSED** |
| `test_core_30_artifacts_and_unique_checkpoints` | All 30 core runs have real ckpt/preds/metrics, unique SHA-256 (no reuse), matching internal `seed` | **PASSED** |
| `test_recomputed_metrics_match_registry` | Recomputed Mobile-67 & Webcam-61 Macro-F1 matches `EXPERIMENT_REGISTRY.csv` (`< 2e-3`) | **PASSED** |
| `test_statistical_tables_consistent` | `STATISTICAL_COMPARISONS.csv` means match `PAIRED_SEED_DIFFERENCES.csv` (`< 2e-4`) | **PASSED** |
