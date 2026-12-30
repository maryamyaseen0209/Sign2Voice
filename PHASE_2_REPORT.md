# Phase 2 Report — Five-Seed Temporal CNN Validation

**Date:** 2026-12-29  
**Phase:** Phase 2 only (Raw Temporal CNN & HGN-5 Temporal CNN across 5 seeds)  
**Phase 3 started:** No

---

## 1. Execution Counts

| Category | Count | Details |
|---|---:|---|
| Expected new training runs | **8** | `raw_tcnn` seeds `21, 63, 84, 105` + `hgn_tcnn` seeds `21, 63, 84, 105` |
| Successful new runs | **8** | All exited with code 0 and passed strict 5-artifact validation |
| Failed runs | **0** | — |
| Remaining Phase 2 runs | **0** | — |
| Reused Phase 1 seed-42 runs | **2** | `raw_tcnn_matched.pt` & `hgn_tcnn_matched.pt` (integrity verified; `predictions.npz` + `metrics.json` materialized under `journal_upgrade/runs/<model>/seed_42_reused/` without modifying originals) |

---

## 2. Independent Verification Checks

All 10 checkpoints (8 newly trained + 2 reused seed 42) were independently verified via [`journal_upgrade/verify_phase2_tcnn.py`](file:///d:/University%20work/7th%20semester/ANN%20and%20DL/ANN%20project%20final/Sign2Voice_Final/journal_upgrade/verify_phase2_tcnn.py):
- `torch.load` succeeded with zero non-finite tensors for all 10 checkpoints.
- For all 8 new runs: fresh forward-pass inference from reloaded `checkpoint.pt` matched saved `predictions.npz` (`max_prob_repro_diff = 0.00000000`).
- Ground-truth labels (`test_y`, `mobile_y`, `webcam_y`) and unique sample IDs (`test_ids`, `mobile_ids`, `webcam_ids`) are saved inside every `predictions.npz` and verified identical to the locked v3 dataset split.
- Full 67-class and common 61-class metrics (`accuracy`, `macro_f1`, `weighted_f1`, `macro_precision`, `macro_recall`) were independently recomputed from `predictions.npz` and match `metrics.json` within `< 1e-4`.
- Reused seed-42 checkpoints match the Phase 1 reported `baseline_comparison_v3.csv` values within `< 1e-3`.
- Execution logs (`train.log`), per-epoch training/validation curves (`history.csv`), frozen configs (`config.json`, `environment.json`), and SHA-256 hashes are saved for every new run.

---

## 3. Headline Quantitative Result

- **Raw Temporal CNN (5-seed):** Cross-Device Macro-F1 = **`0.6869 ± 0.0149`** (Mobile `0.5471 ± 0.0261`, Webcam `0.8265 ± 0.0151`, Test `0.9937 ± 0.0023`)
- **HGN-5 Temporal CNN (5-seed):** Cross-Device Macro-F1 = **`0.8286 ± 0.0216`** (Mobile `0.7971 ± 0.0252`, Webcam `0.8602 ± 0.0185`, Test `0.9893 ± 0.0050`)
- **Paired HGN-5 − Raw gain:** **`+0.1418 ± 0.0132`** Cross-Device Macro-F1 (`+0.2500 ± 0.0142` Mobile, `+0.0336 ± 0.0244` Webcam; positive on **5/5 seeds**)

---

## 4. Artifacts Generated

- [`TCNN_FIVE_SEED_RESULTS.csv`](file:///d:/University%20work/7th%20semester/ANN%20and%20DL/ANN%20project%20final/Sign2Voice_Final/TCNN_FIVE_SEED_RESULTS.csv)
- [`TCNN_PAIRED_DIFFERENCES.csv`](file:///d:/University%20work/7th%20semester/ANN%20and%20DL/ANN%20project%20final/Sign2Voice_Final/TCNN_PAIRED_DIFFERENCES.csv)
- [`TCNN_EXPERIMENT_SUMMARY.md`](file:///d:/University%20work/7th%20semester/ANN%20and%20DL/ANN%20project%20final/Sign2Voice_Final/TCNN_EXPERIMENT_SUMMARY.md)
- [`PHASE_2_REPORT.md`](file:///d:/University%20work/7th%20semester/ANN%20and%20DL/ANN%20project%20final/Sign2Voice_Final/PHASE_2_REPORT.md)
- Updated [`EXPERIMENT_REGISTRY.csv`](file:///d:/University%20work/7th%20semester/ANN%20and%20DL/ANN%20project%20final/Sign2Voice_Final/EXPERIMENT_REGISTRY.csv) (only verified runs promoted: 8 new Phase 2 runs marked `completed`; reused seed-42 runs keep `invalid` strictly due to missing original per-run `history.csv`, with verified `predictions.npz` path and metrics recorded)
- Per-run directories: `journal_upgrade/runs/raw_tcnn/seed_{21,63,84,105}/`, `journal_upgrade/runs/hgn_tcnn/seed_{21,63,84,105}/`, plus `seed_42_reused/` verified prediction bundles.

---

## 5. Readiness for Phase 3 (Not Started)

Remaining `pending` runs in the core 6×5 matrix: **12 runs** (`raw_transformer`, `hgn_transformer`, and `mats_hgn4` across seeds `21, 63, 84, 105`).
