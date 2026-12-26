# Phase 1 — Dataset Integrity & Evaluation Protocol Report

> **Version**: `3.0-phase1` (`configs/config_v3.yaml`, `src/data_pipeline_v3.py`)  
> **Dataset**: `mohibkhansherwani/DynamicWordLevelPakistanSignLanguageDataset` (revision `1ba8b9fc58ad01431e50031fe3fe31e4d01f689d`, archive `PakistanSignLanguageDatasetV2.zip`)  
> **Legacy Preservation**: `src/data_pipeline.py`, `saved_models/preprocessors/*`, and `experiments/*` remain completely untouched.

---

## 1. Authoritative Dataset Accounting (7,097 Original Clips)

Every clip in `research_upgrade/phase1/dataset_manifest.csv` (7,097 rows) is assigned exactly one mutually exclusive `sample_status`:

| `sample_status` | `laptop_data` | `mobile_data` | `webcam_data` | Total | Notes |
|---|---:|---:|---:|---:|---|
| `kept_for_training` | 2,276 | 0 | 0 | **2,276** | Contiguous blocks `0..6`, excluding `guard_takes=1` boundary |
| `kept_for_validation` | 505 | 0 | 0 | **505** | Contiguous blocks `7..8` (alternating 1/2 per class) |
| `kept_for_testing` | 499 | 0 | 0 | **499** | Contiguous blocks `8..9` (alternating 2/1 per class) |
| `kept_for_external_evaluation` | 0 | 2,236 | 1,219 | **3,455** | Only clips in the 67-class training vocabulary |
| `excluded_guard_band` | 67 | 0 | 0 | **67** | Boundary takes (`|take_train - take_eval| <= 1`) purged from v3 train |
| `excluded_out_of_vocabulary` | 0 | 94 | 0 | **94** | `mobile_data` classes not in 67-class primary: `come` (33), `give` (30), `want` (31) |
| `excluded_placeholder` | 49 | 0 | 21 | **70** | `test_word` (49 laptop, 4 webcam) + `test2` (17 webcam) |
| `excluded_no_hand` | 36 | 34 | 17 | **87** | Zero-hand clips (excluding `test_word`/`test2` counted as placeholder) |
| `excluded_low_frequency` | 21 | 17 | 3 | **41** | Classes with `< 20` clips in primary `laptop_data` |
| `excluded_short` | 2 | 0 | 1 | **3** | Clips `< 15` frames (excluding `test_word`/`test2` counted as placeholder) |
| `excluded_invalid` | 0 | 0 | 0 | **0** | NaN/Inf/inconsistent frame shape |
| `excluded_duplicate` | 0 | 0 | 0 | **0** | Exact SHA-256 duplicates |
| `excluded_label_conflict` | 0 | 0 | 0 | **0** | Identical SHA-256 under different labels |
| **Total Original Clips** | **3,455** | **2,381** | **1,261** | **7,097** | **100% reconciled** |

### Reconciliation with Legacy `v2.0` Numbers
- Legacy `experiments/data_manifest.csv` excluded `189` clips (`103` no-hand + `41` low-frequency + `31` `test_word` + `14` short) and marked `6,908` as `kept`, then silently dropped `106` external clips (`94` OOV `come`/`give`/`want` in `mobile_data` + `12` kept `test2` in `webcam_data`) when building `dataset.npz` (`6,908 - 106 = 6,802`).
- In `v3`: `test_word` (53 total across subsets) and `test2` (17 total in `webcam_data`) are classified upfront as `excluded_placeholder` (`70` total, absorbing `16` zero-hand and `11` short clips from those two placeholder classes, so `87 + 16 = 103` and `3 + 11 = 14`), and the `94` OOV `mobile_data` clips are explicitly marked `excluded_out_of_vocabulary`.

---

## 2. Split Verification & Adjacent-Take Leakage Analysis

| Split Strategy | Train | Val | Test | Purged | Group Overlap | Exact Dup Overlap | Mean NN Dist | NN Same-Class Rate | Adjacent-Take NN Rate (`|dt| <= 1`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `random_stratified` | 2,343 | 505 | 499 | 0 | N/A | 0 | 6.449 | 70.97% | **10.14%** |
| `v2_take_block_group` | 2,343 | 505 | 499 | 0 | 0 | 0 | 6.811 | 67.94% | **1.60% (8 cases)** |
| `v3_contiguous_block_guard` (`guard_takes=1`) | 2,276 | 505 | 499 | 67 | **0** | **0** | **7.219** | **66.53%** | **0.00% (0 cases)** |

### Investigation of the 8 `v2` Adjacent-Take Nearest-Neighbour Cases
All 8 cases in `v2_take_block_group` occur across shuffled 5-take block boundaries:
- `aircrash` (test take 9 vs train take 10, dist `6.0589`)
- `cow` (test take 40 vs train take 39, dist `4.0374`)
- `door` (test take 14 vs train take 15, dist `4.7691`)
- `generator` (test take 20 vs train take 19, dist `13.6661`)
- `hello` (test take 25 vs train take 24, dist `0.5642`; test take 29 vs train take 30, dist `0.5874`)
- `mobile_phone` (test take 9 vs train take 10, dist `9.0063`)
- `peacock` (test take 25 vs train take 24, dist `4.1493`)

In `v3_contiguous_block_guard`, contiguous block assignment (`0..6` train, `7..9` val/test) plus `guard_takes=1` purges `67` boundary takes (`2.0%` of primary clips, 1 per class) and eliminates all 8 adjacent-take boundary cases (`0.00%`), while preserving the exact same `505` validation and `499` test clips.

**Residual Risk Statement**: Because the publisher dataset provides no signer IDs, neither `v2` nor `v3` can guarantee signer-independent evaluation; `v3` eliminates temporal block-boundary adjacency within `laptop_data`, not shared-signer correlation.

---

## 3. Common-Class Two-Device Comparison (67 vs. 61 Classes)

`mobile_data` contains all **67** primary classes (`2,236` clips), whereas `webcam_data` contains **61** classes (`1,219` clips), missing 6 classes: `doctor`, `help`, `hungry`, `need`, `where`, `who` (`203` clips in `mobile_data`).

Evaluating the existing `v2.0` checkpoints on both the full 67-class phone set and the common 61-class vocabulary (`research_upgrade/phase1/common_class_comparison.csv`):

| Model | Phone (67 cls, n=2236) Macro-F1 | Phone (61 common, n=2033) Macro-F1 | Webcam (61 common, n=1219) Macro-F1 | Common-61 Unweighted Mean Macro-F1 | Common-61 Sample-Weighted Acc |
|---|---:|---:|---:|---:|---:|
| Temporal CNN | 0.5462 | 0.5463 | 0.8257 | 0.6860 | 0.6805 |
| BiLSTM | 0.3214 | 0.3255 | 0.5024 | 0.4140 | 0.4065 |
| BiGRU | 0.3424 | 0.3251 | 0.6161 | 0.4706 | 0.4646 |
| Transformer Encoder | 0.5640 | 0.5726 | 0.8040 | 0.6883 | 0.6894 |
| **MATS-Net (`v2.0`)** | **0.8913** | **0.8938** | **0.9237** | **0.9088** | **0.9068** |

---

## 4. Saved Reproducibility Artefacts (`research_upgrade/phase1/`)
- `dataset_manifest.csv` — 7,097 rows with `clip_id`, `class_label`, `source_subset`, `recording_group`, `take_number`, `device_type`, `split`, `sample_status`, `sha256`, `frame_count`, `hand_detection_rate`.
- `split_assignments.csv` — 3,347 primary rows comparing `original_split` and `v3_split`.
- `split_leakage_comparison.csv` — NN leakage metrics across random, v2, and v3 splits.
- `common_class_comparison.csv` — 67-class vs. 61-class two-device benchmark.
- `dataset_summary.json` — full reconciled accounting and verification summary.
- `preprocessors/` — `scaler.pkl`, `scaler_params.json`, `class_map.json`, `split_indices.json`, `config_snapshot.yaml`.
