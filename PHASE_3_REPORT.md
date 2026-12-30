# Phase 3 Report — Five-Seed Transformer Validation

**Date:** 2026-12-29  
**Phase:** Phase 3 only (Raw Transformer & HGN-5 Transformer across 5 seeds)  
**Phase 4 started:** No

---

## 1. Execution Counts

| Category | Count | Details |
|---|---:|---|
| Expected new training runs | **8** | `raw_transformer` seeds `21, 63, 84, 105` + `hgn_transformer` seeds `21, 63, 84, 105` |
| Successful new runs | **8** | All exited with code 0 and passed strict 5-artifact validation |
| Failed runs | **0** | — |
| Remaining Phase 3 runs | **0** | — |
| Reused Phase 1 seed-42 runs | **2** | `raw_transformer_matched.pt` & `hgn_transformer_matched.pt` (verified; `predictions.npz` + `metrics.json` materialized under `journal_upgrade/runs/<model>/seed_42_reused/`) |

---

## 2. All Eight Expected New Runs (Individual Verification Table)

| Model | Seed | Status | Checkpoint Location | Prediction Location | Best Ep | Val F1 | Test F1 | Mobile F1 | Webcam F1 | XDev F1 | Train (s) |
|---|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `raw_transformer` | 21 | `completed` | `journal_upgrade/runs/raw_transformer/seed_21/checkpoint.pt` | `journal_upgrade/runs/raw_transformer/seed_21/predictions.npz` | 15 | 1.0000 | 0.9897 | 0.6952 | 0.8721 | 0.7837 | 381.4 |
| `raw_transformer` | 63 | `completed` | `journal_upgrade/runs/raw_transformer/seed_63/checkpoint.pt` | `journal_upgrade/runs/raw_transformer/seed_63/predictions.npz` | 12 | 1.0000 | 0.9942 | 0.6132 | 0.8027 | 0.7080 | 302.4 |
| `raw_transformer` | 84 | `completed` | `journal_upgrade/runs/raw_transformer/seed_84/checkpoint.pt` | `journal_upgrade/runs/raw_transformer/seed_84/predictions.npz` | 18 | 1.0000 | 0.9979 | 0.6241 | 0.8511 | 0.7376 | 381.5 |
| `raw_transformer` | 105 | `completed` | `journal_upgrade/runs/raw_transformer/seed_105/checkpoint.pt` | `journal_upgrade/runs/raw_transformer/seed_105/predictions.npz` | 17 | 1.0000 | 0.9976 | 0.6183 | 0.8471 | 0.7327 | 378.6 |
| `hgn_transformer` | 21 | `completed` | `journal_upgrade/runs/hgn_transformer/seed_21/checkpoint.pt` | `journal_upgrade/runs/hgn_transformer/seed_21/predictions.npz` | 8 | 0.9925 | 0.9938 | 0.7562 | 0.8424 | 0.7993 | 257.6 |
| `hgn_transformer` | 63 | `completed` | `journal_upgrade/runs/hgn_transformer/seed_63/checkpoint.pt` | `journal_upgrade/runs/hgn_transformer/seed_63/predictions.npz` | 7 | 0.9918 | 0.9775 | 0.7461 | 0.8673 | 0.8067 | 240.1 |
| `hgn_transformer` | 84 | `completed` | `journal_upgrade/runs/hgn_transformer/seed_84/checkpoint.pt` | `journal_upgrade/runs/hgn_transformer/seed_84/predictions.npz` | 14 | 0.9912 | 0.9880 | 0.7578 | 0.8317 | 0.7947 | 468.0 |
| `hgn_transformer` | 105 | `completed` | `journal_upgrade/runs/hgn_transformer/seed_105/checkpoint.pt` | `journal_upgrade/runs/hgn_transformer/seed_105/predictions.npz` | 11 | 0.9947 | 0.9828 | 0.8317 | 0.8931 | 0.8624 | 1704.8 |

*(Note: `hgn_transformer` seed 105 took 1704.8 s vs. 240–468 s for the other three seeds due to host throttling/sleep; checkpoint, history, predictions, and metrics passed all integrity checks with `max_prob_repro_diff = 0.0`.)*

---

## 3. Reused Seed-42 Runs

- `raw_transformer` seed `42`: `PaperRuns/runs/raw_transformer_matched/20261227_105914_632349/raw_transformer_matched.pt` → verified predictions at `journal_upgrade/runs/raw_transformer/seed_42_reused/predictions.npz` (`XDev F1 = 0.7326`).
- `hgn_transformer` seed `42`: `PaperRuns/runs/hgn_transformer_matched/20261227_110341_247833/hgn_transformer_matched.pt` → verified predictions at `journal_upgrade/runs/hgn_transformer/seed_42_reused/predictions.npz` (`XDev F1 = 0.8033`).

---

## 4. Independent Verification Checks

All 10 checkpoints passed [`journal_upgrade/verify_phase3_transformer.py`](file:///d:/University%20work/7th%20semester/ANN%20and%20DL/ANN%20project%20final/Sign2Voice_Final/journal_upgrade/verify_phase3_transformer.py):
- `max_prob_repro_diff = 0.00000000` on all 8 newly trained runs.
- Ground-truth labels and unique sample IDs verified inside every `predictions.npz`.
- All 67-class and common 61-class metrics recomputed from `predictions.npz` match `metrics.json` (`< 1e-4`); reused seed-42 runs match Phase 1 CSVs (`< 1e-3`).

---

## 5. Artifacts Generated & Remaining Work

- [`TRANSFORMER_FIVE_SEED_RESULTS.csv`](file:///d:/University%20work/7th%20semester/ANN%20and%20DL/ANN%20project%20final/Sign2Voice_Final/TRANSFORMER_FIVE_SEED_RESULTS.csv)
- [`TRANSFORMER_PAIRED_DIFFERENCES.csv`](file:///d:/University%20work/7th%20semester/ANN%20and%20DL/ANN%20project%20final/Sign2Voice_Final/TRANSFORMER_PAIRED_DIFFERENCES.csv)
- [`TRANSFORMER_EXPERIMENT_SUMMARY.md`](file:///d:/University%20work/7th%20semester/ANN%20and%20DL/ANN%20project%20final/Sign2Voice_Final/TRANSFORMER_EXPERIMENT_SUMMARY.md)
- [`PHASE_3_REPORT.md`](file:///d:/University%20work/7th%20semester/ANN%20and%20DL/ANN%20project%20final/Sign2Voice_Final/PHASE_3_REPORT.md)
- Updated [`EXPERIMENT_REGISTRY.csv`](file:///d:/University%20work/7th%20semester/ANN%20and%20DL/ANN%20project%20final/Sign2Voice_Final/EXPERIMENT_REGISTRY.csv)

**Remaining `pending` runs for Phase 4 (not started):** 4 runs (`mats_hgn4` seeds `21, 63, 84, 105`).
