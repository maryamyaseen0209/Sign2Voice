# Phase 4 Report — Five-Seed MATS-Net HGN-4 Validation & HGN-5 Comparison

**Date:** 2026-12-29  
**Phase:** Phase 4 only (`mats_hgn4` seeds `21, 63, 84, 105` + verification of existing 5-seed `HGN-5`)  
**Phase 5 started:** No

---

## 1. Execution Counts

| Category | Count | Details |
|---|---:|---|
| Expected new Phase 4 runs | **4** | `mats_hgn4` seeds `21, 63, 84, 105` |
| Successful new Phase 4 runs | **4** | All exited with code 0 and passed strict 5-artifact validation |
| Failed runs | **0** | — |
| Remaining Phase 4 runs | **0** | — |
| Reused HGN-4 seed 42 | **1** | `research_upgrade/phase3/checkpoints/HGN-4.pt` (verified; `predictions.npz` materialized) |
| Existing HGN-5 verified (NOT retrained) | **5** | Seeds `21, 63, 84, 105` from `PaperRuns/runs/` + seed `42` from `research_upgrade/phase3/checkpoints/HGN-5.pt` |
| **Cumulative Phases 2–4 new runs** | **20 / 20** | **8** TCNN + **8** Transformer + **4** MATS-Net HGN-4 — **0 failed, 0 pending** |

---

## 2. All Four New HGN-4 Runs (Individual Table)

| Model | Seed | Status | Checkpoint | Predictions | Best Ep | Val F1 | Test F1 | Mobile F1 | Webcam F1 | XDev F1 | Train (s) | Latency (ms) |
|---|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `mats_hgn4` | 21 | `completed` | `journal_upgrade/runs/mats_hgn4/seed_21/checkpoint.pt` | `journal_upgrade/runs/mats_hgn4/seed_21/predictions.npz` | 15 | 0.9946 | 0.9901 | 0.8806 | 0.9170 | 0.8988 | 399.5 | 4.816 |
| `mats_hgn4` | 63 | `completed` | `journal_upgrade/runs/mats_hgn4/seed_63/checkpoint.pt` | `journal_upgrade/runs/mats_hgn4/seed_63/predictions.npz` | 5 | 0.9924 | 0.9728 | 0.8367 | 0.8727 | 0.8547 | 194.6 | 5.100 |
| `mats_hgn4` | 84 | `completed` | `journal_upgrade/runs/mats_hgn4/seed_84/checkpoint.pt` | `journal_upgrade/runs/mats_hgn4/seed_84/predictions.npz` | 12 | 0.9942 | 0.9848 | 0.8389 | 0.8952 | 0.8671 | 261.9 | 4.362 |
| `mats_hgn4` | 105 | `completed` | `journal_upgrade/runs/mats_hgn4/seed_105/checkpoint.pt` | `journal_upgrade/runs/mats_hgn4/seed_105/predictions.npz` | 8 | 0.9963 | 0.9820 | 0.7893 | 0.8973 | 0.8433 | 236.6 | 4.302 |

---

## 3. Independent Verification & Latency Parity

All 10 checkpoints (5 HGN-4 + 5 existing HGN-5) passed [`journal_upgrade/verify_phase4_hgn4_vs_hgn5.py`](file:///d:/University%20work/7th%20semester/ANN%20and%20DL/ANN%20project%20final/Sign2Voice_Final/journal_upgrade/verify_phase4_hgn4_vs_hgn5.py):
- `max_prob_repro_diff = 0.00000000` on all 10 checkpoints (both new and existing!).
- Recomputed 67-class and common 61-class metrics match saved `metrics.json` (`< 1e-4`) and Phase 1 reference CSVs (`< 1e-3`).
- Uniform single-sample CPU model-only latency: HGN-4 `4.713 ± 0.363 ms` (p95 `7.006 ms`) vs. HGN-5 `4.595 ± 0.409 ms` (p95 `6.795 ms`).

---

## 4. Artifacts Generated

- [`HGN4_FIVE_SEED_RESULTS.csv`](file:///d:/University%20work/7th%20semester/ANN%20and%20DL/ANN%20project%20final/Sign2Voice_Final/HGN4_FIVE_SEED_RESULTS.csv)
- [`HGN4_VS_HGN5_COMPARISON.csv`](file:///d:/University%20work/7th%20semester/ANN%20and%20DL/ANN%20project%20final/Sign2Voice_Final/HGN4_VS_HGN5_COMPARISON.csv)
- [`HGN_VARIANT_STABILITY_REPORT.md`](file:///d:/University%20work/7th%20semester/ANN%20and%20DL/ANN%20project%20final/Sign2Voice_Final/HGN_VARIANT_STABILITY_REPORT.md)
- [`PHASE_4_REPORT.md`](file:///d:/University%20work/7th%20semester/ANN%20and%20DL/ANN%20project%20final/Sign2Voice_Final/PHASE_4_REPORT.md)
- Updated [`EXPERIMENT_REGISTRY.csv`](file:///d:/University%20work/7th%20semester/ANN%20and%20DL/ANN%20project%20final/Sign2Voice_Final/EXPERIMENT_REGISTRY.csv)
