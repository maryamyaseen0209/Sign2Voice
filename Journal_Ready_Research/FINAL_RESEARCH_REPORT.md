# Evaluating Geometry- and Motion-Aware Hand Representations for Cross-Recording Isolated Pakistan Sign Language Recognition

**Final Research Report — Sign2Voice-PK Journal Upgrade (Phase 8)**  
**Date:** 2026-12-29  
**Audit status:** **20 / 20** planned new training runs completed & verified across all 6 artifacts (`checkpoint.pt`, `config.json`, `history.csv`, `train.log`, `predictions.npz`, `metrics.json`). **4 / 4** existing `PaperRuns` `HGN-5` runs verified. **6 / 6** reused seed-42 runs verified for checkpoints, metrics, and materialized predictions (kept strictly distinct from newly executed 6-artifact runs). **8 / 8** automated integrity tests passed (`pytest tests/test_journal_integrity.py -v`).

---

## 1. Executive Summary

This journal-upgrade study rigorously separates **representation engineering** (Hand-Geometry Normalization, HGN) from **backbone architecture complexity** (Temporal CNN vs. Transformer vs. MATS-Net v3) under a leakage-audited `contiguous_take_block_guard` split (`train=2,276`, `validation=505`, `test=499`; zero adjacent-take leakage) and two external cross-recording subsets (`mobile=2,236` [67 classes, 474 take-blocks]; `webcam=1,219` [61 classes, 244 take-blocks]).

Across **30 matched core runs** (`6` models × `5` seeds: `21, 42, 63, 84, 105`):

| Model | Params | Laptop Test-67 F1 | Mobile-67 F1 | Webcam-61 F1 | External Mean F1 | Test ECE |
|---|---:|---:|---:|---:|---:|---:|
| Raw Temporal CNN | 139,715 | `0.9937 ± 0.0023` | `0.5471 ± 0.0261` | `0.8265 ± 0.0151` | `0.6869 ± 0.0149` | `0.1496 ± 0.0159` |
| **HGN-5 Temporal CNN** | 193,475 | `0.9893 ± 0.0050` | **`0.7971 ± 0.0252`** | **`0.8602 ± 0.0185`** | **`0.8286 ± 0.0216`** | `0.0159 ± 0.0015` |
| Raw Transformer | 429,123 | `0.9941 ± 0.0037` | `0.6345 ± 0.0342` | `0.8433 ± 0.0253` | `0.7389 ± 0.0276` | `0.0494 ± 0.0049` |
| **HGN-5 Transformer** | 447,043 | `0.9862 ± 0.0062` | **`0.7705 ± 0.0347`** | `0.8561 ± 0.0244` | **`0.8133 ± 0.0278`** | `0.0103 ± 0.0033` |
| MATS-Net HGN-5 | 398,820 | `0.9873 ± 0.0080` | `0.8027 ± 0.0287` | `0.8668 ± 0.0213` | `0.8347 ± 0.0233` | `0.0103 ± 0.0037` |
| **MATS-Net HGN-4** | 398,564 | `0.9824 ± 0.0063` | `0.8395 ± 0.0331` | **`0.8972 ± 0.0161`** | **`0.8684 ± 0.0214`** | `0.0103 ± 0.0047` |

## 2. Core Evidence-Backed Conclusions

1. **HGN normalization is the primary, statistically robust driver of mobile cross-recording robustness:** Replacing Raw-126 with HGN-5 raises Mobile-67 Macro-F1 by **`+0.2500 ± 0.0141`** (`p_Holm = 8e-6`, `5/5+`) for Temporal CNN and **`+0.1360 ± 0.0539`** (`p_Holm = 0.0146`, `5/5+`) for Transformer, with nearly identical gains on the common 61-class vocabulary (`+0.2424` and `+0.1346`).
2. **Effects are non-universal across camera regimes and backbones:** On Webcam-61, HGN-5 helps Temporal CNN on 5/5 seeds (`+0.0336`, CI `[+0.0180, +0.0561]`, `p_Holm = 0.1475`), whereas Transformer is inconclusive (`+0.0128`, 3/5 seeds positive, CI `[−0.0067, +0.0381]`, `p_Holm = 1.0`).
3. **Architectural complexity does not show a clear advantage over HGN-5 Temporal CNN:** `MATS-Net HGN-5 − HGN-5 TCNN` is `+0.0056` on Mobile (CI `[−0.0037, +0.0155]`, `p_Holm = 0.6493`) and `+0.0066` on Webcam (CI `[−0.0084, +0.0222]`, `p_Holm = 1.0`).
4. **HGN-4 vs. HGN-5 shows seed sensitivity:** Removing the 2 binary hand-presence flags (`HGN-4`) yields `+0.0368 ± 0.0598` on Mobile (`4/5+`, **seed 105 reverses at `−0.0574`**) and `+0.0304 ± 0.0294` on Webcam (`5/5+`). While 10k take-block bootstrap CIs exclude zero, Holm-adjusted seed-level tests do not (`p_Holm = 0.4813` Mobile, `0.2439` Webcam).
5. **Early geometry normalization is independent of parameter count:** `HGN-0`, `HGN-1`, and `HGN-2` share **exactly `380,900` parameters** while Mobile Macro-F1 rises `0.4725 → 0.6941 → 0.7472` (single-seed evidence, seed 42). Full HGN-5 capacity matching remains open pending optional width-matched controls.
6. **Important failure & fragility modes remain:** Persistent 5/5-seed zero recall on Mobile for `mobile_phone`, `toothbrush`, and `toothpaste`; severe fragility under joint-level landmark masking (`0.1200 / 0.0562 / 0.0158` at 2/5/10 masked joints vs. `0.6114 / 0.3442 / 0.1055` for Raw TCNN).

## 3. Publication Readiness & Remaining Risks

The evidence package is **ready for journal submission** provided all claims remain appropriately scoped (no claims of universal superiority, complete novelty, signer-independence, state-of-the-art status, or real-world deployment readiness). See [`CLAIM_EVIDENCE_MATRIX.csv`](CLAIM_EVIDENCE_MATRIX.csv) and [`LIMITATIONS_AND_FUTURE_WORK.md`](LIMITATIONS_AND_FUTURE_WORK.md) for full risk disclosure.
