# Phase 5 Report — Rigorous Statistical Analysis

**Date:** 2026-12-29  
**Phase:** Phase 5 only (paired seed-wise & 10,000-resample take-block bootstrap statistical analysis)  
**Phase 6 started:** No

---

## 1. Pre-Analysis Verification

- All **30 / 30** core matrix runs (`6` models × `5` seeds: `21, 42, 63, 84, 105`) verified to have valid checkpoints and saved prediction arrays.
- Ground-truth labels verified identical across paired runs.
- `recording_group` take-blocks aligned with `exact_row_match` on all subsets (`474` mobile blocks, `432` mobile common-61 blocks, `244` webcam blocks, `100` laptop test blocks).

---

## 2. Deliverables Generated

- [`STATISTICAL_COMPARISONS.csv`](file:///d:/University%20work/7th%20semester/ANN%20and%20DL/ANN%20project%20final/Sign2Voice_Final/STATISTICAL_COMPARISONS.csv) (20 rows: 4 comparisons × 5 subsets)
- [`PAIRED_SEED_DIFFERENCES.csv`](file:///d:/University%20work/7th%20semester/ANN%20and%20DL/ANN%20project%20final/Sign2Voice_Final/PAIRED_SEED_DIFFERENCES.csv) (100 rows: 4 comparisons × 5 subsets × 5 seeds with per-seed 10k block-boot CIs)
- [`BOOTSTRAP_CONFIDENCE_INTERVALS.csv`](file:///d:/University%20work/7th%20semester/ANN%20and%20DL/ANN%20project%20final/Sign2Voice_Final/BOOTSTRAP_CONFIDENCE_INTERVALS.csv) (120 rows: per-seed + `seed_mean` 10k block-boot CIs)
- [`COMMON61_STATISTICAL_RESULTS.csv`](file:///d:/University%20work/7th%20semester/ANN%20and%20DL/ANN%20project%20final/Sign2Voice_Final/COMMON61_STATISTICAL_RESULTS.csv)
- [`STATISTICAL_ANALYSIS_REPORT.md`](file:///d:/University%20work/7th%20semester/ANN%20and%20DL/ANN%20project%20final/Sign2Voice_Final/STATISTICAL_ANALYSIS_REPORT.md)
- [`PHASE_5_REPORT.md`](file:///d:/University%20work/7th%20semester/ANN%20and%20DL/ANN%20project%20final/Sign2Voice_Final/PHASE_5_REPORT.md)
- LaTeX tables:
  - [`journal_upgrade/tables/table_phase5_main.tex`](file:///d:/University%20work/7th%20semester/ANN%20and%20DL/ANN%20project%20final/Sign2Voice_Final/journal_upgrade/tables/table_phase5_main.tex)
  - [`journal_upgrade/tables/table_phase5_common61.tex`](file:///d:/University%20work/7th%20semester/ANN%20and%20DL/ANN%20project%20final/Sign2Voice_Final/journal_upgrade/tables/table_phase5_common61.tex)
- Figures (PNG & PDF):
  - [`journal_upgrade/figures/fig_phase5_ci_comparison.png`](file:///d:/University%20work/7th%20semester/ANN%20and%20DL/ANN%20project%20final/Sign2Voice_Final/journal_upgrade/figures/fig_phase5_ci_comparison.png) / [`.pdf`](file:///d:/University%20work/7th%20semester/ANN%20and%20DL/ANN%20project%20final/Sign2Voice_Final/journal_upgrade/figures/fig_phase5_ci_comparison.pdf)
  - [`journal_upgrade/figures/fig_phase5_seed_paired_diffs.png`](file:///d:/University%20work/7th%20semester/ANN%20and%20DL/ANN%20project%20final/Sign2Voice_Final/journal_upgrade/figures/fig_phase5_seed_paired_diffs.png) / [`.pdf`](file:///d:/University%20work/7th%20semester/ANN%20and%20DL/ANN%20project%20final/Sign2Voice_Final/journal_upgrade/figures/fig_phase5_seed_paired_diffs.pdf)
- Reproducible analysis script: [`journal_upgrade/run_phase5_stats.py`](file:///d:/University%20work/7th%20semester/ANN%20and%20DL/ANN%20project%20final/Sign2Voice_Final/journal_upgrade/run_phase5_stats.py)

---

## 3. Headline Statistical Outcomes

- **Mobile-67 & Mobile-common61:** `HGN-5 TCNN − Raw TCNN` (`+0.2500`, `p_Holm = 0.000008`) and `HGN-5 Transformer − Raw Transformer` (`+0.1360`, `p_Holm = 0.0146`) are both strongly supported across **both** take-block bootstrap CIs and Holm-adjusted seed-level paired `t`-tests.
- **Webcam-61:** `HGN-5 TCNN − Raw TCNN` (`+0.0336`, `5/5+`, CI `[+0.0180, +0.0561]`, `p_Holm = 0.1475`) and `MATS HGN-4 − MATS HGN-5` (`+0.0304`, `5/5+`, CI `[+0.0199, +0.0417]`, `p_Holm = 0.2439`) exclude zero under take-block resampling but remain sensitive to seed-level variance at `n = 5`.
- **MATS-Net HGN-5 vs. HGN-5 TCNN:** Inconclusive on both external subsets (`+0.0056` Mobile, `+0.0066` Webcam; both bootstrap CIs and `p_Holm` span zero — **not** proof of equivalence).

Phase 6 has **not** been started.
