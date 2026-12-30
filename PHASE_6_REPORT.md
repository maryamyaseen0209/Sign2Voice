# Phase 6 Report — Parameter-Count & Capacity Analysis

**Date:** 2026-12-29  
**Phase:** Phase 6 only (verification, incremental analysis, and capacity-matched control design)  
**Additional training executed:** **None** (paused for user approval as instructed)  
**Phase 7 started:** No

---

## 1. Key Verified Findings

1. **`HGN-0`, `HGN-1`, `HGN-2` verified exact match:** All three have exactly **`380,900` trainable parameters** (`Δ = 0`), matching checkpoint SHA-256 hashes in `PaperRuns/research_upgrade/phase3/hgn_ablation_results.csv`.
   - `HGN-0` (Raw 126-D): Mobile Macro-F1 **`0.4725`**, Webcam `0.8505`, XDev `0.6615`
   - `HGN-1` (+ Wrist centering): Mobile Macro-F1 **`0.6941`** (**`+0.2216`**), Webcam `0.8139` (`−0.0366`), XDev `0.7540`
   - `HGN-2` (+ Palm-scale norm): Mobile Macro-F1 **`0.7472`** (**`+0.0531`**), Webcam `0.8475` (`+0.0336`), XDev `0.7973`
   *(Single-seed evidence: seed 42 only.)*
2. **Later steps add input-projection parameters:**
   - `HGN-3` (+ Wrist trajectory, 132-D): `381,668` params (`+768`), Mobile `0.8031` (`+0.0559`)
   - `HGN-4` (+ Temporal velocity, 264-D): `398,564` params (`+16,896`), Mobile `0.8519` (`+0.0488`)
   - `HGN-5` (+ Hand presence, 266-D): `398,820` params (`+256`), Mobile `0.7949` (`−0.0570` on seed 42)
3. **Raw vs. HGN-5 backbone parameter gaps:**
   - Temporal CNN: `raw_tcnn` = `139,715` vs. `hgn_tcnn` = `193,475` (`−53,760`, `−27.79%`)
   - Transformer: `raw_transformer` = `429,123` vs. `hgn_transformer` = `447,043` (`−17,920`, `−4.01%`)

---

## 2. Deliverables Generated

- [`HGN_INCREMENTAL_CONTRIBUTIONS.csv`](file:///d:/University%20work/7th%20semester/ANN%20and%20DL/ANN%20project%20final/Sign2Voice_Final/HGN_INCREMENTAL_CONTRIBUTIONS.csv)
- [`PARAMETER_CONTROLLED_COMPARISON.csv`](file:///d:/University%20work/7th%20semester/ANN%20and%20DL/ANN%20project%20final/Sign2Voice_Final/PARAMETER_CONTROLLED_COMPARISON.csv)
- [`CAPACITY_ANALYSIS_REPORT.md`](file:///d:/University%20work/7th%20semester/ANN%20and%20DL/ANN%20project%20final/Sign2Voice_Final/CAPACITY_ANALYSIS_REPORT.md)
- [`PHASE_6_REPORT.md`](file:///d:/University%20work/7th%20semester/ANN%20and%20DL/ANN%20project%20final/Sign2Voice_Final/PHASE_6_REPORT.md)
- Figures (PNG & PDF):
  - [`journal_upgrade/figures/fig_phase6_hgn_progression.png`](file:///d:/University%20work/7th%20semester/ANN%20and%20DL/ANN%20project%20final/Sign2Voice_Final/journal_upgrade/figures/fig_phase6_hgn_progression.png) / [`.pdf`](file:///d:/University%20work/7th%20semester/ANN%20and%20DL/ANN%20project%20final/Sign2Voice_Final/journal_upgrade/figures/fig_phase6_hgn_progression.pdf)
  - [`journal_upgrade/figures/fig_phase6_params_vs_f1.png`](file:///d:/University%20work/7th%20semester/ANN%20and%20DL/ANN%20project%20final/Sign2Voice_Final/journal_upgrade/figures/fig_phase6_params_vs_f1.png) / [`.pdf`](file:///d:/University%20work/7th%20semester/ANN%20and%20DL/ANN%20project%20final/Sign2Voice_Final/journal_upgrade/figures/fig_phase6_params_vs_f1.pdf)
- Script: [`journal_upgrade/run_phase6_capacity.py`](file:///d:/University%20work/7th%20semester/ANN%20and%20DL/ANN%20project%20final/Sign2Voice_Final/journal_upgrade/run_phase6_capacity.py)

---

## 3. Approval Request Before Optional Training

Please confirm which option you prefer before executing any additional runs beyond the original 20:
1. **Recommended:** Width-matched 5-seed controls (`raw_tcnn_wide` `hidden=157` [`194,119` params] + `raw_transformer_wide` `hidden=132` [`455,203` params]) — **10 runs**, ~40–50 min CPU total.
2. **Fast screen:** Same two width-matched controls on **seed 42 only** — **2 runs**, ~7 min CPU total.
3. **Skip extra training** and document full HGN-5 capacity matching as future work / limitation (relying on the exact `380,900`-param `HGN-0/1/2` control).
