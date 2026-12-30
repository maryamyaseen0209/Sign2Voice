# Statistical Analysis Report — Sign2Voice-PK Journal Upgrade (Phase 5)

**Scope:** Paired statistical comparison across all 30 verified core runs (6 models × 5 matched seeds: `21, 42, 63, 84, 105`).  
**Bootstrap design:** Paired take-block bootstrap (`B = 10,000` resamples, RNG seed `20261229`), resampling `recording_group` take-blocks with replacement jointly across paired models and seeds.  
**Multiple-comparison adjustment:** Holm–Bonferroni across the 4 prioritized comparisons within each evaluation subset (`paired_t_p_holm4`).  
**Data alignment:** `exact_row_match` confirmed between `dataset_manifest.csv` `recording_group`s and `dataset.npz` labels for all subsets (Mobile-67: 2,236 clips / 474 blocks; Mobile-common61: 2,033 clips / 432 blocks; Webcam-61: 1,219 clips / 244 blocks; Laptop-test-67: 499 clips / 100 blocks). All 30 prediction files aligned and verified.

---

## 1. Key Methodological Qualifications

1. **No signer-level independence claim:** The publisher dataset does not include signer identifiers. Resampling preserves `recording_group` take-block dependencies (reducing optimistic bias relative to i.i.d. clip-level bootstrapping), **not** signer-level independence.
2. **Prior inspection of external subsets:** `mobile_data` and `webcam_data` were inspected during earlier research iterations. These analyses should be framed as **rigorous post-hoc / exploratory paired validation**, not strictly blinded confirmatory testing.
3. **CI containing zero ≠ proof of equivalence:** Where a 95% confidence interval spans zero (or `p_Holm >= 0.05`), the result indicates insufficient evidence to reject zero difference under this design — **not** statistical proof that the two models are equivalent.
4. **Absent-class treatment:** In any bootstrap resample where a class `c` has zero true and zero predicted occurrences (`2·TP + FP + FN = 0`), it is excluded from the macro-F1 denominator (`nanmean` over active classes). On all full un-resampled subsets, all 67 / 61 target classes are present.
5. **Two distinct uncertainty sources kept separate:**
   - **Test-sample uncertainty:** 10,000-resample paired take-block bootstrap 95% CI (solid bars in `fig_phase5_ci_comparison`).
   - **Training-seed variability:** `n = 5` paired seeds mean ± SD, Cohen's `d_z = mean / SD`, paired two-sided `t`-test (`p_raw` and `p_Holm`), and Wilcoxon signed-rank test (exact floor `p = 0.0625` at `n = 5` when all 5 differences share the same sign).

---

## 2. Prioritized Paired Comparisons (A − B)

### Mobile-67 (2,236 clips, 474 take-blocks)

| Comparison (A − B) | Mean Δ | Seed SD | Cohen's `d_z` | Seeds + | 10k Block-Boot 95% CI | `p_raw` (t) | `p_Holm` (t) | Wilcoxon `p` | Direction |
|---|---:|---:|---:|---:|---|---:|---:|---:|---|
| **HGN-5 TCNN − Raw TCNN** | **`+0.2500`** | `0.0141` | `+17.702` | **5/5** | `[+0.2343, +0.2685]` | `0.000002` | **`0.000008`** | `0.0625` | `A > B` |
| **HGN-5 Trans − Raw Trans** | **`+0.1360`** | `0.0539` | `+2.521` | **5/5** | `[+0.1221, +0.1516]` | `0.004876` | **`0.014628`** | `0.0625` | `A > B` |
| MATS HGN-4 − MATS HGN-5 | `+0.0368` | `0.0598` | `+0.616` | 4/5 | `[+0.0301, +0.0449]` | `0.240651` | `0.481302` | `0.3125` | `A > B` (seed-sensitive) |
| MATS HGN-5 − HGN-5 TCNN | `+0.0056` | `0.0254` | `+0.219` | 3/5 | `[−0.0037, +0.0155]` | `0.649308` | `0.649308` | `0.8125` | Inconclusive |

### Webcam-61 (1,219 clips, 244 take-blocks)

| Comparison (A − B) | Mean Δ | Seed SD | Cohen's `d_z` | Seeds + | 10k Block-Boot 95% CI | `p_raw` (t) | `p_Holm` (t) | Wilcoxon `p` | Direction |
|---|---:|---:|---:|---:|---|---:|---:|---:|---|
| HGN-5 TCNN − Raw TCNN | `+0.0336` | `0.0244` | `+1.378` | **5/5** | `[+0.0180, +0.0561]` | `0.036875` | `0.147500` | `0.0625` | `A > B` (sample-clear, Holm-borderline at `n=5`) |
| HGN-5 Trans − Raw Trans | `+0.0128` | `0.0410` | `+0.311` | 3/5 | `[−0.0067, +0.0381]` | `0.524987` | `1.000000` | `0.6250` | Inconclusive |
| MATS HGN-4 − MATS HGN-5 | `+0.0304` | `0.0294` | `+1.037` | **5/5** | `[+0.0199, +0.0417]` | `0.081304` | `0.243912` | `0.0625` | `A > B` (sample-clear, seed-variable) |
| MATS HGN-5 − HGN-5 TCNN | `+0.0066` | `0.0212` | `+0.312` | 3/5 | `[−0.0084, +0.0222]` | `0.523454` | `1.000000` | `0.6250` | Inconclusive |

### Mobile Common 61-Class (2,033 clips, 432 take-blocks)

| Comparison (A − B) | Mean Δ | Seed SD | Cohen's `d_z` | Seeds + | 10k Block-Boot 95% CI | `p_raw` (t) | `p_Holm` (t) |
|---|---:|---:|---:|---:|---|---:|---:|
| **HGN-5 TCNN − Raw TCNN** | **`+0.2424`** | `0.0176` | `+13.777` | **5/5** | `[+0.2259, +0.2619]` | `0.000007` | **`0.000028`** |
| **HGN-5 Trans − Raw Trans** | **`+0.1346`** | `0.0557` | `+2.416` | **5/5** | `[+0.1203, +0.1514]` | `0.005679` | **`0.017037`** |
| MATS HGN-4 − MATS HGN-5 | `+0.0339` | `0.0550` | `+0.617` | 4/5 | `[+0.0266, +0.0424]` | `0.239843` | `0.479686` |
| MATS HGN-5 − HGN-5 TCNN | `+0.0061` | `0.0285` | `+0.213` | 3/5 | `[−0.0034, +0.0168]` | `0.659265` | `0.659265` |

### Laptop Test-67 (499 clips, 100 take-blocks)

All four comparisons span zero in both the 10k take-block bootstrap CI and Holm-adjusted paired `t`-test (`p_Holm` from `0.4128` to `0.6784`), reflecting ceiling-level in-domain accuracy (`0.982–0.994`).

---

## 3. Core Scientific Synthesis

1. **Representation normalization (HGN-5 vs. Raw) is the dominant, statistically robust driver on Mobile:** Both Temporal CNN (`+0.2500`, `p_Holm = 8e-6`) and Transformer (`+0.1360`, `p_Holm = 0.0146`) pass both take-block bootstrap and Holm–Bonferroni seed-level significance on Mobile-67 and Mobile-common61.
2. **HGN-4 vs. HGN-5 illustrates sample-vs-seed uncertainty divergence:** The 10k take-block bootstrap CIs exclude zero on both Mobile (`[+0.0301, +0.0449]`) and Webcam (`[+0.0199, +0.0417]`), **but seed-level variability is large** (`p_Holm = 0.4813` Mobile, `0.2439` Webcam; seed 105 reverses on Mobile). Claims must stay qualified accordingly.
3. **Architecture complexity (MATS-Net HGN-5 vs. HGN-5 TCNN) shows no clear statistically supported gain:** Differences are small (`+0.0056` Mobile, `+0.0066` Webcam), split `3/5` vs. `2/5` across seeds, and both bootstrap CIs and paired `t`-tests span zero.
