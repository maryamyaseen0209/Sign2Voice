# Statistical Analysis Summary (Journal Package)

See full tables in `tables/table_03_common61_evaluation.*`, `tables/table_08_paired_statistics.*`, and verbatim outputs in `raw_results/STATISTICAL_COMPARISONS.csv`, `raw_results/PAIRED_SEED_DIFFERENCES.csv`, and `raw_results/BOOTSTRAP_CONFIDENCE_INTERVALS.csv`.

- **Paired design:** Identical seeds (`21, 42, 63, 84, 105`), exact row-matched predictions, and identical `recording_group` take-blocks (`474` Mobile-67, `432` Mobile-c61, `244` Webcam-61, `100` Laptop-test-67).
- **Test-sample uncertainty:** `B = 10,000` paired take-block bootstrap resamples (seed `20261229`); absent classes (`2·TP+FP+FN = 0`) excluded from the macro-F1 denominator.
- **Training-seed variability:** `n = 5` paired differences (mean, SD, Cohen's `d_z`, paired `t`-test with Holm–Bonferroni correction across the 4 primary comparisons within each subset, Wilcoxon exact signed-rank test).
- **Headline distinction:** Only `HGN-5 TCNN − Raw TCNN` and `HGN-5 Trans − Raw Trans` on Mobile (`67` and `common 61`) achieve significance on **both** take-block bootstrap CIs and Holm-adjusted seed-level `t`-tests. `MATS HGN-4 − MATS HGN-5` excludes zero under take-block resampling (`[+0.0301, +0.0449]` Mobile, `[+0.0199, +0.0417]` Webcam) but remains non-significant across seeds (`p_Holm = 0.4813` / `0.2439`). `MATS HGN-5 − HGN-5 TCNN` is inconclusive on both axes (CI spanning zero is **not** proof of equivalence).
- **Explicit caveats:** Signer IDs are unavailable (no signer-level independence claim); external subsets were previously inspected during development (exploratory/post-hoc framing).
