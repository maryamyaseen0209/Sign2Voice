# Transformer Five-Seed Validation Summary (Phase 3)

**Models:** Raw Transformer (`raw_transformer`, 429,123 params) vs. HGN-5 Transformer (`hgn_transformer`, 447,043 params)  
**Seeds:** `21, 42 (reused Phase 1 verified), 63, 84, 105`  
**Split:** Locked v3 `contiguous_take_block_guard` (`train=2,276`, `validation=505`, `test=499`; external `mobile=2,236` [67 classes], `webcam=1,219` [61 classes])  
**Checkpoint selection:** Validation Macro-F1 only (never tuned on external devices)  
**Source CSVs:** [`TRANSFORMER_FIVE_SEED_RESULTS.csv`](file:///d:/University%20work/7th%20semester/ANN%20and%20DL/ANN%20project%20final/Sign2Voice_Final/TRANSFORMER_FIVE_SEED_RESULTS.csv), [`TRANSFORMER_PAIRED_DIFFERENCES.csv`](file:///d:/University%20work/7th%20semester/ANN%20and%20DL/ANN%20project%20final/Sign2Voice_Final/TRANSFORMER_PAIRED_DIFFERENCES.csv)

---

## 1. Five-Seed Aggregate Results (Mean ± SD, [Min, Max], ddof=1)

| Subset | Metric | Raw Transformer (429,123 params) | HGN-5 Transformer (447,043 params) | Paired Δ (HGN-5 − Raw) |
|---|---|---:|---:|---:|
| **Laptop Test (67)** | Accuracy | `0.9948 ± 0.0030` `[0.9920, 0.9980]` | `0.9900 ± 0.0049` `[0.9840, 0.9960]` | `−0.0048 ± 0.0067` |
| **Laptop Test (67)** | Macro-F1 | `0.9941 ± 0.0037` `[0.9897, 0.9979]` | `0.9862 ± 0.0062` `[0.9775, 0.9938]` | `−0.0079 ± 0.0087` |
| **Laptop Test (67)** | Weighted-F1 | `0.9947 ± 0.0032` `[0.9916, 0.9980]` | `0.9894 ± 0.0051` `[0.9829, 0.9958]` | `−0.0053 ± 0.0070` |
| **Laptop Test (67)** | Log-Loss | `0.0625 ± 0.0118` `[0.0458, 0.0791]` | `0.0309 ± 0.0105` `[0.0160, 0.0405]` | `−0.0316 ± 0.0201` |
| **Laptop Test (67)** | ECE | `0.0494 ± 0.0049` `[0.0412, 0.0539]` | `0.0103 ± 0.0033` `[0.0056, 0.0142]` | `−0.0391 ± 0.0071` |
| **Mobile (67)** | Macro-F1 | `0.6345 ± 0.0342` `[0.6132, 0.6952]` | **`0.7705 ± 0.0347`** `[0.7461, 0.8317]` | **`+0.1360 ± 0.0539`** |
| **Webcam (61)** | Macro-F1 | `0.8433 ± 0.0253` `[0.8027, 0.8721]` | `0.8561 ± 0.0244` `[0.8317, 0.8931]` | `+0.0128 ± 0.0410` |
| **Cross-Device Mean** | Macro-F1 | `0.7389 ± 0.0276` `[0.7080, 0.7837]` | **`0.8133 ± 0.0278`** `[0.7947, 0.8624]` | **`+0.0744 ± 0.0431`** |
| **Laptop Test (common 61)** | Macro-F1 | `0.9949 ± 0.0027` `[0.9920, 0.9976]` | `0.9872 ± 0.0037` `[0.9838, 0.9932]` | `−0.0077 ± 0.0060` |
| **Mobile (common 61)** | Macro-F1 | `0.6332 ± 0.0347` `[0.6112, 0.6946]` | **`0.7678 ± 0.0365`** `[0.7449, 0.8326]` | **`+0.1346 ± 0.0557`** |
| **Webcam (common 61)** | Macro-F1 | `0.8433 ± 0.0253` `[0.8027, 0.8721]` | `0.8561 ± 0.0244` `[0.8317, 0.8931]` | `+0.0128 ± 0.0410` |
| **Cross-Device (common 61)** | Macro-F1 | `0.7383 ± 0.0277` `[0.7070, 0.7833]` | **`0.8120 ± 0.0288`** `[0.7940, 0.8628]` | **`+0.0737 ± 0.0439`** |

---

## 2. Per-Seed Paired Comparison

| Seed | Raw Test F1 | Raw Mobile F1 | Raw Webcam F1 | Raw XDev F1 | HGN-5 Test F1 | HGN-5 Mobile F1 | HGN-5 Webcam F1 | HGN-5 XDev F1 | Δ Mobile | Δ Webcam | Δ XDev |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 21 | 0.9897 | 0.6952 | 0.8721 | 0.7837 | 0.9938 | 0.7562 | 0.8424 | 0.7993 | `+0.0610` | **`−0.0297`** | `+0.0156` |
| 42 | 0.9913 | 0.6215 | 0.8437 | 0.7326 | 0.9889 | 0.7605 | 0.8461 | 0.8033 | `+0.1390` | `+0.0024` | `+0.0707` |
| 63 | 0.9942 | 0.6132 | 0.8027 | 0.7080 | 0.9775 | 0.7461 | 0.8673 | 0.8067 | `+0.1329` | `+0.0646` | `+0.0987` |
| 84 | 0.9979 | 0.6241 | 0.8511 | 0.7376 | 0.9880 | 0.7578 | 0.8317 | 0.7947 | `+0.1337` | **`−0.0194`** | `+0.0571` |
| 105 | 0.9976 | 0.6183 | 0.8471 | 0.7327 | 0.9828 | 0.8317 | 0.8931 | 0.8624 | `+0.2134` | `+0.0460` | `+0.1297` |

---

## 3. Comparison: HGN-5 Gain in Temporal CNN vs. Transformer (Non-Universal Effect)

| Metric | Temporal CNN Δ (HGN-5 − Raw) | Transformer Δ (HGN-5 − Raw) | Consistency (Seeds Positive) |
|---|---:|---:|---|
| **Mobile (67) Macro-F1** | **`+0.2500 ± 0.0142`** | **`+0.1360 ± 0.0539`** | TCNN: 5/5 · Transformer: 5/5 |
| **Webcam (61) Macro-F1** | **`+0.0336 ± 0.0244`** | `+0.0128 ± 0.0410` | TCNN: **5/5** · Transformer: **3/5** |
| **Cross-Device Mean Macro-F1** | **`+0.1418 ± 0.0132`** | **`+0.0744 ± 0.0431`** | TCNN: 5/5 · Transformer: 5/5 |
| **Mobile (common 61) Macro-F1** | **`+0.2424 ± 0.0176`** | **`+0.1346 ± 0.0557`** | TCNN: 5/5 · Transformer: 5/5 |
| **Laptop Test (67) Macro-F1** | `−0.0045 ± 0.0048` | `−0.0079 ± 0.0087` | Slight negative trade-off in both |
| **Test ECE** | **`−0.1336 ± 0.0152`** | **`−0.0391 ± 0.0071`** | Improved in both (5/5) |

### Key Scientific Takeaways (Qualified, Not Universal)
1. **Substantial mobile gain in both architectures, but smaller and higher-variance for Transformer:** HGN-5 improves Mobile Macro-F1 on 5/5 seeds for both backbones, but the effect size is nearly twice as large and far lower-variance in Temporal CNN (`+0.2500 ± 0.0142`) than in Transformer (`+0.1360 ± 0.0539`). Part of the gap is because Raw Transformer starts higher than Raw Temporal CNN on Mobile (`0.6345` vs. `0.5471`).
2. **Webcam improvement is NOT universal:** While HGN-5 improves Webcam Macro-F1 on 5/5 seeds for Temporal CNN, for Transformer it improves on only **3/5 seeds** and *decreases* on seeds `21` (`−0.0297`) and `84` (`−0.0194`). The mean gain (`+0.0128 ± 0.0410`) spans zero.
3. **Architecture-dependent peak performance:** On average across 5 seeds, HGN-5 Temporal CNN (`0.8286 ± 0.0216` XDev F1) actually slightly edges out HGN-5 Transformer (`0.8133 ± 0.0278` XDev F1) despite having fewer than half the parameters (`193K` vs. `447K`), while the single strongest Transformer seed (`105`) reaches `0.8624`.
4. **In-domain ceiling trade-off persists:** Laptop Test Macro-F1 drops slightly in both backbones (`−0.0045` TCNN, `−0.0079` Transformer) when switching from Raw-126 to HGN-5.
