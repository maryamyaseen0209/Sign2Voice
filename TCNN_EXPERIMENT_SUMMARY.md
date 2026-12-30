# Temporal CNN Five-Seed Validation Summary (Phase 2)

**Models:** Raw Temporal CNN (`raw_tcnn`, 139,715 params) vs. HGN-5 Temporal CNN (`hgn_tcnn`, 193,475 params)  
**Seeds:** `21, 42 (reused Phase 1 verified), 63, 84, 105`  
**Split:** Locked v3 `contiguous_take_block_guard` (`train=2,276`, `validation=505`, `test=499`; external `mobile=2,236` [67 classes], `webcam=1,219` [61 classes])  
**Checkpoint selection:** Validation Macro-F1 only (never tuned on external devices)  
**Source CSVs:** [`TCNN_FIVE_SEED_RESULTS.csv`](file:///d:/University%20work/7th%20semester/ANN%20and%20DL/ANN%20project%20final/Sign2Voice_Final/TCNN_FIVE_SEED_RESULTS.csv), [`TCNN_PAIRED_DIFFERENCES.csv`](file:///d:/University%20work/7th%20semester/ANN%20and%20DL/ANN%20project%20final/Sign2Voice_Final/TCNN_PAIRED_DIFFERENCES.csv)

---

## 1. Five-Seed Aggregate Results (Mean ± SD, ddof=1)

| Subset | Metric | Raw Temporal CNN (139,715 params) | HGN-5 Temporal CNN (193,475 params) | Paired Δ (HGN-5 − Raw) |
|---|---|---:|---:|---:|
| **Laptop Test (67)** | Accuracy | `0.9932 ± 0.0023` | `0.9916 ± 0.0038` | `−0.0016 ± 0.0036` |
| **Laptop Test (67)** | Macro-F1 | `0.9937 ± 0.0023` | `0.9893 ± 0.0050` | `−0.0045 ± 0.0048` |
| **Laptop Test (67)** | Weighted-F1 | `0.9931 ± 0.0023` | `0.9913 ± 0.0040` | `−0.0018 ± 0.0037` |
| **Laptop Test (67)** | Macro Precision | `0.9953 ± 0.0018` | `0.9920 ± 0.0045` | — |
| **Laptop Test (67)** | Macro Recall | `0.9931 ± 0.0027` | `0.9895 ± 0.0043` | — |
| **Laptop Test (67)** | Log-Loss | `0.1913 ± 0.0269` | `0.0414 ± 0.0120` | `−0.1499 ± 0.0277` |
| **Laptop Test (67)** | ECE | `0.1496 ± 0.0159` | `0.0159 ± 0.0015` | `−0.1336 ± 0.0152` |
| **Mobile (67)** | Macro-F1 | `0.5471 ± 0.0261` | **`0.7971 ± 0.0252`** | **`+0.2500 ± 0.0142`** |
| **Webcam (61)** | Macro-F1 | `0.8265 ± 0.0151` | **`0.8602 ± 0.0185`** | **`+0.0336 ± 0.0244`** |
| **Cross-Device Mean** | Macro-F1 | `0.6869 ± 0.0149` | **`0.8286 ± 0.0216`** | **`+0.1418 ± 0.0132`** |
| **Laptop Test (common 61)** | Macro-F1 | `0.9931 ± 0.0025` | `0.9885 ± 0.0050` | `−0.0046 ± 0.0049` |
| **Mobile (common 61)** | Macro-F1 | `0.5533 ± 0.0264` | **`0.7956 ± 0.0236`** | **`+0.2424 ± 0.0176`** |
| **Webcam (common 61)** | Macro-F1 | `0.8265 ± 0.0151` | **`0.8602 ± 0.0185`** | **`+0.0336 ± 0.0244`** |
| **Cross-Device (common 61)** | Macro-F1 | `0.6899 ± 0.0152` | **`0.8279 ± 0.0203`** | **`+0.1380 ± 0.0124`** |
| **Compute** | Train time (s) | `114.2 ± 30.0` | `96.8 ± 22.5` | — |

---

## 2. Per-Seed Paired Comparison (Cross-Device Macro-F1)

| Seed | Raw Source | Raw Test F1 | Raw Mobile F1 | Raw Webcam F1 | Raw XDev F1 | HGN-5 Test F1 | HGN-5 Mobile F1 | HGN-5 Webcam F1 | HGN-5 XDev F1 | Δ XDev F1 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 21 | Phase 2 | 0.9931 | 0.5128 | 0.8208 | 0.6668 | 0.9914 | 0.7531 | 0.8308 | 0.7920 | **`+0.1252`** |
| 42 | Reused P1 | 0.9931 | 0.5254 | 0.8381 | 0.6818 | 0.9914 | 0.7994 | 0.8537 | 0.8265 | **`+0.1447`** |
| 63 | Phase 2 | 0.9947 | 0.5637 | 0.8089 | 0.6863 | 0.9949 | 0.8122 | 0.8768 | 0.8445 | **`+0.1582`** |
| 84 | Phase 2 | 0.9970 | 0.5695 | 0.8460 | 0.7078 | 0.9865 | 0.8082 | 0.8712 | 0.8397 | **`+0.1319`** |
| 105 | Phase 2 | 0.9908 | 0.5642 | 0.8189 | 0.6916 | 0.9822 | 0.8126 | 0.8684 | 0.8405 | **`+0.1489`** |

---

## 3. Scientific Interpretation

1. **Consistent, large cross-device gain from HGN-5 representation alone:** Keeping the exact `TemporalCNN` architecture and matched training policy fixed, HGN-5 improves Mobile Macro-F1 by **`+0.2500 ± 0.0142`** (range `+0.2387` to `+0.2740`), Webcam Macro-F1 by **`+0.0336 ± 0.0244`** (positive on 5/5 seeds), and Cross-Device Mean Macro-F1 by **`+0.1418 ± 0.0132`** (positive on 5/5 seeds).
2. **Holds on the common 61-class subset:** Restricting to the 61 classes shared across all three camera setups produces nearly identical gains (`Δ Mobile-61 = +0.2424 ± 0.0176`, `Δ XDev-61 = +0.1380 ± 0.0124`), ruling out the 6 mobile-only classes as the driver.
3. **Calibration improves dramatically:** Even with validation-only temperature scaling, Raw TCNN remains overconfident/poorly calibrated (`ECE = 0.1496 ± 0.0159`, `log_loss = 0.1913 ± 0.0269`), whereas HGN-5 TCNN achieves `ECE = 0.0159 ± 0.0015` and `log_loss = 0.0414 ± 0.0120`.
4. **In-domain ceiling trade-off:** Laptop test Macro-F1 decreases slightly from `0.9937 ± 0.0023` to `0.9893 ± 0.0050` (`Δ = −0.0045 ± 0.0048`), a negligible cost relative to the `+0.2500` mobile generalization gain.
