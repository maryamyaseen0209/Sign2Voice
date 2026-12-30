# HGN-4 vs. HGN-5 Stability Report (Phase 4)

**Variants compared:**
- **MATS-Net HGN-4** (`mats_hgn4`, 264-D features, **398,564** params — excludes the 2 binary hand-presence flags)
- **MATS-Net HGN-5** (`mats_hgn5`, 266-D features, **398,820** params — includes the 2 binary hand-presence flags)

**Matched seeds:** `21, 42, 63, 84, 105`  
**Split:** Locked v3 `contiguous_take_block_guard` (`2,276 / 505 / 499`; external `mobile=2,236` [67 classes], `webcam=1,219` [61 classes])  
**Checkpoint selection:** Validation Macro-F1 only (never tuned on external devices)  
**Source CSVs:** [`HGN4_FIVE_SEED_RESULTS.csv`](file:///d:/University%20work/7th%20semester/ANN%20and%20DL/ANN%20project%20final/Sign2Voice_Final/HGN4_FIVE_SEED_RESULTS.csv), [`HGN4_VS_HGN5_COMPARISON.csv`](file:///d:/University%20work/7th%20semester/ANN%20and%20DL/ANN%20project%20final/Sign2Voice_Final/HGN4_VS_HGN5_COMPARISON.csv)

---

## 1. Five-Seed Aggregate Summary (Mean ± SD, ddof=1)

| Metric | MATS-Net HGN-4 (398,564 params) | MATS-Net HGN-5 (398,820 params) | Paired Δ (HGN-4 − HGN-5) | Seeds HGN-4 > HGN-5 |
|---|---:|---:|---:|---:|
| Validation Macro-F1 | `0.9944 ± 0.0014` | `0.9932 ± 0.0018` | `+0.0013 ± 0.0024` | 3/5 (1 tie) |
| Laptop Test (67) Macro-F1 | `0.9824 ± 0.0063` | `0.9873 ± 0.0080` | `−0.0049 ± 0.0099` | 2/5 |
| **Mobile (67) Macro-F1** | `0.8395 ± 0.0331` | `0.8027 ± 0.0287` | `+0.0368 ± 0.0598` | **4/5** |
| **Webcam (61) Macro-F1** | `0.8972 ± 0.0161` | `0.8668 ± 0.0213` | `+0.0305 ± 0.0294` | **5/5** |
| **External Mean Macro-F1** | `0.8684 ± 0.0214` | `0.8347 ± 0.0233` | `+0.0336 ± 0.0425` | **4/5** |
| Laptop Test (common 61) Macro-F1 | `0.9810 ± 0.0063` | `0.9870 ± 0.0082` | `−0.0060 ± 0.0095` | 2/5 |
| Mobile (common 61) Macro-F1 | `0.8356 ± 0.0328` | `0.8017 ± 0.0262` | `+0.0339 ± 0.0550` | **4/5** |
| External Mean (common 61) Macro-F1 | `0.8664 ± 0.0213` | `0.8343 ± 0.0221` | `+0.0322 ± 0.0401` | **4/5** |
| Test Log-Loss | `0.0528 ± 0.0215` | `0.0467 ± 0.0243` | `+0.0061 ± 0.0395` | — |
| Test ECE | `0.0103 ± 0.0047` | `0.0103 ± 0.0037` | `0.0000 ± 0.0075` | — |
| Model-only CPU Latency (median, ms) | `4.713 ± 0.363` | `4.595 ± 0.409` | `+0.117 ± 0.673` | — |
| Model-only CPU Latency (p95, ms) | `7.006 ± 2.606` | `6.795 ± 2.197` | `+0.211 ± 3.929` | — |

---

## 2. Paired Seed-Wise Breakdown (Cross-Device & Mobile Macro-F1)

| Seed | HGN-4 Test | HGN-5 Test | HGN-4 Mobile | HGN-5 Mobile | Δ Mobile | HGN-4 Webcam | HGN-5 Webcam | Δ Webcam | HGN-4 XDev | HGN-5 XDev | Δ XDev |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 21 | 0.9901 | 0.9940 | 0.8806 | 0.7788 | `+0.1018` | 0.9170 | 0.8391 | `+0.0779` | 0.8988 | 0.8090 | `+0.0898` |
| 42 | 0.9824 | 0.9806 | 0.8519 | 0.7949 | `+0.0570` | 0.9040 | 0.8854 | `+0.0186` | 0.8779 | 0.8401 | `+0.0378` |
| 63 | 0.9728 | 0.9889 | 0.8367 | 0.8147 | `+0.0220` | 0.8727 | 0.8625 | `+0.0102` | 0.8547 | 0.8386 | `+0.0161` |
| 84 | 0.9848 | 0.9775 | 0.8389 | 0.7784 | `+0.0605` | 0.8952 | 0.8561 | `+0.0391` | 0.8671 | 0.8173 | `+0.0498` |
| 105 | 0.9820 | 0.9955 | 0.7893 | 0.8467 | **`−0.0574`** | 0.8973 | 0.8908 | `+0.0065` | 0.8433 | 0.8687 | **`−0.0254`** |

---

## 3. Does HGN-4 Retain Its Advantage Across Seeds? (Honest Assessment)

- **Partially, not monotonically:**
  - On **Webcam (61-class)**, HGN-4 beats HGN-5 on **5/5 seeds** (`Δ = +0.0305 ± 0.0294`, range `[+0.0065, +0.0779]`).
  - On **Mobile (67-class)** and **External Mean**, HGN-4 beats HGN-5 on **4/5 seeds**, with a positive mean advantage (`Δ Mobile = +0.0368 ± 0.0598`, `Δ XDev = +0.0336 ± 0.0425`), **but seed 105 reverses the ranking** (`Δ Mobile = −0.0574`, `Δ XDev = −0.0254`).
  - On **Laptop Test (67-class)**, HGN-5 holds a slight edge on mean (`0.9873` vs. `0.9824`, `Δ = −0.0049 ± 0.0099`) and on 3/5 seeds.
  - Because the SD of the paired difference on Mobile (`0.0598`) and External Mean (`0.0425`) is large relative to the mean difference (`n = 5` seeds), the evidence supports a **tentative / hypothesis-generating advantage** for removing hand-presence flags (HGN-4) under cross-device shift, **not** a conclusive universal superiority claim.
- **Deployment selection policy:** This report **does not** automatically select HGN-4 or the highest external-testing seed (`mats_hgn4` seed 21: `0.8988`) as the final deployment model. Final model selection must wait for formal paired statistical testing and deployment criteria review (Phase 5).
