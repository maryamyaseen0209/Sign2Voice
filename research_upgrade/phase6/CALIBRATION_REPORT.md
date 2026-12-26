# Phase 6 — Model Calibration Report

> **Source**: `src/benchmark_phase6_v3.py`, `research_upgrade/phase6/calibration_results_v3.csv`, `research_upgrade/phase6/figures/reliability_diagrams.png`.  
> **Protocol**: Temperature $T \in [0.5, 2.0]$ is fitted **exclusively on the validation split** (minimising validation NLL); test and external labels are never used for temperature selection. Temperature scaling rescales logits ($z / T$) and **never changes argmax accuracy or Macro-F1**.

---

## 1. Calibration Results (Uncalibrated $T=1.0$ vs. Validation-Fitted $T$)

| Model | Eval Set | Calibrated | $T$ | Accuracy | Macro-F1 | NLL (Log-Loss) | ECE | Brier Score |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `v2_MATS-Net` | `test` | False | 1.0000 | 1.0000 | 1.0000 | 0.0894 | 0.0846 | 0.0089 |
| `v2_MATS-Net` | `test` | True | 0.5828 | 1.0000 | 1.0000 | **0.0018** | **0.0018** | **0.0001** |
| `v2_MATS-Net` | `mobile` | False | 1.0000 | 0.8904 | 0.8913 | 0.6481 | 0.1260 | 0.1952 |
| `v2_MATS-Net` | `mobile` | True | 0.5828 | 0.8904 | 0.8913 | **0.6422** | **0.0557** | **0.1762** |
| `v2_MATS-Net` | `webcam` | False | 1.0000 | 0.9278 | 0.9237 | 0.3695 | 0.1172 | 0.1104 |
| `v2_MATS-Net` | `webcam` | True | 0.5828 | 0.9278 | 0.9237 | **0.2723** | **0.0366** | **0.1043** |
| `v3_HGN-5_MATSNet` | `test` | False | 1.0000 | 0.9860 | 0.9806 | 0.1386 | 0.0790 | 0.0284 |
| `v3_HGN-5_MATSNet` | `test` | True | 0.6937 | 0.9860 | 0.9806 | **0.0731** | **0.0134** | **0.0217** |
| `v3_HGN-5_MATSNet` | `mobile` | False | 1.0000 | 0.8019 | 0.7949 | 0.9768 | 0.1203 | 0.3185 |
| `v3_HGN-5_MATSNet` | `mobile` | True | 0.6937 | 0.8019 | 0.7949 | **0.9579** | **0.0599** | **0.3015** |
| `v3_HGN-5_MATSNet` | `webcam` | False | 1.0000 | 0.9024 | 0.8854 | 0.5576 | 0.1203 | 0.1673 |
| `v3_HGN-5_MATSNet` | `webcam` | True | 0.6937 | 0.9024 | 0.8854 | **0.4948** | **0.0214** | **0.1485** |
| `v3_HGN_TCNN` | `test` | False | 1.0000 | 0.9940 | 0.9914 | 0.2595 | 0.1972 | 0.0780 |
| `v3_HGN_TCNN` | `test` | True | 0.5000 | 0.9940 | 0.9914 | **0.0299** | **0.0173** | **0.0104** |
| `v3_HGN_TCNN` | `mobile` | False | 1.0000 | 0.8202 | 0.7994 | 0.9988 | 0.1821 | 0.3362 |
| `v3_HGN_TCNN` | `mobile` | True | 0.5000 | 0.8202 | 0.7994 | 1.1132 | **0.0604** | **0.2835** |
| `v3_HGN_TCNN` | `webcam` | False | 1.0000 | 0.8786 | 0.8537 | 0.7479 | 0.1830 | 0.2497 |
| `v3_HGN_TCNN` | `webcam` | True | 0.5000 | 0.8786 | 0.8537 | **0.7398** | **0.0501** | **0.2037** |

- **Key observation**: Label smoothing (`0.1`) makes uncalibrated models slightly under-confident ($T < 1.0$ sharpens logits). Validation-fitted temperature scaling consistently reduces ECE and Brier score across same-device and cross-device sets without altering accuracy or Macro-F1. (For `v3_HGN_TCNN` on `mobile`, NLL slightly increased `0.9988 -> 1.1132` due to out-of-distribution over-confident errors when $T=0.5$ hit the grid lower bound, even as ECE improved `0.1821 -> 0.0604`).
