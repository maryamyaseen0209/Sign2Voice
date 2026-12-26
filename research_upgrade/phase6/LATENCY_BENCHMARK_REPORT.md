# Phase 6 — Controlled Latency Benchmark Report

> **Version**: `3.0-phase6` (`src/benchmark_phase6_v3.py`, `research_upgrade/phase6/latency_benchmark_v3.csv`)  
> **Hardware & Environment**: `Windows-11-10.0.26300-SP0`, `AMD64 Family 25 Model 80 Stepping 0, AuthenticAMD`, `Python 3.13.17`, `PyTorch 2.15.0+cpu`, `device = cpu` (no CUDA GPU available), `torch.get_num_threads() = 6`, `batch_size = 1`.

---

## 1. Resolution of Existing Latency Discrepancies

Previously, `weights_manifest.json` (`3.92 ms`), `lab4_ablation_table.csv` (`1.6047 ms`), and `lab4_master_comparison.csv` (`2.3971 ms`) reported different CPU latencies because they were measured in separate runs/environments. Under a **single controlled benchmark** (`100` warm-up runs, `1,000` measured runs):

### Model-Only Inference Latency (Pre-Extracted `[1, 60, 126]` Tensor)
| Model | Scope | Mean (ms) | Median (ms) | p95 (ms) | Std (ms) |
|---|---|---:|---:|---:|---:|
| `v2_Temporal CNN` | `model_only` | 0.4002 | 0.4052 | 0.4815 | 0.0476 |
| `v3_Raw_TCNN` | `model_only` | 0.3894 | 0.3883 | 0.4532 | 0.0422 |
| `v3_HGN_TCNN` | `model_only` | 0.8235 | 0.8670 | 0.9866 | — |
| `v2_Transformer Encoder` | `model_only` | 0.9183 | 0.9465 | 1.0532 | — |
| `v2_BiLSTM` | `model_only` | 2.0952 | 2.1631 | 2.4890 | 0.2435 |
| `v3_HGN-5_MATSNet` | `model_only` | 3.7361 | 3.9233 | 4.2565 | — |
| `v2_MATS-Net` | `model_only` | 3.7757 | 3.9341 | 4.3883 | — |
| `v2_BiGRU` | `model_only` | 9.4653 | 9.4924 | 11.0004 | — |

### Pre-Extracted Clip Pipeline Latency (`ModelPredictor` on `samples/`)
| Pipeline Stage | Warmup / Repeats | Mean (ms) | Median (ms) | p95 (ms) |
|---|---|---:|---:|---:|
| `pipeline_no_explain` (`load_raw` + `resample(60)` + `StandardScaler` + `MATSNet`) | 5 / 100 | 3.7116 | 3.2393 | 4.5751 |
| `pipeline_with_xai_occlusion` (includes 42-variant landmark occlusion + PNG plot) | 5 / 20 | 30.7074 | 31.2698 | 33.4977 |

> **Scope Clarification**: `model_only` and `ModelPredictor` timings exclude browser-side MediaPipe `HandLandmarker` extraction (which runs in browser WASM/WebGL per frame) and HTTP round-trip overhead; they must **not** be labelled end-to-end camera-to-speech latency.
