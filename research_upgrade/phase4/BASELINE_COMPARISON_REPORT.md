# Phase 4 — Fair Baselines & Modern Architecture Comparison Report

> **Version**: `3.0-phase4` (`src/modern_baselines_v3.py`, `src/compare_baselines_v3.py`, `tests/test_phase4_v3.py`)  
> **Legacy Preservation**: `src/baselines/*`, `saved_models/*`, and `experiments/*` remain completely untouched.

---

## 1. Experimental Setup & Retained / Adapted Models

All Phase 4 experiments run on the Phase 1 `v3` split (`2,276` train / `505` validation / `499` test) with `v3` `StandardScaler`, `seed = 42`, `AdamW (lr=1e-3, wd=1e-4)`, and `val_macro_f1` early stopping:
- **Retained Baselines**: `TemporalCNN`, `BiLSTM`, `BiGRU`, `TransformerEncoderClassifier`, and `MATSNet`.
- **Adapted Modern Baselines (clearly labelled as adaptations, not exact paper reproductions)**:
  - `MotionTransformerAdapted`: 252-D input (`[x, dx]` first-order temporal differences) + learned positional embeddings + 2-layer pre-norm Transformer encoder + `AttentionPooling`.
  - `SkeletonGCNAdapted`: 2-layer `SpatialGraphConv` using the symmetric normalised 21-node MediaPipe hand-landmark adjacency matrix $D^{-1/2}(A+I)D^{-1/2}$ (`HAND_EDGES` + self-loops) applied per hand, followed by 1D temporal convolutions.
- **Representation vs. Architecture Wrapper**: `HGNWrappedModel` pairs any raw-input baseline with `HandGeometryNormalisationV3` (`HGN-5`, 266-D).

---

## 2. Executed Results: Representation vs. Architecture (`matched` policy)

Under identical `matched` training conditions (`max_epochs=80`, `patience=12`, `LandmarkAugmenterV3` with `mirror_prob=0.0`, `label_smoothing=0.1`, validation temperature calibration):

| Model / Experiment | Rep | Params (M) | Size (MB) | Train (s) | Temp `T` | Test Acc | Test Macro-F1 | Top-5 Acc | Log-Loss | ROC-AUC | PR-AUC | ECE | Phone F1 | Webcam F1 | Cross-Device F1 | Latency (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `raw_tcnn_matched` | Raw-126 | 0.1397 | 0.5677 | 79.3 | 0.5000 | 0.9920 | **0.9931** | 1.0000 | 0.2026 | 1.0000 | 0.9992 | 0.1554 | **0.5254** | **0.8381** | **0.6818** | 0.422 |
| `hgn_tcnn_matched` | HGN-5 | 0.1935 | 0.7845 | 66.1 | 0.5000 | 0.9940 | **0.9914** | 1.0000 | 0.0299 | 1.0000 | 1.0000 | 0.0173 | **0.7994** | **0.8537** | **0.8265** | 0.840 |
| `HGN-5` (`MATSNetV3`) *(Phase 3)* | HGN-5 | 0.3988 | — | 165.9 | 0.6937 | 0.9860 | **0.9806** | — | 0.0731 | — | — | 0.0134 | **0.7949** | **0.8854** | **0.8401** | 3.977 |

### Scientific Conclusion from Executed Runs
- **Representation drives cross-device generalisation**: Swapping `Raw-126` for `HGN-5` inside the exact same 2-layer `TemporalCNN` under the exact same `matched` training policy boosts `Phone Macro-F1` from `0.5254` to `0.7994` (`+27.40` pp) and `Cross-Device Macro-F1` from `0.6818` to `0.8265` (`+14.47` pp).
- **Architecture contribution**: Upgrading from `HGN-5 + TemporalCNN` (`0.8265`) to `HGN-5 + MATS-Net` (`0.8401`) adds `+1.36` pp cross-device Macro-F1 (driven by `Webcam Macro-F1`: `0.8537 -> 0.8854`), at ~`2x` parameter count (`0.1935M -> 0.3988M`) and higher CPU latency (`0.840 -> 3.977 ms`).

---

## 3. Configured Experiments Pending Full CPU/GPU Execution

The following experiments are implemented, unit-tested (`7 passed` in `tests/test_phase4_v3.py`), and ready to execute via `python -m src.compare_baselines_v3`:
- `raw_transformer_matched`, `hgn_transformer_matched`
- `raw_bilstm_matched`, `raw_bigru_matched`
- `motion_transformer_adapted`, `skeleton_gcn_adapted`
- `raw_tcnn_original`, `raw_transformer_original`
