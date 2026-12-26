# Phase 3 — HGN Feature Ablation & Architectural Study Report

> **Version**: `3.0-phase3` (`src/proposed_model_v3.py`, `src/ablation_v3.py`, `configs/config_v3.yaml`)  
> **Legacy Preservation**: `src/proposed_model.py`, `src/ablation_study.py`, `saved_models/*`, and `experiments/*` remain untouched.

---

## 1. Controlled Experimental Protocol

All Phase 3 variants use `MATSNetV3` trained **from scratch** on the Phase 1 `v3` split (`2,276` train / `505` validation / `499` test) with `v3` `StandardScaler`, `seed = 42`, `AdamW (lr=1e-3, wd=1e-4)`, `batch_size = 32`, `max_epochs = 80`, `early_stopping_patience = 12` on `val_macro_f1`, `LandmarkAugmenterV3` (`mirror_prob = 0.0`), `label_smoothing = 0.1`, and validation temperature calibration.

---

## 2. Implemented Variants & Execution Status

| Suite | Variant | Status | Key Configuration |
|---|---|---|---|
| **HGN** | `HGN-0` | Implemented & unit-tested; **not yet trained** (CPU budget) | Raw 126-D landmarks |
| **HGN** | `HGN-1` | Implemented & unit-tested; **not yet trained** (CPU budget) | Wrist-centred only (126-D) |
| **HGN** | `HGN-2` | Implemented & unit-tested; **not yet trained** (CPU budget) | Wrist-centred + palm scale (126-D) |
| **HGN** | `HGN-3` | Implemented & unit-tested; **not yet trained** (CPU budget) | HGN-2 + wrist trajectory (132-D) |
| **HGN** | `HGN-4` | Implemented & unit-tested; **not yet trained** (CPU budget) | HGN-3 + temporal velocity (264-D) |
| **HGN** | `HGN-5` | **Executed** (`165.9s`, best epoch 6) | Complete HGN + hand presence (266-D) |
| **Arch** | `Full_MATSNet_v3` | Same architecture as `HGN-5` | Full MATS-Net v3 |
| **Arch** | `No_MSR_Blocks` | Implemented & unit-tested; **not yet trained** (CPU budget) | `conv_block="none"` (removes both MSR blocks) |
| **Arch** | `Plain_Conv` | Implemented & unit-tested; **not yet trained** (CPU budget) | `conv_block="plain_conv"` |
| **Arch** | `No_Transformer` | Implemented & unit-tested; **not yet trained** (CPU budget) | `use_transformer=False` (keeps `AttentionPooling`) |
| **Arch** | `Mean_Pool` | Implemented & unit-tested; **not yet trained** (CPU budget) | `pool_type="mean"` (keeps Transformer) |
| **Arch** | `E1_No_Aug` | Implemented & unit-tested; **not yet trained** (CPU budget) | `augment=False`, `label_smoothing=0.1` |
| **Arch** | `E2_No_LS` | Implemented & unit-tested; **not yet trained** (CPU budget) | `augment=True`, `label_smoothing=0.0` |
| **Arch** | `E3_No_Aug_No_LS` | Implemented & unit-tested; **not yet trained** (CPU budget) | `augment=False`, `label_smoothing=0.0` |
| **Arch** | `No_Temp_Cal` | **Executed** (post-hoc `T=1.0` on `HGN-5`) | Uncalibrated `HGN-5` |

> **Compute Note**: On this CPU-only machine (`torch==2.15.0+cpu`), training `HGN-5` took `165.9s` (`~3.4 min` total with evaluation). Running all 13 remaining training runs sequentially on CPU would require `~40–45 min`. Run the full suite on GPU or overnight via:
> ```bash
> python -m src.ablation_v3 --suite all --skip-existing
> ```

---

## 3. Executed Results (`HGN-5` vs. `No_Temp_Cal` vs. `v2.0` MATS-Net)

| Model / Variant | Params (M) | Train Time (s) | Temp `T` | Test Acc | Test Macro-F1 | Test Log-Loss | Test ECE | Phone Macro-F1 | Webcam Macro-F1 | Cross-Device Macro-F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `MATS-Net (v2.0)` *(reference)* | 0.3988 | 260.4 *(GPU)* | 0.5828 | 1.0000 | 1.0000 | 0.0018 | 0.0018 | 0.8913 | 0.9237 | 0.9075 |
| `HGN-5` (`v3` split, `mirror_prob=0.0`) | 0.3988 | 165.9 *(CPU)* | 0.6937 | **0.9860** | **0.9806** | **0.0731** | **0.0134** | **0.7949** | **0.8854** | **0.8401** |
| `No_Temp_Cal` (`HGN-5`, `T=1.0`) | 0.3988 | — | 1.0000 | 0.9860 | 0.9806 | 0.1386 | 0.0790 | 0.7949 | 0.8854 | 0.8401 |

### Key Observations from Executed Runs
1. **Temperature Calibration Effect**: Removing temperature scaling (`T=1.0` vs `T=0.6937`) leaves `test_macro_f1` (`0.9806`) and `cross_device_macro_f1` (`0.8401`) unchanged, while degrading `test_log_loss` (`0.0731 -> 0.1386`) and `test_ece` (`0.0134 -> 0.0790`).
2. **Impact of `v3` Split + Disabling Mirroring**: Under the stricter `v3` guard-band split (`2,276` train clips) with `mirror_prob=0.0`, `HGN-5` achieves `0.9806` test Macro-F1 and `0.8401` cross-device Macro-F1 (vs `0.9075` in `v2.0`). This indicates that `v2.0`'s `0.9075` cross-device score depended partly on `mirror_prob=0.5` (which may help when external cameras are mirrored, even though it violates `left_hand` semantics) and/or the 67 boundary takes.
3. **Attribution Discipline**: Until `HGN-0` through `HGN-4` are executed, the `v2.0` Ablation B drop (`-0.2409` cross-device Macro-F1) must **not** be attributed solely to palm-scale normalisation, as `v2.0` Ablation B removed wrist-centring, palm scaling, trajectory, temporal velocity (`132` dims), and hand presence (`2` dims) simultaneously.
