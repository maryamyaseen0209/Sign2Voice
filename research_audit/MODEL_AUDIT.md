# Model Audit — Sign2Voice-PK

> **Audit Scope**: Inspection of `src/baselines/{__init__,temporal_cnn,bilstm,bigru,transformer,train_baselines}.py`, `src/proposed_model.py`, `src/train_proposed.py`, and `src/ablation_study.py`.

---

## 1. Input Representation & Architecture Comparison — VERIFIED

All 4 Lab 3 baselines and MATS-Net accept the same standardized tensor `[B, 60, 126]` (`float32`, standardized using `scaler.pkl`):

| Model | Input Transform Inside `forward()` | Temporal Backbone | Pooling | Params |
|---|---|---|---|---:|
| `TemporalCNN` (`src/baselines/temporal_cnn.py`) | None (uses raw standardized 126) | 2x `Conv1d` (k=3, k=5) + BN + ReLU + Dropout(0.2) | Global mean over time | 139,715 |
| `BiLSTM` (`src/baselines/bilstm.py`) | `Linear(126, 128)` | 2-layer BiLSTM (hidden=128, dir=2, dropout=0.2) | Mean over time | 692,931 |
| `BiGRU` (`src/baselines/bigru.py`) | `Linear(126, 128)` | 2-layer BiGRU (hidden=128, dir=2, dropout=0.2) | Mean over time | 528,067 |
| `TransformerEncoderClassifier` (`src/baselines/transformer.py`) | `Linear(126, 128)` + learned pos emb | 2-layer `TransformerEncoder` (4 heads, FFN=512, post-norm) | Mean over time | 429,123 |
| `MATSNet` (`src/proposed_model.py`) | `HandGeometryNormalisation` (126 -> 266) | 1x1 Conv stem + 2x `MultiScaleResidualBlock` (d=1,2,4, SE, skip) + 1-layer `TransformerEncoderLayer` (4 heads, FFN=256, `norm_first=True`, GELU) | `AttentionPooling` | 398,820 |

### Key Finding on Input Compatibility
- Baselines operate directly on **camera-space standardized coordinates** `[B, 60, 126]`.
- `MATSNet` un-standardizes `x` inside `HandGeometryNormalisation` (`raw = x * self.scale + self.mean`) and computes **266 engineered features**:
  - `63` wrist-centred, clip-mean-palm-size-normalised shape coordinates per hand (`126`)
  - `3` wrist trajectory coordinates relative to clip-mean wrist in hand units per hand (`6`)
  - `66` first-order temporal velocity features (`feats[t] - feats[t-1]`, masked when either frame lacks the hand) per hand (`132`)
  - `1` binary hand presence flag per hand (`2`)
- **Implication**: Comparing `MATSNet` against baselines compares *both* the `HGN` feature engineering (normalisation + velocity + presence) and the neural architecture + training enhancements simultaneously.

---

## 2. Hand-Geometry Normalisation (HGN) Design Details — VERIFIED

- **Non-causal clip-level statistics (`src/proposed_model.py:55-59`)**: `hand_size` and `centre` are averaged across all `T=60` frames of the clip. This is valid for offline fixed-window clip classification, but means streaming/real-time inference cannot be computed frame-by-frame without a full window.
- **Palm-length scale (`MIDDLE_MCP = 9`, `WRIST = 0`)**: `size = shape[..., MIDDLE_MCP, :2].norm(dim=-1)` uses only 2D `(x, y)` distance, ignoring `z` depth foreshortening/tilt.
- **Zero-hand threshold (`> 1e-4`)**: `present = (hands.abs().sum(dim=(-1, -2)) > 1e-4).float()` relies on `raw = x * scale + mean` recovering near-zero values for absent hands.

---

## 3. Training Protocol Comparability — VERIFIED

Baselines (`src/baselines/train_baselines.py`) and MATS-Net (`src/train_proposed.py`) do **not** share identical training conditions (`configs/config.yaml`):

| Setting | Lab 3 Baselines | Lab 4 MATS-Net |
|---|---|---|
| `max_epochs` | `50` | `80` |
| `early_stopping_patience` | `8` | `12` |
| Augmentation | None | `LandmarkAugmenter` (rotation, scale, translate, mirror, time_crop, jitter, time_mask) |
| Loss | `CrossEntropyLoss()` | `CrossEntropyLoss(label_smoothing=0.1)` |
| Calibration | None (`T = 1.0`) | Post-hoc temperature scaling on validation set (`T in [0.5, 2.0]`) |
| Best-checkpoint rule | `val_macro_f1 > best_f1` | `val_macro_f1 > best_f1 + 1e-9` |

---

## 4. Ablation Study Design Audit (Variants A–E) — VERIFIED

`src/ablation_study.py` claims each variant "changes exactly ONE factor", but **4 of the 4 non-full variants (B, C, D, E) bundle multiple changes**:

| Variant | Claimed Single Factor | Actual Changes in Code (`src/proposed_model.py`, `src/ablation_study.py`) |
|---|---|---|
| **A (`full`)** | Full MATS-Net | Baseline reference (`T=0.5828`). |
| **B (`no_geometry`)** | w/o Hand-Geometry Normalisation | Removes **all** of HGN: wrist-centering, scale normalisation, wrist trajectory, temporal velocity stream (`66x2` features), AND hand presence flags (`1x2`). |
| **C (`no_multiscale`)** | w/o Multi-Scale Residual SE blocks | Replaces `MultiScaleResidualBlock` with `PlainConvBlock`, removing **three** mechanisms at once: (1) dilated branches `d=(1,2,4)`, (2) `SqueezeExcitation`, and (3) residual skip connection (`y + x`). |
| **D (`no_attention`)** | w/o Temporal Attention + attention pooling | Removes **both** `TransformerEncoderLayer` (with positional embeddings) AND `AttentionPooling` (replaced by `h.mean(dim=1)`). |
| **E (`no_training_enh`)** | w/o Augmentation + Label Smoothing | Removes **both** `LandmarkAugmenter` (`augment=False`) AND `label_smoothing=0.0` simultaneously. |

---

## 5. Priority-Ranked Model Defects & Recommendations

1. **[High]** Decompose Ablation B into separate sub-ablations: (a) raw coords + velocity (no normalisation), (b) normalised coords without velocity, and (c) full HGN, to isolate normalisation vs. motion features.
2. **[High]** Decompose Ablation E into `no_augmentation` (with `label_smoothing=0.1`) and `no_label_smoothing` (with augmentation) to isolate each training enhancement.
3. **[Medium]** Decompose Ablation C (separate multi-scale dilations, SE, and residual skip) and Ablation D (separate Transformer encoder vs. attention pooling).
4. **[Medium]** Train a fair baseline comparison (e.g., `TransformerEncoderClassifier` with the same `80` epochs, augmentation, and label smoothing, or baselines with HGN) to separate architectural gains from HGN + augmentation gains.
5. **[Low]** Unify best-checkpoint tie-breaking (`> best_f1 + 1e-9` vs `> best_f1`) and consider 3D palm norm `(x, y, z)` or bone-length normalisation if camera pitch varies.
