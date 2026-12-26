# Phase 2 — Augmentation Validity & HGN Mathematical Report

> **Version**: `3.0-phase2` (`configs/config_v3.yaml`, `src/augmentation_v3.py`, `tests/test_phase2_v3.py`)  
> **Legacy Preservation**: `src/proposed_model.py`, `src/train_proposed.py`, `saved_models/proposed/best_model.pt`, and `configs/config.yaml` remain completely untouched.

---

## 1. Horizontal Mirroring Audit

### Findings in `v2.0` (`src/train_proposed.py:51-53`)
- `LandmarkAugmenter` applies `x -> 1.0 - x` and swaps hand slots (`h[:, ::-1]`) with `mirror_prob = 0.5` unconditionally across all 67 classes.
- **Semantic violation**: The 67-class vocabulary contains handedness-specific class `left_hand` (class 44) as well as asymmetric signs. Flipping `x` and swapping hand slots converts a left-hand sign into a right-hand sign while retaining the `left_hand` label.

### Policy Changes in `v3.0` (`configs/config_v3.yaml`, `src/augmentation_v3.py`)
1. **Mirroring disabled by default**: `augmentation_v3.mirror_prob: 0.0`.
2. **Class-specific gating**: `LandmarkAugmenterV3._can_mirror(class_name)` enforces:
   - `mirror_excluded_classes` (includes `left_hand` by default), which are never mirrored even if `mirror_prob > 0`.
   - Optional `mirror_allowed_classes` whitelist so mirroring can only be enabled for explicitly verified symmetric signs.

---

## 2. Temporal & Geometric Augmentation Audit

| Augmentation | `v2.0` Behaviour | `v3.0` (`LandmarkAugmenterV3`) |
|---|---|---|
| **Rotation / Scale / Translation** | 2D rotation around mean present `(x,y)`, isotropic scale `s` applied to `(x,y,z)`, 2D shift, masked by `present`. | Same consistent affine transform across all landmarks (preserves anatomical bone-length ratios), masked strictly to `present`. |
| **Coordinate Jitter** | Gaussian noise `std=0.003` multiplied by `present`. | Same, masked strictly so absent hands stay exact `0.0`. |
| **Temporal Cropping** | `a0 in [0, 0.12]`, `a1 in [0.88, 1.0]`, chronological `np.linspace`. **Bug**: `both` checked `abs(out).sum(1) > 0` across all 126 dims jointly, interpolating an absent hand with `0.0` if the other hand was present. | Checks `both = present[lo] & present[hi]` **per hand (`[T, 2]`)**, snapping to nearest frame at hand-appearance/disappearance boundaries so absent hands never blend with `0.0`. |
| **Frame Dropping** | Not supported. | Optional `frame_drop_prob` (default `0.0`) preserving endpoints (`0`, `T-1`), chronological order, and per-hand presence masking. |
| **Temporal Masking** | Zeroes `8` consecutive frames with `p=0.3`. | Zeroes `time_mask_frames` and updates `present` mask to `False`. |
| **Hand Disappearance** | Not supported. | Optional `hand_drop_prob` (default `0.0`) for robustness testing when one of two hands drops out. |

---

## 3. HGN Mathematical Verification (126-D → 266-D Preserved)

`HandGeometryNormalisation` (`src/proposed_model.py:35-68`) is preserved without modification so all `v2.0` checkpoints remain 100% compatible.

### Exact Mathematical Formulation
Given standardised input $x \in \mathbb{R}^{B \times T \times 126}$:
1. **Un-standardisation**: $r = x \odot \sigma_{\text{train}} + \mu_{\text{train}}$, reshaped to $H \in \mathbb{R}^{B \times T \times 2 \times 21 \times 3}$.
2. **Presence mask**: $m_{b,t,h} = \mathbb{I}\left(\sum_{k=0}^{20}\sum_{c=0}^{2} |H_{b,t,h,k,c}| > 10^{-4}\right) \in \{0, 1\}$.
3. **Wrist-centred shape**: $S_{b,t,h,k} = H_{b,t,h,k} - H_{b,t,h,0}$ (where index `0` is `WRIST`).
4. **Palm-length scale normalisation**:
   - Instantaneous 2D palm length: $\ell_{b,t,h} = \| S_{b,t,h,9, :2} \|_2$ (index `9` is `MIDDLE_MCP`).
   - Clip-level mean palm size: $\bar{\ell}_{b,h} = \max\left(\frac{\sum_{t=0}^{T-1} \ell_{b,t,h} m_{b,t,h}}{\max(\sum_{t=0}^{T-1} m_{b,t,h}, 1)}, 10^{-3}\right)$.
   - Normalised shape: $\hat{S}_{b,t,h} = \frac{S_{b,t,h}}{\bar{\ell}_{b,h}} \cdot m_{b,t,h} \in \mathbb{R}^{63}$.
5. **Wrist trajectory**:
   - Clip-level mean wrist: $\bar{w}_{b,h} = \frac{\sum_{t=0}^{T-1} H_{b,t,h,0} m_{b,t,h}}{\max(\sum_{t=0}^{T-1} m_{b,t,h}, 1)}$.
   - Normalised trajectory: $\hat{W}_{b,t,h} = \frac{H_{b,t,h,0} - \bar{w}_{b,h}}{\bar{\ell}_{b,h}} \cdot m_{b,t,h} \in \mathbb{R}^{3}$.
6. **Temporal velocity**:
   - For $t \ge 1$, $V_{b,t,h} = ([\hat{S}_{b,t,h}, \hat{W}_{b,t,h}] - [\hat{S}_{b,t-1,h}, \hat{W}_{b,t-1,h}]) \cdot (m_{b,t,h} m_{b,t-1,h}) \in \mathbb{R}^{66}$; $V_{b,0,h} = 0$.
7. **Output layout (`266 = 2 x 133`)**:
   - Per hand (`133` dims): `[shape(63), trajectory(3), vel_shape(63), vel_trajectory(3), presence(1)]`.
   - Numerical stability: `clamp(min=1e-3)` on $\bar{\ell}_{b,h}$ prevents division-by-zero even if all 21 landmarks collapse to a single point (verified in `test_hgn_numerical_stability_near_zero_palm_scale`).

---

## 4. Streaming & Causality Implications

- **Not truly causal streaming**: Because $\bar{\ell}_{b,h}$ (`hand_size`) and $\bar{w}_{b,h}$ (`centre`) are averaged across `dim=1` (all $T=60$ frames), computing frame $t$'s HGN features depends on **future frames** $t+1, \dots, T-1$.
- **Classification**:
  - **Offline clip-based inference**: Exact match to training (`src/inference.py`, `src/metrics.py`).
  - **Buffered near-real-time inference**: Valid when buffering a discrete window (e.g., `1.5–4.0 s` in `web/app.py`) and running HGN on the full resampled 60-frame buffer.
  - **Truly causal frame-by-frame streaming**: **Not supported** by the current HGN without replacing clip-level $\bar{\ell}, \bar{w}$ with causal/running statistics (which would break checkpoint compatibility with `v2.0`).
