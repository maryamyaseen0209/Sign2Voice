# Failure Analysis Report — Sign2Voice-PK Journal Upgrade (Phase 7 · Part A)

**Scope:** Multi-seed class-level failure analysis across all 30 verified core runs (`6` models × `5` seeds: `21, 42, 63, 84, 105`), plus inspection of existing synthetic perturbation experiments (`research_upgrade/phase5/robustness_results.csv`).  
**Outputs:** [`PERSISTENT_FAILURE_CLASSES.csv`](file:///d:/University%20work/7th%20semester/ANN%20and%20DL/ANN%20project%20final/Sign2Voice_Final/PERSISTENT_FAILURE_CLASSES.csv), `journal_upgrade/phase7/per_class_5seed_all_models.csv`, `journal_upgrade/phase7/top_confusions_mobile_5seed.csv`, and summed 5-seed confusion matrices under `journal_upgrade/phase7/confusion_matrices/`.

---

## 1. Persistent Zero- / Near-Zero-Recall Classes on Mobile-67

Nine classes were flagged across the 67-class Mobile subset (`absolutely`, `all`, `generator`, `hello`, `mobile_phone`, `thankyou`, `toothbrush`, `toothpaste`, `where`). The four focus classes requested in Phase 7 show persistent failure across all 5 seeds:

| Class | Mobile Support | Model | Mobile Mean Recall | Mobile Mean F1 | Zero-Recall Seeds | Webcam Mean F1 | Mobile Hand Det. Rate | Top Mobile Confusion (5-seed sum) |
|---|---:|---|---:|---:|---:|---:|---:|---|
| **`mobile_phone`** | 32 | `hgn_tcnn` | **0.0000** | **0.0000** | **5 / 5** | **0.0000** | 0.6443 | `left_hand` (55/5s) |
| **`mobile_phone`** | 32 | `mats_hgn4` | **0.0000** | **0.0000** | **5 / 5** | **0.0000** | 0.6443 | `aircrash` (84/5s) |
| **`mobile_phone`** | 32 | `mats_hgn5` | **0.0000** | **0.0000** | **5 / 5** | **0.0000** | 0.6443 | `aircrash` (105/5s) |
| **`toothbrush`** | 31 | `hgn_tcnn` | **0.0000** | **0.0000** | **5 / 5** | **0.9522** | 0.7725 | `nailcutter` (147/5s) |
| **`toothbrush`** | 31 | `mats_hgn4` | **0.0000** | **0.0000** | **5 / 5** | **0.9133** | 0.7725 | `toothpaste` (114/5s) |
| **`toothbrush`** | 31 | `mats_hgn5` | **0.0000** | **0.0000** | **5 / 5** | **0.9735** | 0.7725 | `toothpaste` (90/5s) |
| **`toothpaste`** | 32 | `hgn_tcnn` | **0.0000** | **0.0000** | **5 / 5** | **0.0000** | **0.4072** | `toothbrush` (160/5s) |
| **`toothpaste`** | 32 | `mats_hgn4` | **0.0000** | **0.0000** | **5 / 5** | 0.5971 | **0.4072** | `toothbrush` (140/5s) |
| **`toothpaste`** | 32 | `mats_hgn5` | **0.0000** | **0.0000** | **5 / 5** | 0.3419 | **0.4072** | `toothbrush` (160/5s) |
| **`generator`** | 31 | `hgn_tcnn` | 0.0968 | 0.1171 | 1 / 5 | **0.0000** | 0.7116 | `donttouch` (109/5s) |
| **`generator`** | 31 | `mats_hgn4` | 0.0387 | 0.0591 | 2 / 5 | **0.0000** | 0.7116 | `donttouch` (106/5s) |
| **`generator`** | 31 | `mats_hgn5` | 0.0774 | 0.1027 | 1 / 5 | **0.0000** | 0.7116 | `donttouch` (102/5s) |

---

## 2. Landmark Availability (Observable Evidence)

- **Overall Mobile zero-hand frame fraction:** `0.1832` (18.32% of frames have all-zero hand landmarks).
- **Focus classes:**
  - `mobile_phone`: `zero_hand_frame_frac = 0.1198`, `mean_hand_det_rate = 0.6443`
  - `toothbrush`: `zero_hand_frame_frac = 0.2038`, `mean_hand_det_rate = 0.7725`
  - `toothpaste`: `zero_hand_frame_frac = 0.1724`, **`mean_hand_det_rate = 0.4072`** (lowest of the four!)
  - `generator`: `zero_hand_frame_frac = 0.1796`, `mean_hand_det_rate = 0.7116`

---

## 3. Observable Evidence vs. Possible Explanations (No Unverified Claims)

| Observation (Directly Measured) | Plausible Explanation (Hypothesis — NOT Verified) |
|---|---|
| `mobile_phone` has `0.00` recall on **both** Mobile and Webcam across all 3 models, despite lower-than-average missing-hand frames (`0.1198` vs. `0.1832`). | Suggests systematic cross-session execution shift, viewpoint difference, or possible convention/labeling discrepancy rather than missing landmarks alone. **Not verified as a label error; no labels modified.** |
| `toothbrush` achieves `0.91–0.97` F1 on Webcam yet `0.00` F1 on Mobile; `toothpaste` is predicted as `toothbrush` on 140–160/160 clip-seed evaluations on Mobile. | Visually similar two-hand/brush-motion gestures combined with lower `hand_detection_rate` (`0.4072`) for `toothpaste` on Mobile may collapse fine finger-shape distinction. **Possible label swap or signing-variant hypothesis remains unverified without raw video inspection.** |
| `generator` is persistently confused with `donttouch` (102–109/5s) on Mobile and achieves `0.00` F1 on Webcam. | Shared hand configuration or wrist-trajectory ambiguity across camera viewpoints may dominate. |

---

## 4. Existing Synthetic Perturbation & Landmark-Masking Findings

From `research_upgrade/phase5/robustness_results.csv` (single-seed laptop-test stress tests, **not** re-run in Phase 7):

| Perturbation (Level) | `Raw_TCNN_v3` Macro-F1 | `HGN_TCNN_v3` Macro-F1 | `HGN-5_MATSNet_v3` Macro-F1 |
|---|---:|---:|---:|
| Clean (`0.0`) | 0.9931 | 0.9914 | 0.9806 |
| Translation (`0.3`) | 0.8926 | **0.9914** (invariant) | **0.9806** (invariant) |
| Scale (`0.7` / `1.6`) | 0.9698 / 0.9748 | **0.9914 / 0.9914** (invariant) | **0.9806 / 0.9806** (invariant) |
| Missing frames (`0.5`) | 0.5421 | **0.9456** | **0.9577** |
| Coord noise (`0.03`) | 0.9867 | **0.9970** | **0.7914** (drop) |
| **Landmark mask (`2 / 5 / 10` joints)** | **0.6114 / 0.3442 / 0.1055** | **0.1534 / 0.0813 / 0.0220** | **0.1200 / 0.0562 / 0.0158** |

**Critical reliability limitation:** While HGN-5 provides exact invariance to global translation/scale and strong resilience to whole-frame dropouts, **joint-level landmark masking causes severe collapse** relative to Raw TCNN. A plausible (unproven) mechanism is that masking anchor/wrist/MCP landmarks corrupts the shared HGN normalization origin or palm-scale denominator, propagating error to all normalized coordinates.
