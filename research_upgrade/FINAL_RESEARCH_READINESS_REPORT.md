# Final Research Readiness Report — Sign2Voice-PK

> **Assessment Principle**: This report classifies every major research claim strictly by what was **directly executed and verified** in Phases 0–7. It does **not** declare the work automatically journal-ready where experiments or external validations remain incomplete.

---

## 1. Explicit Classification of Major Research Claims

### A. Verified
1. **Complete 7,097-clip dataset accounting & OOV reconciliation**: All 7,097 clips are reconciled with mutually exclusive statuses (`6,735` kept for `v3` evaluation/training + `362` excluded, resolving the 106-clip external discrepancy).
2. **Leakage-free `v3` take-block group split (`guard_takes=1`)**: `0` recording-group overlap, `0` exact duplicate overlap, and `0.00%` (`0` cases) adjacent-take nearest-neighbour rate (`|dt| <= 1`) vs `1.60%` in `v2.0` and `10.14%` in random stratified splitting.
3. **HGN representation accounts for the primary cross-device gain**: Under identical `matched` `v3` training conditions, adding `HGN-5` to `TemporalCNN` (`hgn_tcnn_matched` vs `raw_tcnn_matched`) raises Phone Macro-F1 from `0.5254` to `0.7994` (`+27.40` pp) and Cross-Device Macro-F1 from `0.6818` to `0.8265` (`+14.47` pp).
4. **MATS-Net architecture adds a statistically significant Webcam gain over `HGN-5 + TemporalCNN`**: On `webcam_data`, `HGN-5_MATSNet_v3` (`0.8854`) outperforms `HGN_TCNN_v3` (`0.8537`) by `+0.0317` (`95% CI [0.0107, 0.0529]`, 10,000-rep cluster bootstrap `p = 0.0060`).
5. **Exact translation/scale invariance & missing-frame robustness (synthetic)**: `HGN-5_MATSNet_v3` and `HGN_TCNN_v3` are `100%` invariant to synthetic translation (`0.05–0.30`) and scale (`0.70–1.60`) and retain `0.9577` / `0.9456` Macro-F1 at `50%` missing frames (vs `0.5421` for `Raw_TCNN_v3`).
6. **Validation-fitted temperature scaling improves calibration without altering accuracy**: ECE drops `0.0790 -> 0.0134` (`test`), `0.1203 -> 0.0599` (`mobile`), and `0.1203 -> 0.0214` (`webcam`) for `v3 HGN-5_MATSNet` (`T=0.6937`).
7. **Controlled single-session CPU latency**: `v3_HGN-5_MATSNet` model-only median is `3.9233 ms` (`p95 = 4.2565 ms`), `v3_HGN_TCNN` is `0.8670 ms`, and `ModelPredictor` pre-extracted pipeline is `3.2393 ms` median (`no_explain`).

### B. Supported but Limited
1. **MATS-Net vs `HGN-5 + TemporalCNN` on `mobile_data`**: On `mobile_data`, `HGN-5_MATSNet_v3` (`0.7949`) and `HGN_TCNN_v3` (`0.7994`) are statistically indistinguishable (`diff = -0.0045`, `p = 0.6354`), indicating that `HGN-5` rather than the MATS-Net backbone drives the `mobile_data` improvement.
2. **Impact of disabling horizontal mirroring (`mirror_prob=0.0`) + guard-band purge**: `v3 HGN-5_MATSNet` (`0.8401` cross-device Macro-F1) scores lower than `v2.0 MATS-Net` (`0.9075`), showing that `v2.0` benefited from `mirror_prob=0.5` (which helps on mirrored external cameras despite violating `left_hand` semantics).
3. **Deployment validation**: `ModelPredictor` is runtime-verified on `samples/`, but `web/app.py` live HTTP testing was blocked by missing `flask` in the active Python environment and missing local `hand_landmarker.task`.

### C. Not Yet Established
1. **Individual feature contributions across `HGN-0`..`HGN-4`**: `HGN-0` through `HGN-4` are implemented and unit-tested (`tests/test_phase3_v3.py`) but not yet trained on CPU; therefore, the individual shares of wrist-centring vs palm scaling vs trajectory vs velocity within HGN are not yet empirically separated.
2. **Decoupled architectural & `E1`/`E2`/`E3` ablations**: `No_MSR_Blocks`, `Plain_Conv`, `No_Transformer`, `Mean_Pool`, `E1_No_Aug`, `E2_No_LS`, and `E3_No_Aug_No_LS` are implemented and unit-tested but not yet trained on CPU.
3. **Multi-seed variance (`[21, 63, 84, 105]`) & 5-fold `StratifiedGroupKFold` training**: Only seed `42` was trained from scratch; fold-level training and 4 additional seeds await GPU batch execution (`src/multiseed_cv_v3.py`).
4. **Matched-policy comparison of `BiLSTM`, `BiGRU`, `Transformer`, `MotionTransformerAdapted`, and `SkeletonGCNAdapted`**: Implemented and unit-tested (`tests/test_phase4_v3.py`), not yet trained on CPU.

### D. Requires External Validation
1. **Signer-independent recognition**: Dataset metadata contains no signer IDs; `v3` prevents adjacent-take leakage within `laptop_data`, not shared-signer correlation.
2. **Device provenance & `mobile_data` label noise audit**: `32/32` `toothpaste -> toothbrush` errors on `mobile_data` (vs `20/20` correct on `webcam_data`) require raw-video/publisher inspection.
3. **End-to-end live camera-to-speech latency & user study**: Requires running `web/app.py` with `Flask` installed and measuring real browser MediaPipe + network + Web Speech API latency.

---

## 2. Honest Readiness Verdict
The repository now has a **scientifically defensible, reproducible, and leakage-audited experimental framework (`v3.0`)** with all `v2.0` baselines preserved. However, **it is not yet ready for final journal submission** until the pending GPU batch runs (`HGN-0`..`HGN-4`, decoupled architectural ablations `No_MSR_Blocks`..`E3`, adapted modern baselines, and 5-seed training) are executed and their outputs merged into Tables VI–VIII.
