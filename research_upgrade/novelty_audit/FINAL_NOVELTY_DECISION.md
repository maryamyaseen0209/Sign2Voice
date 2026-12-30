# Final Novelty Decision & Submission Gate — Sign2Voice-PK / MATS-Net

---

## 1. Submission Decision Gate (Criteria A–H)

| Gate | Question | Status | Evidence / Gap |
|---|---|---|---|
| **A** | Is the proposed research question distinct from the closest existing studies? | **Partial / Yes (as empirical study)** | Individual blocks overlap with Hugar & Badiger (2026) and Zhang & Notni (2025), but isolating HGN vs. architecture on 67-class dynamic PSL across recording setups is distinct. |
| **B** | Is HGN's contribution independently demonstrated? | **Partially** | `HGN-5` vs `Raw_TCNN_v3` proves HGN-5 adds `+14.47` pp (`+27.40` pp on phone), but `HGN-0`..`HGN-4` are not yet run on CPU. |
| **C** | Does MATS-Net provide a measurable benefit compared with `HGN + Temporal CNN`? | **Mixed (Device-Dependent)** | Statistically significant `+3.17` pp on `webcam` (`p=0.0060`), indistinguishable on `mobile` (`-0.45` pp, `p=0.6354`), and `4.5×` slower on CPU (`3.92 ms` vs `0.87 ms`). |
| **D** | Are comparisons with motion-aware Transformer and graph-based models sufficiently fair? | **Not yet** | `MotionTransformerAdapted` and `SkeletonGCNAdapted` are implemented and unit-tested (`tests/test_phase4_v3.py`), but not yet trained. |
| **E** | Are all major results reproducible? | **Yes (for executed runs)** | Pinned dataset revision, `v3` preprocessors, SHA-256 hashes, `45` Phase 1–6 tests + `16` pipeline tests passing. |
| **F** | Are recording-setup and signer-generalisation claims correctly separated? | **Yes** | Explicitly separated in `DATASET_INTEGRITY_REPORT.md` and `FINAL_RESEARCH_READINESS_REPORT.md`. |
| **G** | Are the novelty claims proportional to the evidence? | **Yes (under revised positioning)** | Provided the manuscript drops algorithmic-invention claims and adopts `RECOMMENDED_RESEARCH_POSITIONING.md`. |
| **H** | Are the limitations honestly acknowledged? | **Yes** | All 12 limitations documented in `LIMITATIONS_AND_FUTURE_WORK.md`. |

---

## 2. Evidence-Based Overall Status

> **Status: `Defensible with additional experiments`**

The work is **not** "substantially overlapping prior work" if positioned as an empirical representation-vs-architecture and cross-recording-setup study on 67-class dynamic PSL, **but it is not yet ready for journal submission** until the pending GPU batch experiments below are executed.

---

## 3. Explicit Five-Point Summary

1. **What is already known**:
   - Wrist-centred + palm-scale normalisation, frame-to-frame velocity, multi-scale dilated TCNs, Squeeze-and-Excitation, lightweight motion-aware Transformers (Hugar & Badiger, 2026), 3D MediaPipe geometric features (Zhang & Notni, 2025), and attention/occlusion XAI are all established in 2022–2026 SLR literature.
2. **What our project actually contributes**:
   - A leakage-audited (`0%` adjacent-take NN rate) `v3` benchmark and 61-class common-vocabulary protocol on `DynamicWordLevelPakistanSignLanguageDataset`.
   - Controlled empirical proof that **Hand-Geometry Normalisation (`HGN-5`)** drives the bulk of cross-recording-setup generalisation (`+27.40` pp phone F1 on `TemporalCNN`), while `MATS-Net` adds a statistically significant `+3.17` pp gain on `webcam_data` (`p=0.0060`) at `3.92 ms` CPU latency, alongside validation-fitted calibration and synthetic robustness profiling (including identifying HGN's `WRIST`/`MIDDLE_MCP` anchor vulnerability).
3. **Which claims should be removed**:
   - Remove any claim of inventing HGN, MSR-SE, or attention pooling; remove "signer-independent", "state-of-the-art", "first-ever", "solves cross-device generalisation", and "true streaming".
4. **Which experiments are still necessary before submission**:
   - `python -m src.ablation_v3 --suite all --skip-existing` (`HGN-0`..`HGN-4`, `No_MSR_Blocks`, `Plain_Conv`, `No_Transformer`, `Mean_Pool`, `E1`, `E2`, `E3`).
   - `python -m src.compare_baselines_v3` (`MotionTransformerAdapted`, `SkeletonGCNAdapted`, `hgn_transformer_matched`, `raw_transformer_matched`, `raw_bilstm_matched`, `raw_bigru_matched`).
   - `python -m src.multiseed_cv_v3` (seeds `21, 42, 63, 84, 105`).
5. **Whether the work is sufficiently differentiated for journal submission**:
   - **Yes, conditionally** — once the 3 pending GPU experiment suites above are completed and integrated into Tables VI–VIII, and the manuscript adopts the revised empirical-evaluation positioning.
