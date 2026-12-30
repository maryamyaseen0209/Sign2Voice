# Limitations and Future Work Strategy — Sign2Voice-PK / MATS-Net

> **Rule**: Separate limitations that can be mitigated using **existing data** from those that genuinely require **new data collection or external validation**. Never use Future Work as a substitute for establishing the core empirical contribution.

---

## 1. Comprehensive Limitations Audit

| Limitation | Category | Addressable with Existing Data? | Honest Assessment & Mitigation |
|---|---|---|---|
| **1. Single public dataset** | Data Scope | **No** (for new datasets); partially via external subsets | Evaluated only on `DynamicWordLevelPakistanSignLanguageDataset`. Future work: benchmark on PakSign (Naz et al., 2025) or WLASL-100. |
| **2. Limited 67-word vocabulary (61 in webcam)** | Data Scope | **Partially** (common-61 analysis done) | Covers 67 dynamic PSL words (vs 20 in Kanwal et al. 2026, 52 in PakSign). Expanding vocabulary requires new data collection. |
| **3. Unavailable signer identities** | Protocol | **No** | Publisher metadata omits signer IDs; cannot be reconstructed post-hoc. |
| **4. No genuine signer-independent evaluation** | Protocol | **No** | `v3` `contiguous_take_block_guard` prevents adjacent-take memorization (`0%` adj NN), **not** shared-signer correlation. Requires new multi-signer LOSO data collection. |
| **5. Uncertain recording-device provenance** | Protocol | **No** | `laptop_data`, `mobile_data`, `webcam_data` labels come from publisher directories without hardware EXIF. Future work: controlled multi-camera capture with device metadata. |
| **6. Possible dataset annotation inconsistencies** | Data Quality | **Partially** (audit done; raw videos needed to relabel) | `lab4_failure_audit.csv` found `32/32` `toothpaste -> toothbrush` errors on `mobile_data` (vs `20/20` correct on `webcam_data`), suggesting possible publisher label noise. |
| **7. Dependence on MediaPipe tracking quality** | Front-end | **Partially** (synthetic noise/missing-frame tests done) | Upstream MediaPipe failures (blur, low light, self-occlusion) propagate directly into landmark inputs. |
| **8. Sensitivity to wrist & palm-scale anchor landmarks** | Representation | **Yes (code-fixable in future v4)** | Phase 5 synthetic `landmark_mask` test proved zeroing `WRIST` (0) or `MIDDLE_MCP` (9) collapses `HGN-5` (`0.9806 -> 0.1200`). Can be mitigated in future versions via multi-anchor bone-length scaling or interpolation, without new data. |
| **9. Lack of facial and upper-body features** | Modality | **No** (hands-only dataset) | Dataset provides `2 x 21 x 3` hand landmarks only; non-manual PSL markers (facial expressions, head/torso pose) are absent. |
| **10. Isolated word recognition only** | Linguistic Scope | **No** | Recognises pre-segmented single-word clips (`60` frames), not continuous co-articulated PSL sentences. |
| **11. Browser speech output limitations** | Application | **Partially** (engineering) | Uses browser `window.speechSynthesis` for English word output; lacks Urdu TTS synthesis and offline neural TTS. |
| **12. Lack of mobile-device deployment benchmarking** | Efficiency | **No** (requires physical Android/iOS hardware) | Latency was benchmarked on Windows 11 AMD64 CPU (`3.92 ms` model-only), not on mobile ARM/NPU hardware or end-to-end browser MediaPipe WASM. |

---

## 2. Action Plan Before Manuscript Submission

### A. Must Complete Now Using Existing Data (Not "Future Work")
1. Execute `python -m src.ablation_v3 --suite all --skip-existing` (`HGN-0`..`HGN-4`, `No_MSR_Blocks`, `Plain_Conv`, `No_Transformer`, `Mean_Pool`, `E1`, `E2`, `E3`).
2. Execute `python -m src.compare_baselines_v3` (remaining `matched` baselines + `MotionTransformerAdapted` + `SkeletonGCNAdapted`).
3. Execute `python -m src.multiseed_cv_v3` (all 5 seeds: `21, 42, 63, 84, 105`).
4. Merge all completed outputs into Phase 7 Tables VI–VIII.

### B. Genuine Future Work (Requires New Data / Hardware)
1. Multi-signer LOSO data collection with explicit signer IDs and verified device/camera metadata.
2. Multimodal PSL (MediaPipe Holistic: hands + face + upper-body pose) and continuous sentence-level CSLR.
3. Robust multi-anchor HGN (tolerant to occluded `WRIST`/`MIDDLE_MCP`) + mobile ARM/WebGPU end-to-end benchmarking + Urdu TTS integration.
