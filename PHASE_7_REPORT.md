# Phase 7 Report — Failure Analysis & Complete Reproducibility

**Date:** 2026-12-29  
**Phase:** Phase 7 only (Part A: Failure Analysis · Part B: Reproducibility & Automated Integrity Tests)  
**Phase 8 started:** No

---

## 1. Summary of Outcomes

- **Part A (Failure Analysis):** All 4 prompt focus classes (`mobile_phone`, `toothbrush`, `toothpaste`, `generator`) exhibit persistent zero or near-zero recall on Mobile-67 across independent seeds (`mobile_phone`, `toothbrush`, and `toothpaste`: `0.0000` recall on **5/5 seeds**). Observable landmark-availability data shows `toothpaste` has a notably low Mobile `hand_detection_rate` (`0.4072`), whereas `mobile_phone` fails on both Mobile and Webcam despite below-average zero-hand frames (`0.1198` vs. `0.1832` overall). Suspected label or convention issues are reported as unverified hypotheses only; **no labels were modified**.
- **Synthetic Robustness Inspection:** Existing `robustness_results.csv` confirms exact HGN-5 invariance to translation/scale and resilience to whole-frame dropout, **alongside a critical negative finding**: severe collapse under joint-level landmark masking (`2/5/10` masked joints: `0.1200 / 0.0562 / 0.0158` for MATS-Net HGN-5 vs. `0.6114 / 0.3442 / 0.1055` for Raw TCNN).
- **Part B (Reproducibility & Integrity Tests):** Built [`ARTIFACT_MANIFEST.csv`](file:///d:/University%20work/7th%20semester/ANN%20and%20DL/ANN%20project%20final/Sign2Voice_Final/ARTIFACT_MANIFEST.csv) (**175** checksummed artifacts), documented pinned dataset revision/hardware/versions/commands in [`REPRODUCIBILITY_GUIDE.md`](file:///d:/University%20work/7th%20semester/ANN%20and%20DL/ANN%20project%20final/Sign2Voice_Final/REPRODUCIBILITY_GUIDE.md), fixed 4 stale `metrics_path` pointers caught by our first test run, and verified **`8 passed in 8.77s`** via `pytest tests/test_journal_integrity.py -v`.

---

## 2. Deliverables Generated

- [`FAILURE_ANALYSIS_REPORT.md`](file:///d:/University%20work/7th%20semester/ANN%20and%20DL/ANN%20project%20final/Sign2Voice_Final/FAILURE_ANALYSIS_REPORT.md)
- [`PERSISTENT_FAILURE_CLASSES.csv`](file:///d:/University%20work/7th%20semester/ANN%20and%20DL/ANN%20project%20final/Sign2Voice_Final/PERSISTENT_FAILURE_CLASSES.csv) (54 rows across 9 flagged classes)
- [`REPRODUCIBILITY_GUIDE.md`](file:///d:/University%20work/7th%20semester/ANN%20and%20DL/ANN%20project%20final/Sign2Voice_Final/REPRODUCIBILITY_GUIDE.md)
- [`ARTIFACT_MANIFEST.csv`](file:///d:/University%20work/7th%20semester/ANN%20and%20DL/ANN%20project%20final/Sign2Voice_Final/ARTIFACT_MANIFEST.csv) (175 artifacts with SHA-256)
- [`INTEGRITY_TEST_REPORT.md`](file:///d:/University%20work/7th%20semester/ANN%20and%20DL/ANN%20project%20final/Sign2Voice_Final/INTEGRITY_TEST_REPORT.md)
- [`PHASE_7_REPORT.md`](file:///d:/University%20work/7th%20semester/ANN%20and%20DL/ANN%20project%20final/Sign2Voice_Final/PHASE_7_REPORT.md)
- Per-class tables, top confusions, and 5-seed summed confusion matrices under `journal_upgrade/phase7/`
- Automated test suite: [`tests/test_journal_integrity.py`](file:///d:/University%20work/7th%20semester/ANN%20and%20DL/ANN%20project%20final/Sign2Voice_Final/tests/test_journal_integrity.py)

---

## 3. Explicit Future Work (Out of Scope)

- Continuous (unsegmented) PSL recognition
- Signer-independent evaluation (signer IDs unavailable)
- New dataset collection
- Mobile deployment
- Human usability testing

Phase 8 has **not** been started.
