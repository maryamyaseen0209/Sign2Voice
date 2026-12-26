# Phase 6 — Deployment Validation & Environment Reproducibility Report

> **Scope**: Runtime verification of `src/inference.py` (`ModelPredictor`), static/code inspection of `web/app.py` and `web/static/js/app.js`, and environment compatibility audit.

---

## 1. Runtime & Code Verification of Sign2Voice Web Application

| Component | Verification Method | Status & Findings |
|---|---|---|
| **Offline `ModelPredictor`** (`src/inference.py`) | **Executed** (`tests/test_phase6_v3.py`, 3 passed) | Correctly predicts unseen `samples/` clips, rejects all-zero missing-hand clips (`ValueError`), produces deterministic repeated predictions, and computes 60-frame attention + 42-variant landmark occlusion. |
| **Preprocessing & Class Mapping** | **Verified** (`src/inference.py`, `web/app.py`) | Uses exact same `resample(60)`, `scaler.pkl`, and `class_map.json` (67 words) as offline evaluation. |
| **Flask Server** (`web/app.py`) | **Blocked at runtime** (`test_web_app_endpoints` failed) | `Flask` is **not installed** in the active Python `3.13.17` environment (`ModuleNotFoundError: No module named 'flask'`), preventing live HTTP server startup in this environment. |
| **Browser Landmark Extraction** (`web/static/js/app.js`) | **Code-verified** | Uses MediaPipe `HandLandmarker` (`numHands: 2`, `VIDEO` mode, `0.5` thresholds) outputting `[2, 21, 3]` normalized coordinates. Local `hand_landmarker.task` is absent in `web/static/vendor/mediapipe/`, so the frontend falls back to a remote GCS URL unless `python web/download_assets.py` is run. |
| **Handedness Ordering** (`web/app.py:77-90`) | **Code-verified** | On live recordings (`hand_mode == "auto"`), `_choose_hand_order()` runs `MATSNet` twice (raw vs swapped hands) and keeps the higher-confidence order. Offline evaluation does not do this. |
| **Voice Output & Scope** (`web/static/js/app.js:259-265`) | **Code-verified** | Uses `window.speechSynthesis` to speak the predicted English word (`pretty(word)`). **No Urdu TTS or continuous sentence-level PSL translation is implemented**; the system performs isolated 67-word recognition. |

---

## 2. Environment Reproducibility & Serialization Audit

- **Active Environment**: `Python 3.13.17`, `torch==2.15.0+cpu`, `numpy==2.5.4`, `pandas==3.1.2`, `scikit-learn==1.9.1`, `pytest==9.1.1`.
- **Checkpoints (`*.pt`)**: Trained under `PyTorch 2.15.0+cu132`; all 10 `v2.0` checkpoints reload cleanly under `2.15.0+cpu` (`scripts/verify_saved_weights.py` passed).
- **Scaler (`scaler.pkl`)**: Unpickles cleanly under `scikit-learn==1.9.1` (`n_features_in_ = 126`). For long-term cross-version portability, Phase 1 also saves `research_upgrade/phase1/preprocessors/scaler_params.json` (`mean` and `scale` as plain JSON lists).

### Fresh Environment Setup Guide
```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
python web/download_assets.py          # optional: bundles hand_landmarker.task for offline browser use
python scripts/verify_saved_weights.py # verify all 10 v2.0 checkpoints
python -m pytest -q                    # run full test suite (requires Flask from requirements.txt)
python web/app.py                      # launch Sign2Voice-PK at http://127.0.0.1:5000
```
