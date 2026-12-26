# Deployment Audit — Sign2Voice-PK (Flask App & Frontend)

> **Audit Scope**: Inspection of `src/inference.py`, `web/app.py`, `web/templates/index.html`, `web/static/js/app.js`, `web/static/vendor/mediapipe/`, and `tests/test_pipeline.py`.

---

## 1. End-to-End Sign-to-Voice Pipeline Verification — VERIFIED

The web application implements a genuine end-to-end sign-to-voice flow:
1. **Browser landmark extraction (`web/static/js/app.js:58-127`)**: Uses MediaPipe `HandLandmarker` (`@mediapipe/tasks-vision` bundled in `web/static/vendor/mediapipe/vision_bundle.mjs` + WASM) at `VIDEO` running mode (`numHands: 2`, `0.5` confidence thresholds) to extract `2 x 21 x 3 = 126` coordinates per frame.
2. **Server inference (`web/app.py:120-131`, `src/inference.py:76-112`)**:
   - Resamples clip to `60` frames via linear interpolation (`resample`), matching `data_pipeline.py`.
   - Standardises using `saved_models/preprocessors/scaler.pkl` (`(raw - mean) / scale`), matching offline evaluation.
   - Runs `MATSNet` (`saved_models/proposed/best_model.pt`) and maps argmax to `saved_models/preprocessors/class_map.json` (67 classes).
   - Computes frame attention weights and 42-variant landmark occlusion importance (`landmark_importance`), returning a base64 PNG explanation.
3. **Browser voice output (`web/static/js/app.js:248, 259-265`)**: Uses the browser's Web Speech API (`window.speechSynthesis` + `SpeechSynthesisUtterance(pretty(word))`) when `Speak result` is checked or `Say it again` is clicked.

---

## 2. Preprocessing & Handedness Differences Between Offline & Browser Inference — VERIFIED

1. **Test-time handedness auto-selection (`web/app.py:77-90, 124`)**:
   - For `"live recording"` (when `hand_mode == "auto"`), `_choose_hand_order()` runs `MATSNet` **twice** (on `raw` and on `_swap_hands(raw)`) and picks whichever hand-slot order yields higher max softmax probability!
   - On `/api/compare` (`web/app.py:138-140`), it uses `MATSNet`'s chosen hand order for all 5 models, rather than letting each model choose or using a fixed deterministic handedness mapping.
   - Offline evaluation (`src/metrics.py`, `src/compare_models.py`) does **not** perform test-time hand-order swapping.
2. **Latency reporting excludes `_choose_hand_order` (`web/app.py:124-127`)**: `model_latency_ms` returned to the UI only times `predictor.predict()`, omitting the 2 extra forward passes in `_choose_hand_order()` during live recordings.
3. **Un-mirrored camera vs mirrored selfie display (`web/static/js/app.js:32, 100-114`)**: MediaPipe runs on the un-mirrored `<video>` element, while `<canvas>` is mirrored for display (`ctx.scale(-1, 1)`). `landmarksToFrame` maps MediaPipe `"Left"` -> slot `1` and `"Right"` -> slot `0`, with comment noting the server's auto-check corrects mismatches.

---

## 3. Environment & Asset Readiness Defects — VERIFIED

1. **Missing `flask` in active Python environment**: `python -m pytest -q` fails on `test_web_app_endpoints` (`ModuleNotFoundError: No module named 'flask'`), whereas the other 15 tests pass.
2. **Missing local `hand_landmarker.task` (`web/static/vendor/mediapipe/`)**: `web/static/vendor/mediapipe/` contains `vision_bundle.mjs` and `wasm/`, but **not** `hand_landmarker.task`. `app.js:9-10, 61-62` silently falls back to `REMOTE_MODEL` (`https://storage.googleapis.com/...`), which will fail in offline environments unless `python web/download_assets.py` is run.
3. **Non-causal HGN windowing**: Because `MATSNet` computes `hand_size` and `centre` over all 60 frames, live recognition requires a discrete recorded clip (`1.5–4.0 s`) rather than continuous frame-by-frame streaming.

---

## 4. Priority-Ranked Deployment Defects & Recommendations

1. **[High]** Install `Flask==3.1.3` (and verify `requirements.txt` against the active environment) so `web/app.py` and `test_web_app_endpoints` run cleanly.
2. **[Medium]** Download/bundle `hand_landmarker.task` via `web/download_assets.py` for true offline operation, or surface a clear UI indicator when using the remote model.
3. **[Medium]** Document and optionally disable or separate `_choose_hand_order` test-time augmentation from pure model inference so live latency and handedness behaviour are transparent (especially for `left_hand` and asymmetric signs).
4. **[Low]** Include `_choose_hand_order` overhead in total request latency reporting if `hand_mode == "auto"`.
