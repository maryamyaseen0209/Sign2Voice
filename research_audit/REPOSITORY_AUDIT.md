# Repository Audit — Sign2Voice-PK (`v2.0-lab4`)

> **Audit Scope & Method**: Read-only inspection of all Python source files, configuration (`configs/config.yaml`), preprocessors, manifests, saved checkpoints, experiment outputs, Flask backend, frontend JS/HTML, and automated tests (`tests/test_pipeline.py`). Zero existing files were modified.

---

## 1. Repository Structure & Inventory

| Area | Key Files | Role |
|---|---|---|
| **Config** | `configs/config.yaml` | Single source of truth for seed (`42`), dataset revision, split strategy, baseline & MATS-Net hyperparameters, and augmentation settings. |
| **Data Pipeline** | `src/data_pipeline.py`, `src/utils.py` | Downloads pinned HF dataset (`mohibkhansherwani/DynamicWordLevelPakistanSignLanguageDataset`), validates/cleans clips, runs `take_block_group` split, fits `StandardScaler` on train frames, caches `data/processed/dataset.npz`. |
| **Baselines (A3)** | `src/baselines/{temporal_cnn,bilstm,bigru,transformer}.py`, `train_baselines.py` | 4 baseline architectures (`TemporalCNN`, `BiLSTM`, `BiGRU`, `TransformerEncoderClassifier`) + unified training script. |
| **Proposed & Ablations (A4)** | `src/proposed_model.py`, `src/train_proposed.py`, `src/ablation_study.py` | `MATSNet` (`HandGeometryNormalisation`, `MultiScaleResidualBlock`, `TransformerEncoderLayer`, `AttentionPooling`), `LandmarkAugmenter`, temperature calibration, and variants A–E. |
| **Evaluation & XAI** | `src/metrics.py`, `src/compare_models.py`, `src/inference.py`, `scripts/verify_saved_weights.py` | Multi-metric scoring, latency benchmarking, failure audit, `ModelPredictor` (attention + landmark occlusion), and SHA-256 checkpoint verification. |
| **Saved Artefacts** | `saved_models/weights_manifest.json`, `saved_models/preprocessors/*`, `saved_models/{baselines,proposed,ablations}/*.pt` | 10 PyTorch checkpoints (4 baselines, 1 proposed, 5 ablations), `scaler.pkl`, `class_map.json`, `split_indices.json`, `split_assignments.csv`. |
| **Experiments** | `experiments/*.csv`, `experiments/*.png`, `experiments/dataset_summary.json`, `experiments/data_manifest.csv` | Metrics tables, learning curves, confusion matrices, failure audit cases. |
| **Web App** | `web/app.py`, `web/templates/index.html`, `web/static/js/app.js`, `web/static/vendor/mediapipe/*` | Flask server + MediaPipe HandLandmarker browser frontend + Web Speech API (`speechSynthesis`) TTS output. |
| **Tests** | `tests/test_pipeline.py` | 16 pytest cases covering resampling, group split, baseline/proposed shapes, HGN invariance, augmenter, inference decoupling, and Flask endpoints. |

---

## 2. Environment & Test Verification (Observed)

- **Python**: `3.13.17`
- **Installed packages**: `torch==2.15.0+cpu` (`cuda: False`), `numpy==2.5.4`, `pandas==3.1.2`, `scikit-learn==1.9.1`.
- **Missing dependency in active environment**: `flask` is **not** installed (`ModuleNotFoundError: No module named 'flask'`), even though `requirements.txt` lists `Flask==3.1.3`.
- **`scripts/verify_saved_weights.py`**: Executed and **PASSED** for all 10 checkpoints (SHA-256 matches `weights_manifest.json`, parameter counts match, all 4 baseline test Macro-F1 scores match `lab3_baselines_table.csv`, MATS-Net test Macro-F1 = `1.0000`).
- **`python -m pytest -q`**: **15 passed, 1 failed** (`test_web_app_endpoints` failed with `ModuleNotFoundError: No module named 'flask'`).

---

## 3. Priority-Ranked Defects & Recommended Improvements (Repository-Wide)

### Critical / High Priority
1. **[VERIFIED] Label-violating horizontal mirror augmentation (`src/train_proposed.py:51-53`)**: `LandmarkAugmenter` flips `x -> 1.0 - x` and swaps hand slots (`h[:, ::-1]`) with `mirror_prob: 0.5` while keeping the original class label, including asymmetric/handedness-dependent classes such as `left_hand` (class 44).
2. **[VERIFIED] Confounded Ablation B (`src/proposed_model.py:128-145`, `src/ablation_study.py:38`)**: `use_geometry=False` disables the entire `HandGeometryNormalisation` block (wrist-centering + scale normalisation + trajectory + temporal velocity + presence flags) at once, failing to isolate normalisation from motion/velocity features.
3. **[VERIFIED] Confounded Ablation E (`src/ablation_study.py:41`)**: Removes both `augment=False` and `label_smoothing=0.0` simultaneously, preventing attribution of gains between augmentation and label smoothing.
4. **[VERIFIED] Non-comparable training regimes between Baselines and MATS-Net (`configs/config.yaml:37-85`)**: Baselines train for `max_epochs: 50`, `patience: 8`, no augmentation, no label smoothing, no temperature scaling; MATS-Net trains for `max_epochs: 80`, `patience: 12`, with augmentation, `label_smoothing: 0.1`, and validation temperature scaling.
5. **[VERIFIED] Adjacent-take boundary leakage (`src/data_pipeline.py:99-139`, `experiments/split_leakage_check.csv`)**: `take_block_group_split` leaves a `1.60%` (`0.016032`) adjacent-take nearest-neighbour rate (`|take_tr - take_te| <= 1`) at block boundaries (e.g., take 4 in train, take 5 in test) and does not provide signer-level separation.

### Medium Priority
6. **[VERIFIED] Confounded Ablation C & D (`src/proposed_model.py:98-152`)**: Ablation C (`PlainConvBlock`) removes multi-scale dilation, Squeeze-and-Excitation, AND residual skip connections simultaneously; Ablation D removes both `TransformerEncoderLayer` and `AttentionPooling`.
7. **[VERIFIED] Unreconciled external vocabulary exclusions & `test2` placeholder (`src/data_pipeline.py:230`)**: 106 kept external clips (`mobile_data`: `come` 33, `give` 30, `want` 31; `webcam_data`: `test2` 12) are marked `kept` in `experiments/data_manifest.csv` but silently dropped during `dataset.npz` creation.
8. **[VERIFIED] Missing saved prediction CSVs for MATS-Net and external sets (`src/compare_models.py`, `src/metrics.py`)**: `experiments/mats_net/test_predictions.csv` is not generated, and no external prediction CSVs are saved for any model, preventing metric reproduction from CSVs alone.
9. **[VERIFIED] Inconsistent CPU latency numbers across result files**: `weights_manifest.json`, `lab3_baselines_table.csv`, `lab4_master_comparison.csv`, and `lab4_ablation_table.csv` report different CPU latencies measured in separate runs/environments.
10. **[VERIFIED] Flask missing from environment & MediaPipe model fallback (`web/static/js/app.js:9-10`, `web/app.py`)**: `flask` is absent from the Python environment; `hand_landmarker.task` is not bundled locally in `web/static/vendor/mediapipe/`, causing silent fallback to a remote GCS URL.

### Low Priority / Suspected
11. **[VERIFIED] `LandmarkAugmenter` temporal-crop mask bug (`src/train_proposed.py:70-71`)**: `both` checks presence across all 126 features jointly rather than per hand, allowing interpolation with zeros when one hand appears/disappears.
12. **[SUSPECTED] Unverified device/signer provenance in external subsets**: `lab4_failure_audit.csv` shows `32/32` `toothpaste` clips on `mobile_data` predicted as `toothbrush` (`0/32` correct, vs `20/20` on `webcam_data`), suggesting possible label noise or systematic recording/handedness differences in the publisher's `mobile_data` subset rather than purely model failure.
