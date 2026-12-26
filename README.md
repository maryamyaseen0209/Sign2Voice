# Sign2Voice-PK — AIC380 Lab Assignments 3 & 4 (Semester Project Phases I–II)

Isolated dynamic **Pakistan Sign Language (PSL) word recognition** from MediaPipe hand-landmark sequences.
Lab 3 delivers a leakage-free data pipeline, four trained baseline deep-learning models with archived weights,
and a shared multi-metric benchmark with a gap analysis for Lab 4.

Release tag: **`v1.0-lab3`** · Course: AIC380 ANN & Deep Learning, COMSATS University Islamabad (Attock) · Instructor: Ms. Maryam Bibi
Group: Maryam Yaseen (FA23-BCS-058), Ayesha Ahmed Saeed (FA23-BCS-018)

## Results (locked test set, 499 clips, 67 words)

| Baseline | Model | Accuracy | Macro-F1 | Weighted-F1 | ROC-AUC | Params (M) | Latency (ms/sample, CPU) |
|---|---|---|---|---|---|---|---|
| baseline_1 | Temporal CNN | 0.9920 | 0.9904 | 0.9920 | 1.0000 | 0.140 | 0.21 |
| baseline_2 | BiLSTM | 0.9800 | 0.9751 | 0.9797 | 0.9999 | 0.693 | 1.86 |
| baseline_3 | BiGRU | 0.9880 | 0.9852 | 0.9880 | 1.0000 | 0.528 | 4.32 |
| baseline_4 | Transformer Encoder | 0.9940 | 0.9927 | 0.9941 | 1.0000 | 0.429 | 0.69 |

Full table with balanced accuracy, macro/weighted precision and recall, PR-AUC, top-5, log-loss and ECE:
`experiments/lab3_baselines_table.csv`.

**Main gap:** the same weights score Macro-F1 only **0.32–0.56 on phone recordings** and **0.50–0.83 on a separate webcam**
(`experiments/external_device_table.csv`). See `experiments/gap_analysis.md` and Section 6 of the report.

## Repository structure

```
configs/config.yaml               seed, split settings, hyperparameters, paths (single source of truth)
src/
  data_pipeline.py                M1: download, audit, take-block group split, train-only scaler, load_splits()
  metrics.py                      M3: shared multi-metric evaluation (reused in Lab 4)
  baselines/
    temporal_cnn.py bilstm.py bigru.py transformer.py   the 4 baseline architectures
    train_baselines.py            M2: trains all 4 under identical conditions, saves best weights + manifest
  proposed_model.py               M4 (Lab 4): MATS-Net architecture (with ablation switches)
  train_proposed.py               M4: augmentation, label smoothing, training, temperature calibration
  ablation_study.py               M5: variants A-E, ablation table + delta plot
  compare_models.py               M6: master comparison, ROC/PR curves, confusion matrix, failure audit
  inference.py                    standalone ModelPredictor (saved weights + preprocessors only) with XAI
  utils.py
saved_models/
  preprocessors/                  scaler.pkl, class_map.json, split_indices.json, split_assignments.csv
  baselines/                      baseline_1_temporal_cnn_best.pt ... baseline_4_transformer_best.pt (committed, < 3 MB each)
  proposed/best_model.pt          MATS-Net weights (Lab 4)
  ablations/                      ablation_A_full.pt ... ablation_E_no_training_enh.pt
  weights_manifest.json           baselines + proposed + ablations: file, params, size, framework, best epoch, SHA-256
experiments/                      lab3_baselines_table.csv, learning curves, confusion matrices, gap_analysis.md, split checks
scripts/
  verify_saved_weights.py         in-lab check-off: reload every checkpoint (10) and re-score the test set
  make_samples.py                 copies unseen raw clips into samples/ for the inference demo
  draw_architecture.py            MATS-Net diagram with tensor shapes
  build_report.py                 regenerates the technical report PDF from the result files
notebooks/Run_Sign2Voice_Colab.ipynb  thin Colab driver that only calls the scripts (Lab 3 + Lab 4)
samples/                          unseen raw clips (per-frame .npy) + explanations/ PNGs from inference.py
tests/test_pipeline.py            15 fast synthetic tests (pytest), incl. camera-invariance and inference decoupling
Lab3_Technical_Report_Sign2Voice_PK.pdf
requirements.txt                  pinned versions
```

## Reproduce

```bash
pip install -r requirements.txt
python -m src.data_pipeline                 # ~1 min: downloads pinned dataset, builds split + preprocessors
python -m src.baselines.train_baselines     # ~10 min on CPU: trains the 4 baselines
python -m src.metrics                       # benchmark + plots + gap analysis
python scripts/verify_saved_weights.py      # reload check (prints ALL CHECKS PASSED)
python -m pytest -q                         # 15 synthetic tests
```

Weights are already committed, so for the live demo only the first and last two commands are needed
(the data pipeline is required to rebuild the test tensors; it does not change the locked split).

## Data pipeline and split (why it is leakage-free)

* Dataset: Dynamic Word-Level PSL Dataset (SignSpeak team), Hugging Face `mohibkhansherwani/DynamicWordLevelPakistanSignLanguageDataset`,
  DOI 10.57967/hf/8164, Apache-2.0, revision pinned in `configs/config.yaml`.
* Input tensor `[60, 126]` (60 frames x 2 hands x 21 landmarks x xyz); 67 classes; loss = cross-entropy.
* Each word was recorded as 50 back-to-back takes, so neighbouring takes are near-copies. Takes are grouped into blocks of 5
  and **a whole block goes to one split only** (video-group split, stratified by word, seed 42, 70/15/15).
  With a random split 10.1 % of test clips have an adjacent take as their nearest training clip; with this split 1.6 %
  (`experiments/split_leakage_check.csv`).
* The scaler is fitted on training frames only; scaler, class map and exact split indices are saved so Lab 4 uses the identical test set
  via `from src.data_pipeline import load_splits`.
* Phone (`mobile_data`) and separate-webcam (`webcam_data`) recordings are never trained on; they are cross-device stress tests.
* Limitation: the publisher gives no signer IDs, so the split is take/session-group independent, not signer-independent.


---

# Lab Assignment 4 (Phase II): proposed MATS-Net

Release tag: **`v2.0-lab4`**

**MATS-Net (Motion-Aware Temporal-Spatial Network)**, `src/proposed_model.py`. Each component targets a Lab 3 gap:

| Component | Lab 3 gap |
|---|---|
| Hand-Geometry Normalisation: wrist-centred, palm-length-scaled shape + wrist trajectory + velocity + presence (266 features) | G1 cross-device collapse |
| 2 × Multi-Scale Residual blocks: dilated Conv1D (1, 2, 4) + Squeeze-and-Excitation + skip path | G3 similar signs, G4 latency |
| Temporal self-attention (1 layer, 4 heads) + attention pooling instead of mean pooling | G3 long-range motion, explainability |
| Augmentation (rotate, scale, shift, mirror, time-crop, jitter, time-mask) + label smoothing; temperature calibration | G2 over-fitting, calibrated confidence |

Diagram with tensor shapes: `experiments/lab4_architecture.png`.

## Master comparison (same `src/metrics.py`, same locked 499-clip test set)

| Category | Model | Params (M) | Acc (%) | Precision (%) | Recall (%) | Macro-F1 (%) | ROC-AUC / PR-AUC | Cross-device Macro-F1 (%) | Latency (ms) |
|---|---|---|---|---|---|---|---|---|---|
| Baseline 1 | Temporal CNN | 0.140 | 99.20 | 99.05 | 99.10 | 99.04 | 1.0000 / 0.9991 | 68.6 | 0.21 |
| Baseline 2 | BiLSTM | 0.693 | 98.00 | 97.73 | 97.76 | 97.51 | 0.9999 / 0.9952 | 41.2 | 2.52 |
| Baseline 3 | BiGRU | 0.528 | 98.80 | 98.62 | 98.66 | 98.52 | 1.0000 / 0.9990 | 47.9 | 3.84 |
| Baseline 4 | Transformer Encoder | 0.429 | 99.40 | 99.44 | 99.25 | 99.27 | 1.0000 / 1.0000 | 68.4 | 0.72 |
| Proposed (Ours) | MATS-Net | 0.399 | 100.00 | 100.00 | 100.00 | 100.00 | 1.0000 / 1.0000 | 90.8 | 2.40 |

Cross-device = mean Macro-F1 on unseen phone and webcam recordings (never trained on). Full table: `experiments/lab4_master_comparison.csv`.

## Ablation (fixed split, seed, optimiser; one factor removed per variant)

| Variant | Change | Test Macro-F1 (Δ) | Phone F1 | Webcam F1 | Δ cross-device |
|---|---|---|---|---|---|
| A | Full MATS-Net | 100.00 (+0.00) | 89.1 | 92.4 | +0.0 |
| B | w/o Hand-Geometry Normalisation (primary) | 98.80 (-1.20) | 47.7 | 85.7 | -24.1 |
| C | w/o Multi-Scale Residual SE blocks | 99.44 (-0.56) | 89.5 | 89.0 | -1.5 |
| D | w/o Temporal Attention + attention pooling | 99.48 (-0.52) | 80.5 | 87.5 | -6.8 |
| E | w/o Augmentation + Label Smoothing | 99.25 (-0.75) | 83.0 | 87.5 | -5.5 |

`experiments/lab4_ablation_table.csv`, `experiments/lab4_ablation_delta.png`; weights in `saved_models/ablations/`.

## Run Lab 4

```bash
python -m src.train_proposed               # ~5 min CPU -> saved_models/proposed/best_model.pt (+ ablation A)
python -m src.ablation_study               # ~20 min CPU -> variants B-E   (--skip-training: re-score saved weights)
python -m src.compare_models               # master table, ROC/PR, confusion matrix, 5-case failure audit
python src/inference.py                    # live test on unseen raw clips in samples/ (saved weights only)
python src/inference.py --input samples/mobile_take21__welldone --explain-out explanation.png
python scripts/verify_saved_weights.py     # reloads all 10 checkpoints, checks SHA-256 + parameters
```

`src/inference.py` → `ModelPredictor().predict(raw_input)` returns `prediction, confidence, top5, latency_ms, explanation`
(attention weights per frame + landmark occlusion importance + keypoint overlay PNG). It loads only
`saved_models/proposed/` and `saved_models/preprocessors/`: no training or dataset code (enforced by a unit test).

Finding from the failure audit: on the publisher's **phone** subset, 32/32 "toothpaste" clips are predicted "toothbrush" (and 22/31 the
reverse), while the webcam subset is 100% correct for both words. This points to swapped labels in that subset, not a model error.

---

# Web app (Week 3)

```bash
python web/download_assets.py     # once, with internet: saves the hand-tracking model for offline use
python web/app.py                 # then open http://127.0.0.1:5000
```

| Tab | What it shows | Connected to |
|---|---|---|
| Live recognition | webcam → MediaPipe hand landmarks in the browser → MATS-Net → word spoken aloud, with explanation | A4 `src/inference.py` |
| Compare models | one clip through the 4 baselines and MATS-Net side by side | A3 `saved_models/baselines/` + A4 |
| Assignment 3 / Assignment 4 | tables and figures from `experiments/` | A3 / A4 results |
| Project map | which file belongs to which assignment (also in `PROJECT_MAP.md`) | — |

MediaPipe's browser library and its WebAssembly runtime are bundled in `web/static/vendor/mediapipe/` (Apache-2.0);
the font is Atkinson Hyperlegible (OFL-1.1). The server runs no training: it loads the saved weights only.

## Group commits (rubric: every member needs verifiable commits)

Commit the work in role-sized pieces from each member's own GitHub account, for example:

| Member | Role | Commit |
|---|---|---|
| Ayesha Ahmed Saeed | Data engineering (M1) | `configs/`, `src/data_pipeline.py`, `src/utils.py`, `saved_models/preprocessors/`, split checks |
| Maryam Yaseen | Modelling (M2) | `src/baselines/`, `saved_models/baselines/`, `saved_models/weights_manifest.json`, learning curves |
| Ayesha Ahmed Saeed | Evaluation (M3) | `src/metrics.py`, `experiments/` results, `scripts/verify_saved_weights.py`, tests |
| Maryam Yaseen | Report & release | report PDF, README, notebook, then tag `v1.0-lab3` |

Lab 4 suggestion: one member commits `src/proposed_model.py` + `src/train_proposed.py` + `saved_models/proposed/`,
the other `src/ablation_study.py` + `saved_models/ablations/` + `src/compare_models.py`, and `src/inference.py` + `samples/` +
report can be split between you.

```bash
git tag -a v1.0-lab3 -m "Lab 3: baselines, weights, benchmark"      # if not tagged yet
git tag -a v2.0-lab4 -m "Lab 4: MATS-Net, ablations, comparison, inference"
git push origin main --tags
```

## References
1. Mujeeb et al., *Engineering Applications of AI* 135:108761, 2024 (Elsevier).
2. Naz et al., PakSign, *Computer Vision and Image Understanding* 260:104458, 2025 (Elsevier).
3. Algethami et al., *Sensors* 25(9):2916, 2025 (MDPI).
4. Kanwal et al., *Journal of Electrical and Computer Engineering* 2415428, 2026 (Wiley).
5. Cherrate et al., *Algorithms* 19(5):399, 2026 (MDPI).
6. Hu et al., "Squeeze-and-Excitation Networks," CVPR 2018; Vaswani et al., "Attention Is All You Need," NeurIPS 2017; Yu & Koltun, "Multi-Scale Context Aggregation by Dilated Convolutions," ICLR 2016; Guo et al., "On Calibration of Modern Neural Networks," ICML 2017 (design building blocks).
