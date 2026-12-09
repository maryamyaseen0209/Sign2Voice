# Sign2Voice-PK — AIC380 Lab Assignment 3 (Semester Project Phase I)

Isolated dynamic **Pakistan Sign Language (PSL) word recognition** from MediaPipe hand-landmark sequences.
Lab 3 delivers a leakage-free data pipeline, four trained baseline deep-learning models with archived weights,
and a shared multi-metric benchmark with a gap analysis for Lab 4.

Release tag: **`v1.0-lab3`** · Course: AIC380 ANN & Deep Learning, COMSATS University Islamabad (Attock) · Instructor: Ms. Maryam Bibi
Group: Maryam Yaseen (FA23-BCS-058), Umm-e-Aimen (FA23-BCS-027)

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
  utils.py
saved_models/
  preprocessors/                  scaler.pkl, class_map.json, split_indices.json, split_assignments.csv
  baselines/                      baseline_1_temporal_cnn_best.pt ... baseline_4_transformer_best.pt (committed, < 3 MB each)
  weights_manifest.json           file, params, size (MB), framework, best val epoch, SHA-256
experiments/                      lab3_baselines_table.csv, learning curves, confusion matrices, gap_analysis.md, split checks
scripts/
  verify_saved_weights.py         in-lab check-off: reload every checkpoint and re-score the test set
  build_report.py                 regenerates the technical report PDF from the result files
notebooks/Run_Lab3_Colab.ipynb    thin Colab driver that only calls the scripts above
tests/test_pipeline.py            fast synthetic tests (pytest)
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
python -m pytest -q                         # 8 synthetic tests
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

## Group commits (rubric: every member needs verifiable commits)

Commit the work in role-sized pieces from each member's own GitHub account, for example:

| Member | Role | Commit |
|---|---|---|
| Umm-e-Aimen | Data engineering (M1) | `configs/`, `src/data_pipeline.py`, `src/utils.py`, `saved_models/preprocessors/`, split checks |
| Maryam Yaseen | Modelling (M2) | `src/baselines/`, `saved_models/baselines/`, `saved_models/weights_manifest.json`, learning curves |
| Umm-e-Aimen | Evaluation (M3) | `src/metrics.py`, `experiments/` results, `scripts/verify_saved_weights.py`, tests |
| Maryam Yaseen | Report & release | report PDF, README, notebook, then tag `v1.0-lab3` |

```bash
git tag -a v1.0-lab3 -m "Lab 3: baselines, weights, benchmark"
git push origin main --tags
```

## References
1. Mujeeb et al., *Engineering Applications of AI* 135:108761, 2024 (Elsevier).
2. Naz et al., PakSign, *Computer Vision and Image Understanding* 260:104458, 2025 (Elsevier).
3. Algethami et al., *Sensors* 25(9):2916, 2025 (MDPI).
4. Kanwal et al., *Journal of Electrical and Computer Engineering* 2415428, 2026 (Wiley).
5. Cherrate et al., *Algorithms* 19(5):399, 2026 (MDPI).
