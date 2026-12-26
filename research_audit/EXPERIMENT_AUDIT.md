# Experiment Audit — Sign2Voice-PK

> **Audit Scope**: Verification of `saved_models/weights_manifest.json`, `scripts/verify_saved_weights.py`, `src/metrics.py`, `src/compare_models.py`, and all CSV/JSON/MD outputs in `experiments/`.

---

## 1. Checkpoint Integrity & Reproducibility — VERIFIED

Running `python scripts/verify_saved_weights.py` on CPU (`PyTorch 2.15.0+cpu`) verified:
- All **10 checkpoints** (4 baselines, 1 proposed `best_model.pt`, 5 ablations `ablation_A_full.pt`–`ablation_E_no_training_enh.pt`) exist and match their SHA-256 hashes and parameter counts in `saved_models/weights_manifest.json`.
- Note: Checkpoints were originally trained under `PyTorch 2.15.0+cu132` (Colab GPU), while `weights_manifest.json` top-level `"device"` says `"cpu"` (written when `train_baselines.py` or `update_manifest` ran).
- Reloaded test Macro-F1 scores on the 499-clip locked test set match `experiments/lab3_baselines_table.csv` and `experiments/lab4_master_comparison.csv`:
  - `Temporal CNN`: Acc `0.9920`, Macro-F1 `0.9904`
  - `BiLSTM`: Acc `0.9800`, Macro-F1 `0.9751`
  - `BiGRU`: Acc `0.9880`, Macro-F1 `0.9852`
  - `Transformer Encoder`: Acc `0.9940`, Macro-F1 `0.9927`
  - `MATS-Net`: Acc `1.0000`, Macro-F1 `1.0000` (0 errors on 499 test clips)

---

## 2. Reproducibility from Saved Prediction CSVs — VERIFIED GAP

- `experiments/{temporal_cnn,bilstm,bigru,transformer}/test_predictions.csv` exist and allow reproducing held-out test accuracy/F1 for the 4 baselines.
- **Missing prediction files**:
  - `experiments/mats_net/test_predictions.csv` does **not** exist (`src/compare_models.py` only writes `confusion_matrix.csv`, `confusion_matrix.png`, and `per_class_report.csv` for `mats_net`).
  - No `test_predictions.csv` exists for Ablations B–E.
  - No per-sample prediction CSVs exist for `mobile_data` (2,236 clips) or `webcam_data` (1,219 clips) for any model.
- **Impact**: External-device metrics and MATS-Net probability-based metrics (`log_loss`, `ECE`, `ROC-AUC`) cannot be independently recomputed from saved CSVs without re-running model inference on `dataset.npz`.

---

## 3. CPU Latency Inconsistency Across Result Files — VERIFIED

CPU latency (`latency_ms_per_sample`) varies substantially across saved files because each script (`train_proposed.py`, `metrics.py`, `ablation_study.py`, `compare_models.py`) measured latency in separate runs/environments:

| Model | `weights_manifest.json` | `lab3_baselines_table.csv` | `lab4_ablation_table.csv` | `lab4_master_comparison.csv` |
|---|---:|---:|---:|---:|
| Temporal CNN | — | `0.2123 ms` | — | `0.2059 ms` |
| BiLSTM | — | `1.8600 ms` | — | `2.5237 ms` |
| BiGRU | — | `4.3172 ms` | — | `3.8388 ms` |
| Transformer Encoder | — | `0.6861 ms` | — | `0.7238 ms` |
| MATS-Net (A_full) | `3.92 ms` | — | `1.6047 ms` | `2.3971 ms` |
| Ablation B | `1.498 ms` | — | `1.3874 ms` | — |
| Ablation C | `0.853 ms` | — | `0.8328 ms` | — |
| Ablation D | `1.364 ms` | — | `1.6069 ms` | — |
| Ablation E | `1.584 ms` | — | `1.7988 ms` | — |

---

## 4. Temperature Calibration & External Evaluation Observations — VERIFIED

- **Temperature clamping (`src/train_proposed.py:178-181`)**: Temperature grid search is bounded to `[0.5, 2.0]`. Ablation E hits the lower bound `T = 0.5000` (because its validation Macro-F1 is `1.0000`), and MATS-Net hits `T = 0.5828`.
- **Cross-device average definition (`src/compare_models.py:192`)**: `Cross-device Macro-F1 = 0.9075` is the unweighted mean of `Phone Macro-F1 (0.8913)` and `Webcam Macro-F1 (0.9237)` (`(0.8913 + 0.9237) / 2 = 0.9075`). Note that `mobile_data` has `n=2,236` clips while `webcam_data` has `n=1,219` clips.
- **External class coverage**: `src/metrics.py:60-70` averages Macro-F1, ROC-AUC, and PR-AUC over `present = np.unique(y_true)` so missing classes in external subsets do not cause division by zero.
- **Repeated test/external evaluation risk**: `configs/config.yaml:84` declares `primary_metrics: [test_macro_f1, cross_device_macro_f1]`. Any future architecture/hyperparameter tuning must use `validation` (or cross-validation / synthetic domain shifts on `validation`), keeping `test` and `external_*` untouched until final evaluation.

---

## 5. Priority-Ranked Experiment Defects & Recommendations

1. **[High]** Save per-sample prediction CSVs (including probabilities or top-k) for `mats_net`, ablations, and `external_mobile_data` / `external_webcam_data` so every reported metric is 100% reproducible from CSVs.
2. **[Medium]** Establish a single canonical latency benchmark script (pinned thread count, same machine/session) and report hardware specs alongside all latency tables.
3. **[Medium]** Report both unweighted cross-device mean and sample-weighted cross-device metrics, plus per-device ECE and log-loss.
4. **[Medium]** Lock `test` and `external_*` subsets strictly for final evaluation in all upcoming phases; tune only on `validation` (or k-fold CV on train+val).
