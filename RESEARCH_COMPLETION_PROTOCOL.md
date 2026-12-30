# Research Completion Protocol — Sign2Voice-PK Journal Upgrade

This protocol governs how every experiment in `Sign2Voice-PK` is classified, validated, resumed, and accepted into journal tables. It is enforced programmatically by `journal_upgrade/run_experiment.py`.

---

## 1. Anti-False-Completion Rule

> An experiment MUST NEVER be marked `completed` merely because a configuration entry, CSV placeholder row (`configured_not_run`), or training script exists.

Status is derived exclusively by inspecting **real, validated artifacts on disk**.

---

## 2. Five Mandatory Artifacts for `completed` Status

Every `completed` experiment MUST contain all five artifacts, each passing its validation check:

| # | Artifact | File Pattern (new runner) | Validation Criteria |
|---|---|---|---|
| 1 | **Valid Checkpoint** | `checkpoint.pt` | Exists, non-empty, loads via `torch.load`, contains non-empty `state_dict`, all floating-point tensors are finite (`NaN`/`Inf` count = 0), seed matches expected seed, SHA-256 recorded. |
| 2 | **Training History** | `history.csv` | Exists, non-empty, ≥ 1 row, contains columns `epoch`, `train_loss`, `val_macro_f1`, all `val_macro_f1` entries are finite. |
| 3 | **Configuration** | `config.json` | Exists, valid JSON, matches expected `seed`, and matches frozen v3 split/preprocessor SHA-256 hashes (`split_indices.json`, `scaler_params.json`, `class_map.json`, `config_v3.yaml`). |
| 4 | **Prediction File** | `predictions.npz` | Exists, valid compressed NPZ, contains `test_prob` `(499, 67)`, `mobile_prob` `(2236, 67)`, and `webcam_prob` `(1219, 67)`, all finite, every row sums to `[0.98, 1.02]`. |
| 5 | **Evaluation Metrics** | `metrics.json` (+ `result.csv`) | Exists, valid JSON, contains finite numeric values for `test_macro_f1`, `mobile_macro_f1`, `webcam_macro_f1`, `cross_device_macro_f1`, `test_log_loss`, and `test_ece`. |

If **any single check fails**, the experiment CANNOT be marked `completed`.

---

## 3. Canonical Status Definitions

| Status | Definition | Allowed Transition |
|---|---|---|
| `completed` | All 5 mandatory artifacts exist on disk and pass every validation check (including SHA-256 split fingerprint match). | Skipped automatically on re-run unless `--force` is passed. |
| `pending` | Run directory does not exist or contains no artifacts yet. | Eligible to start training from epoch 1. |
| `running` | Active run with `status.json == "running"` and a valid `resume_state.pt` checkpoint written at the latest completed epoch. | Automatically resumed from `last_epoch + 1` on re-run. |
| `failed` | Execution raised an exception and wrote `status.json == "failed"` with error details. | Eligible for retry (resumes from `resume_state.pt` if present, otherwise restarts cleanly). |
| `invalid` | Partial, legacy, stale, corrupted, or schema-mismatched artifacts exist (e.g., checkpoint exists without `predictions.npz` or `history.csv`, non-finite tensors, or mismatched split fingerprint). | Must be repaired (e.g., backfill `predictions.npz` or re-run) before promotion to `completed`. |

---

## 4. Locked v3 Split Fingerprints

All journal-upgrade experiments MUST use the exact immutable v3 artifacts below:

| File | SHA-256 |
|---|---|
| `configs/config_v3.yaml` | `70a193c3c04508f2159d09d86044bed22bf71b9ceba3507187d25e6b89d28cf6` |
| `research_upgrade/phase1/preprocessors/split_indices.json` | `422e828074247ea9f827cfa05684412510c38f4f72fe5b1a599db9a6584348d5` |
| `research_upgrade/phase1/preprocessors/scaler_params.json` | `821ed07c033896bff0d074c7515a452996b83c95d2f2dea50ff2f618e10c6b21` |
| `research_upgrade/phase1/preprocessors/class_map.json` | `117d1d6d8cce09bbfdae7799443c973bab94ac0b4f4456c234613dc60936ea99` |

Any run whose `config.json` records a different hash is automatically classified as `invalid` and excluded from journal tables.

---

## 5. Resumption & Failure Handling

`journal_upgrade/run_experiment.py` persists `resume_state.pt` atomically at the end of every epoch containing:
- `epoch`, `model_state`, `optimizer_state`, `scheduler_state`
- `history`, `best_f1`, `best_epoch`, `best_state`, `best_val`, `wait`
- `elapsed_s`, `rng_state`

On interruption (Ctrl+C, sleep, crash), re-running the exact same `--model <key> --seed <seed>` command resumes from `epoch + 1`. Once all 5 artifacts pass post-run validation, `resume_state.pt` is removed and `status.json` is set to `completed`.

---

## 6. Verification Commands

```powershell
# Inspect core 6 models x 5 seeds status
python journal_upgrade/run_experiment.py --status

# Validate a specific run without training
python journal_upgrade/run_experiment.py --model mats_hgn5 --seed 21 --validate-only

# Verify split fingerprints & plan without training
python journal_upgrade/run_experiment.py --model raw_tcnn --seed 21 --dry-run
```
