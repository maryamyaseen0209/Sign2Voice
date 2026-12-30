# Research Validation Audit — Sign2Voice-PK (Phase 1)

**Audit date:** 2026-12-29  
**Scope:** Phase 1 repository inspection, artifact separation (v3 authoritative vs. v2 legacy), checkpoint/split/prediction integrity verification, and strict completion-protocol audit. No full training runs were started; Phase 2 has not begun.

---

## 1. Executive Summary

- **Authoritative v3 dataset split preserved untouched:** `contiguous_take_block_guard` (`block_size=5`, `train_blocks_per_class=7`, `guard_takes=1`, `purge_from=train`). Zero train/val/test index overlaps and zero adjacent-take leakage (`nn_is_adjacent_take_rate = 0.0`).
- **Config & preprocessor parity confirmed:** `configs/config_v3.yaml` and `PaperRuns/config_v3.yaml` are byte-identical, and all three v3 preprocessor JSON files match byte-for-byte between `research_upgrade/phase1/preprocessors/` and `PaperRuns/research_upgrade/phase1/preprocessors/`.
- **All 24 inspected v3 checkpoints load cleanly with zero non-finite tensors.**
- **Stale summary file discovered:** `research_upgrade/phase5/multiseed_results.csv` still lists seeds `21, 63, 84, 105` as `configured_not_run`, whereas `PaperRuns/research_upgrade/phase5/multiseed_results.csv` records all 5 seeds (`21, 42, 63, 84, 105`) as `executed` with verified checkpoints and `predictions.npz` under `PaperRuns/runs/HGN-5_seed*/`.
- **Strict 5-artifact gap audit:** Only 4 runs (`HGN-5` seeds `21, 63, 84, 105`) currently contain all 5 required artifacts (`checkpoint`, `history`, `config`, `predictions.npz`, `metrics`) on disk. Earlier seed-42 runs (`HGN-5_seed42`, `HGN-4`, `raw_tcnn_matched`, `hgn_tcnn_matched`, `raw_transformer_matched`, `hgn_transformer_matched`) have valid checkpoints and reported metrics, but are missing `predictions.npz` (and the 4 baseline runs are also missing per-run training history CSVs). Under the new strict protocol, these are marked `invalid` (incomplete artifact bundle) rather than `completed`.
- **Zero existing files deleted or overwritten.** All legacy v2 and v3 outputs remain intact.

---

## 2. Authoritative v3 Artifacts vs. Legacy v2 Artifacts

### Authoritative v3 (use for journal upgrade)

| Category | Authoritative Path | Notes |
|---|---|---|
| Training config | `configs/config_v3.yaml` (identical to `PaperRuns/config_v3.yaml`) | SHA-256 `70a193c3c04508f2159d09d86044bed22bf71b9ceba3507187d25e6b89d28cf6` |
| Split & preprocessors | `research_upgrade/phase1/preprocessors/` (mirrored identically in `PaperRuns/research_upgrade/phase1/preprocessors/`) | `split_indices.json`, `scaler_params.json`, `class_map.json` |
| Dataset tensor cache | `data/processed/dataset.npz` | Shared raw tensor source; v3 indices exclude 67 guard-band clips |
| Phase 3 HGN ablation (seed 42) | `research_upgrade/phase3/checkpoints/{HGN-0..HGN-5,Full_MATSNet_v3}.pt`, `research_upgrade/phase3/learning_curves/*_history.csv`, `research_upgrade/phase3/hgn_ablation_results.csv` | Authoritative HGN progression (`HGN-0` to `HGN-5`) |
| Phase 3 arch ablations (seed 42) | `PaperRuns/runs/{No_Transformer,No_MSR_Blocks,Plain_Conv,Mean_Pool,E1_No_Aug,E2_No_LS,E3_No_Aug_No_LS}/`, `PaperRuns/research_upgrade/phase3/architecture_ablation_results.csv` | Newer complete 9-row table (supersedes 2-row file in `research_upgrade/phase3/`) |
| Phase 4 baselines (seed 42) | `research_upgrade/phase4/checkpoints/{raw_tcnn_matched,hgn_tcnn_matched}.pt` + `PaperRuns/runs/{raw_transformer_matched,hgn_transformer_matched,raw_bilstm_matched,raw_bigru_matched,motion_transformer_adapted,skeleton_gcn_adapted}/` + `PaperRuns/research_upgrade/phase4/baseline_comparison_v3.csv` | Newer complete 8-row table (supersedes 2-row file in `research_upgrade/phase4/`) |
| Phase 5 multi-seed HGN-5 | `PaperRuns/runs/HGN-5_seed{21,63,84,105}/` + `research_upgrade/phase3/checkpoints/HGN-5.pt` (seed 42) + `PaperRuns/research_upgrade/phase5/multiseed_results.csv` | Authoritative 5-seed table (supersedes stale `research_upgrade/phase5/multiseed_results.csv`) |
| Phase 7 refresh outputs | `PaperRuns/research_upgrade/phase7_refresh/` & `research_upgrade/phase7_refresh/` | Generated manuscript tables/figures |

### Legacy v2 (outdated for journal claims — preserved untouched)

| Category | Legacy Path | Reason Outdated |
|---|---|---|
| Config | `configs/config.yaml` | Uses `take_block_group` without guard band, `mirror_prob=0.5`, `max_epochs=50` |
| Split & preprocessors | `saved_models/preprocessors/` | `train=2343, val=505, test=499` (retains 67 boundary clips; 8 adjacent-take NN cases, 1.6% leakage rate) |
| Checkpoints | `saved_models/baselines/`, `saved_models/proposed/`, `saved_models/ablations/` | Trained on v2 split without guard band and with horizontal mirroring enabled |
| Experiment CSVs/plots | `experiments/` | Generated from v2 split/models |
| Stale v3 mirrors | `research_upgrade/phase4/baseline_comparison_v3.csv` (2 rows), `research_upgrade/phase5/multiseed_results.csv` (4 rows marked `configured_not_run`) | Superseded by `PaperRuns/research_upgrade/` tables |

---

## 3. Dataset Split, Label Mapping, Preprocessing & Policy Verification

| Check | Result | Verified Value / SHA-256 |
|---|---|---|
| `configs/config_v3.yaml` == `PaperRuns/config_v3.yaml` | PASS | `70a193c3c04508f2159d09d86044bed22bf71b9ceba3507187d25e6b89d28cf6` |
| `split_indices.json` parity (`research_upgrade` vs `PaperRuns`) | PASS | `422e828074247ea9f827cfa05684412510c38f4f72fe5b1a599db9a6584348d5` |
| `scaler_params.json` parity (`research_upgrade` vs `PaperRuns`) | PASS | `821ed07c033896bff0d074c7515a452996b83c95d2f2dea50ff2f618e10c6b21` |
| `class_map.json` parity (`research_upgrade` vs `PaperRuns`) | PASS | `117d1d6d8cce09bbfdae7799443c973bab94ac0b4f4456c234613dc60936ea99` |
| v3 split counts | PASS | train=2,276 · validation=505 · test=499 · unique total=3,280 (67 guard-band clips purged from v2 train=2,343) |
| v3 split overlap | PASS | train∩val=0, train∩test=0, val∩test=0 |
| Adjacent-take NN leakage | PASS | `random_stratified`: 10.14% · `v2_take_block_group`: 1.60% (8 cases) · `v3_contiguous_block_guard`: **0.00%** (0 cases) |
| Class mapping parity | PASS | 67 classes (`v2 == v3` exact list match) |
| `dataset.npz` shapes & finiteness | PASS | `X`: (3347, 60, 126) float32 finite · `mobile_data_X`: (2236, 60, 126) 67 classes finite · `webcam_data_X`: (1219, 60, 126) 61 classes finite |
| Train-only StandardScaler | PASS | `n_features_in=126`, `n_samples_seen=136,560` (= 2,276 × 60 frames) |
| Training policy (`training_v3`) | PASS | AdamW (`lr=0.001`, `wd=1e-4`), batch 32, `max_epochs=80`, patience 12, `monitor=val_macro_f1`, `ReduceLROnPlateau(0.5, patience=4)`, `clip_norm=5.0`, `label_smoothing=0.1`, temperature calibration on val |
| Augmentation policy (`augmentation_v3`) | PASS | `mirror_prob=0.0` (strictly excludes `left_hand`), rotation ±15°, scale [0.85, 1.15], translate 0.08, time_crop 0.12, jitter 0.003, time_mask_prob 0.3 / 8 frames |

> **Minor schema note:** In `research_upgrade/phase1/preprocessors/split_indices.json`, the metadata field `guard_purged_count` is not stored directly (`None` when queried), though `dataset_summary.json` records `v3_guard_purged_count: 67` and the index count difference confirms `2343 - 2276 = 67`.

---

## 4. Verification of Seed-42 Core Comparison Models

| Model | Tag | Seed | Checkpoint | SHA-256 (12) | Val F1 | Test F1 | Mobile F1 | Webcam F1 | XDev F1 | History | Preds NPZ | Strict Status |
|---|---|---|---|---|---:|---:|---:|---:|---:|---|---|---|
| Raw Temporal CNN | `raw_tcnn_matched` | 42 | `research_upgrade/phase4/checkpoints/raw_tcnn_matched.pt` | `c44782b8e2eb` | 0.9979 | 0.9931 | 0.5254 | 0.8381 | 0.6818 | Missing | Missing | `invalid` (ckpt+metrics OK) |
| HGN-5 Temporal CNN | `hgn_tcnn_matched` | 42 | `research_upgrade/phase4/checkpoints/hgn_tcnn_matched.pt` | `80e2980e1239` | 0.9956 | 0.9914 | 0.7994 | 0.8537 | 0.8265 | Missing | Missing | `invalid` (ckpt+metrics OK) |
| Raw Transformer | `raw_transformer_matched` | 42 | `PaperRuns/runs/raw_transformer_matched/20261227_105914_632349/raw_transformer_matched.pt` | `3a545184464b` | 1.0000 | 0.9913 | 0.6215 | 0.8437 | 0.7326 | Missing | Missing | `invalid` (ckpt+metrics OK) |
| HGN-5 Transformer | `hgn_transformer_matched` | 42 | `PaperRuns/runs/hgn_transformer_matched/20261227_110341_247833/hgn_transformer_matched.pt` | `d904bce83c2e` | 0.9936 | 0.9889 | 0.7605 | 0.8461 | 0.8033 | Missing | Missing | `invalid` (ckpt+metrics OK) |
| MATS-Net HGN-4 | `HGN-4` | 42 | `research_upgrade/phase3/checkpoints/HGN-4.pt` | `9b94b04f37a6` | 0.9947 | 0.9824 | 0.8519 | 0.9040 | 0.8779 | Present | Missing | `invalid` (missing preds) |

All 5 checkpoints loaded with `bad=0` non-finite tensors and exact SHA-256 matches against their authoritative CSV rows.

---

## 5. Verification of Five-Seed MATS-Net HGN-5 Experiments

| Seed | Checkpoint Path | SHA-256 (12) | Best Ep | Temp | Train Time (s) | Val F1 | Test F1 | Mobile F1 | Webcam F1 | XDev F1 | History | Preds NPZ | Strict Status |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| 21 | `PaperRuns/runs/HGN-5_seed21/20261227_113241_285300/HGN-5_seed21.pt` | `33932de0d29e` | 5 | 0.6515 | 137.6 | 0.9939 | 0.9940 | 0.7788 | 0.8391 | 0.8090 | Present | Valid | `completed` |
| 42 | `research_upgrade/phase3/checkpoints/HGN-5.pt` | `f74c53a5f2d7` | 6 | 0.6937 | 165.9 | 0.9900 | 0.9806 | 0.7949 | 0.8854 | 0.8401 | Present | Missing | `invalid` (missing preds) |
| 63 | `PaperRuns/runs/HGN-5_seed63/20261227_113505_734325/HGN-5_seed63.pt` | `78fdfbfed104` | 4 | 0.5436 | 132.2 | 0.9939 | 0.9889 | 0.8147 | 0.8625 | 0.8386 | Present | Valid | `completed` |
| 84 | `PaperRuns/runs/HGN-5_seed84/20261227_113724_800929/HGN-5_seed84.pt` | `11f2a6125678` | 3 | 0.5000 | 122.2 | 0.9942 | 0.9775 | 0.7784 | 0.8561 | 0.8173 | Present | Valid | `completed` |
| 105 | `PaperRuns/runs/HGN-5_seed105/20261227_113933_970614/HGN-5_seed105.pt` | `20abd6b3fa9c` | 9 | 0.6162 | 10973.4* | 0.9939 | 0.9955 | 0.8467 | 0.8908 | 0.8687 | Present | Valid | `completed` |

\* `HGN-5_seed105` reports `train_time_s = 10973.4` (~3.05 hours) versus `122–166 s` for the other four seeds, consistent with wall-clock suspension/sleep during the run; its checkpoint, learning curve, `predictions.npz`, and metrics are fully intact and valid.

**Prediction NPZ verification (all 4 files):**
- `test_prob`: shape `(499, 67)`, all finite, row sums `[1.0000, 1.0000]`
- `mobile_prob`: shape `(2236, 67)`, all finite, row sums `[1.0000, 1.0000]`
- `webcam_prob`: shape `(1219, 67)`, all finite, row sums `[1.0000, 1.0000]`

**CSV provenance gap:** In `PaperRuns/research_upgrade/phase5/multiseed_results.csv`, the `HGN-5_seed42` row has an empty `sha256` column; its checkpoint SHA-256 is verified directly as `f74c53a5f2d7731c99f644faaa3df61107f730e30ead5d5d4971a972ab6593a2` (`research_upgrade/phase3/checkpoints/HGN-5.pt`).

---

## 6. Verification of Other Authoritative v3 Checkpoints

All remaining checkpoints in `PaperRuns/runs/` and `research_upgrade/phase3/checkpoints/` passed `torch.load` and finite-tensor checks (`bad=0`):
- **Additional Phase 4 baselines (seed 42):** `raw_bilstm_matched`, `raw_bigru_matched`, `motion_transformer_adapted`, `skeleton_gcn_adapted` (all missing `history.csv` and `predictions.npz`).
- **HGN ablation variants (seed 42):** `HGN-0`, `HGN-1`, `HGN-2`, `HGN-3`, `Full_MATSNet_v3` (all have `history.csv`, missing `predictions.npz`).
- **Architecture ablation variants (seed 42):** `No_Transformer`, `No_MSR_Blocks`, `Plain_Conv`, `Mean_Pool`, `E1_No_Aug`, `E2_No_LS`, `E3_No_Aug_No_LS` (all have `history.csv`, missing `predictions.npz`).

---

## 7. Key Risks & Recommendations for Phase 2

1. **Backfill missing `predictions.npz` from existing verified seed-42 checkpoints** (`HGN-5`, `HGN-4`, `raw_tcnn_matched`, `hgn_tcnn_matched`, `raw_transformer_matched`, `hgn_transformer_matched`) via inference-only evaluation if you want paired bootstrap / McNemar tests without retraining seed 42.
2. **Train missing seeds (`21, 63, 84, 105`)** for the 5 remaining core models (`raw_tcnn`, `hgn_tcnn`, `raw_transformer`, `hgn_transformer`, `mats_hgn4`) — 20 runs total — using `journal_upgrade/run_experiment.py`.
3. **Sync documentation tables** only after Phase 2 completes, leaving `PaperRuns/` and `research_upgrade/` raw artifacts untouched for provenance.
