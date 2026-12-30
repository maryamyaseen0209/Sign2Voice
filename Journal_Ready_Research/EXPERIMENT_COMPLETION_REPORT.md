# Experiment Completion Report — All 20 Planned New Runs (Phase 8 Audit)

**Independent Audit Result:** **`20 / 20`** planned new training runs from Phases 2–4 passed full 6-artifact verification (`checkpoint.pt`, `config.json`, `history.csv`, `train.log`, `predictions.npz`, `metrics.json`) with **`0` failed**, **`0` missing**, and **`max_prob_repro_diff = 0.00000000`** on every run.

## 1. Verified List of All 20 Planned New Training Runs

| # | Experiment ID | Phase | Status | All 6 Artifacts | Mobile F1 | Webcam F1 | XDev F1 | Checkpoint Path | Predictions Path |
|---:|---|---|---|---|---:|---:|---:|---|---|
| 1 | `raw_tcnn_s21` | Phase 2 | `completed` | PASS | 0.5128 | 0.8208 | 0.6668 | `journal_upgrade/runs/raw_tcnn/seed_21/checkpoint.pt` | `journal_upgrade/runs/raw_tcnn/seed_21/predictions.npz` |
| 2 | `raw_tcnn_s63` | Phase 2 | `completed` | PASS | 0.5637 | 0.8089 | 0.6863 | `journal_upgrade/runs/raw_tcnn/seed_63/checkpoint.pt` | `journal_upgrade/runs/raw_tcnn/seed_63/predictions.npz` |
| 3 | `raw_tcnn_s84` | Phase 2 | `completed` | PASS | 0.5695 | 0.8460 | 0.7078 | `journal_upgrade/runs/raw_tcnn/seed_84/checkpoint.pt` | `journal_upgrade/runs/raw_tcnn/seed_84/predictions.npz` |
| 4 | `raw_tcnn_s105` | Phase 2 | `completed` | PASS | 0.5642 | 0.8189 | 0.6916 | `journal_upgrade/runs/raw_tcnn/seed_105/checkpoint.pt` | `journal_upgrade/runs/raw_tcnn/seed_105/predictions.npz` |
| 5 | `hgn_tcnn_s21` | Phase 2 | `completed` | PASS | 0.7531 | 0.8308 | 0.7920 | `journal_upgrade/runs/hgn_tcnn/seed_21/checkpoint.pt` | `journal_upgrade/runs/hgn_tcnn/seed_21/predictions.npz` |
| 6 | `hgn_tcnn_s63` | Phase 2 | `completed` | PASS | 0.8122 | 0.8768 | 0.8445 | `journal_upgrade/runs/hgn_tcnn/seed_63/checkpoint.pt` | `journal_upgrade/runs/hgn_tcnn/seed_63/predictions.npz` |
| 7 | `hgn_tcnn_s84` | Phase 2 | `completed` | PASS | 0.8082 | 0.8712 | 0.8397 | `journal_upgrade/runs/hgn_tcnn/seed_84/checkpoint.pt` | `journal_upgrade/runs/hgn_tcnn/seed_84/predictions.npz` |
| 8 | `hgn_tcnn_s105` | Phase 2 | `completed` | PASS | 0.8126 | 0.8684 | 0.8405 | `journal_upgrade/runs/hgn_tcnn/seed_105/checkpoint.pt` | `journal_upgrade/runs/hgn_tcnn/seed_105/predictions.npz` |
| 9 | `raw_transformer_s21` | Phase 3 | `completed` | PASS | 0.6952 | 0.8721 | 0.7837 | `journal_upgrade/runs/raw_transformer/seed_21/checkpoint.pt` | `journal_upgrade/runs/raw_transformer/seed_21/predictions.npz` |
| 10 | `raw_transformer_s63` | Phase 3 | `completed` | PASS | 0.6132 | 0.8027 | 0.7080 | `journal_upgrade/runs/raw_transformer/seed_63/checkpoint.pt` | `journal_upgrade/runs/raw_transformer/seed_63/predictions.npz` |
| 11 | `raw_transformer_s84` | Phase 3 | `completed` | PASS | 0.6241 | 0.8511 | 0.7376 | `journal_upgrade/runs/raw_transformer/seed_84/checkpoint.pt` | `journal_upgrade/runs/raw_transformer/seed_84/predictions.npz` |
| 12 | `raw_transformer_s105` | Phase 3 | `completed` | PASS | 0.6183 | 0.8471 | 0.7327 | `journal_upgrade/runs/raw_transformer/seed_105/checkpoint.pt` | `journal_upgrade/runs/raw_transformer/seed_105/predictions.npz` |
| 13 | `hgn_transformer_s21` | Phase 3 | `completed` | PASS | 0.7562 | 0.8424 | 0.7993 | `journal_upgrade/runs/hgn_transformer/seed_21/checkpoint.pt` | `journal_upgrade/runs/hgn_transformer/seed_21/predictions.npz` |
| 14 | `hgn_transformer_s63` | Phase 3 | `completed` | PASS | 0.7461 | 0.8673 | 0.8067 | `journal_upgrade/runs/hgn_transformer/seed_63/checkpoint.pt` | `journal_upgrade/runs/hgn_transformer/seed_63/predictions.npz` |
| 15 | `hgn_transformer_s84` | Phase 3 | `completed` | PASS | 0.7578 | 0.8317 | 0.7947 | `journal_upgrade/runs/hgn_transformer/seed_84/checkpoint.pt` | `journal_upgrade/runs/hgn_transformer/seed_84/predictions.npz` |
| 16 | `hgn_transformer_s105` | Phase 3 | `completed` | PASS | 0.8317 | 0.8931 | 0.8624 | `journal_upgrade/runs/hgn_transformer/seed_105/checkpoint.pt` | `journal_upgrade/runs/hgn_transformer/seed_105/predictions.npz` |
| 17 | `mats_hgn4_s21` | Phase 4 | `completed` | PASS | 0.8806 | 0.9170 | 0.8988 | `journal_upgrade/runs/mats_hgn4/seed_21/checkpoint.pt` | `journal_upgrade/runs/mats_hgn4/seed_21/predictions.npz` |
| 18 | `mats_hgn4_s63` | Phase 4 | `completed` | PASS | 0.8367 | 0.8727 | 0.8547 | `journal_upgrade/runs/mats_hgn4/seed_63/checkpoint.pt` | `journal_upgrade/runs/mats_hgn4/seed_63/predictions.npz` |
| 19 | `mats_hgn4_s84` | Phase 4 | `completed` | PASS | 0.8389 | 0.8952 | 0.8671 | `journal_upgrade/runs/mats_hgn4/seed_84/checkpoint.pt` | `journal_upgrade/runs/mats_hgn4/seed_84/predictions.npz` |
| 20 | `mats_hgn4_s105` | Phase 4 | `completed` | PASS | 0.7893 | 0.8973 | 0.8433 | `journal_upgrade/runs/mats_hgn4/seed_105/checkpoint.pt` | `journal_upgrade/runs/mats_hgn4/seed_105/predictions.npz` |

## 2. Existing Core Matrix Runs (Accounted Honestly)

- **4 existing `PaperRuns` `HGN-5` runs (`mats_hgn5_s21, s63, s84, s105`):** Marked `completed` — verified checkpoints, histories, `environment.json`, `predictions.npz`, and `result.csv` (SHA-256 and metric parity confirmed by `pytest`).
- **6 reused seed-42 runs (`raw_tcnn_s42`, `hgn_tcnn_s42`, `raw_transformer_s42`, `hgn_transformer_s42`, `mats_hgn4_s42`, `mats_hgn5_s42`):** Remain labeled `invalid` in `EXPERIMENT_REGISTRY.csv` strictly under the anti-false-completion rule (missing original per-run `history.csv` for the 4 baselines; legacy path structure for `mats_hgn4_s42`/`mats_hgn5_s42`), **even though** all 6 checkpoints, metrics, and materialized `predictions.npz` files are verified intact on disk.
- **Optional Phase 6 capacity-matched controls (`raw_tcnn_wide`, `raw_transformer_wide`):** Listed explicitly as `proposed_not_run` (not executed, awaiting approval).
