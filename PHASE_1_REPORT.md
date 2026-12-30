# Phase 1 Report — Sign2Voice-PK Journal Research Upgrade

**Date:** 2026-12-29  
**Phase:** Phase 1 only (Audit, Validation, Completion Protocol & Resumable Runner)  
**Training executed:** None (Phase 2 has **not** been started)

---

## 1. Deliverables Created

1. [`RESEARCH_VALIDATION_AUDIT.md`](file:///d:/University%20work/7th%20semester/ANN%20and%20DL/ANN%20project%20final/Sign2Voice_Final/RESEARCH_VALIDATION_AUDIT.md) — Full audit separating authoritative v3 artifacts from legacy v2 outputs, confirming split/config/preprocessor SHA-256 parity, and verifying all 24 v3 checkpoints.
2. [`EXPERIMENT_REGISTRY.csv`](file:///d:/University%20work/7th%20semester/ANN%20and%20DL/ANN%20project%20final/Sign2Voice_Final/EXPERIMENT_REGISTRY.csv) — Strict artifact-verified registry covering the 30 core matrix runs (6 models × 5 seeds) plus 16 auxiliary v3 baseline/ablation runs (46 rows total).
3. [`RESEARCH_COMPLETION_PROTOCOL.md`](file:///d:/University%20work/7th%20semester/ANN%20and%20DL/ANN%20project%20final/Sign2Voice_Final/RESEARCH_COMPLETION_PROTOCOL.md) — Formal completion rules distinguishing `completed`, `pending`, `running`, `failed`, and `invalid`, enforcing the 5-artifact rule.
4. [`journal_upgrade/run_experiment.py`](file:///d:/University%20work/7th%20semester/ANN%20and%20DL/ANN%20project%20final/Sign2Voice_Final/journal_upgrade/run_experiment.py) — Single-model, independent-seed resumable runner with locked v3 split fingerprinting, per-epoch `resume_state.pt`, automatic checkpoint validation, `--dry-run`, `--validate-only`, and `--status` modes.

---

## 2. Verified Completed vs. Incomplete vs. Pending Experiments

### Strictly `completed` (all 5 required artifacts verified on disk): **4 / 30 core runs**
- `MATS-Net HGN-5` seed `21` — `PaperRuns/runs/HGN-5_seed21/20261227_113241_285300/` (XDev F1: `0.8090`)
- `MATS-Net HGN-5` seed `63` — `PaperRuns/runs/HGN-5_seed63/20261227_113505_734325/` (XDev F1: `0.8386`)
- `MATS-Net HGN-5` seed `84` — `PaperRuns/runs/HGN-5_seed84/20261227_113724_800929/` (XDev F1: `0.8173`)
- `MATS-Net HGN-5` seed `105` — `PaperRuns/runs/HGN-5_seed105/20261227_113933_970614/` (XDev F1: `0.8687`)

### Checkpoint & metrics verified, but `invalid` under strict 5-artifact rule: **6 / 30 core runs**
*(Can be promoted without retraining once missing `predictions.npz` / `history.csv` policy is decided)*
- `MATS-Net HGN-5` seed `42` — valid checkpoint (`research_upgrade/phase3/checkpoints/HGN-5.pt`), history, config, metrics; **missing `predictions.npz`**.
- `MATS-Net HGN-4` seed `42` — valid checkpoint (`research_upgrade/phase3/checkpoints/HGN-4.pt`), history, config, metrics; **missing `predictions.npz`**.
- `Raw Temporal CNN` seed `42` — valid checkpoint (`research_upgrade/phase4/checkpoints/raw_tcnn_matched.pt`), config, metrics; **missing `history.csv` & `predictions.npz`**.
- `HGN-5 Temporal CNN` seed `42` — valid checkpoint (`research_upgrade/phase4/checkpoints/hgn_tcnn_matched.pt`), config, metrics; **missing `history.csv` & `predictions.npz`**.
- `Raw Transformer` seed `42` — valid checkpoint (`PaperRuns/runs/raw_transformer_matched/20261227_105914_632349/raw_transformer_matched.pt`), config, metrics; **missing `history.csv` & `predictions.npz`**.
- `HGN-5 Transformer` seed `42` — valid checkpoint (`PaperRuns/runs/hgn_transformer_matched/20261227_110341_247833/hgn_transformer_matched.pt`), config, metrics; **missing `history.csv` & `predictions.npz`**.

### `pending` (not yet executed): **20 / 30 core runs**
- `raw_tcnn`: seeds `21, 63, 84, 105`
- `hgn_tcnn`: seeds `21, 63, 84, 105`
- `raw_transformer`: seeds `21, 63, 84, 105`
- `hgn_transformer`: seeds `21, 63, 84, 105`
- `mats_hgn4`: seeds `21, 63, 84, 105`

---

## 3. Executable Commands (Ready for Phase 2 — Not Run)

```powershell
# Quick verification & status (safe, no training)
python journal_upgrade/run_experiment.py --list-models
python journal_upgrade/run_experiment.py --status
python journal_upgrade/run_experiment.py --model raw_tcnn --seed 21 --dry-run

# Phase 2 training commands (one model, one seed per invocation; auto-resumes if interrupted)
# Raw Temporal CNN
python journal_upgrade/run_experiment.py --model raw_tcnn --seed 21
python journal_upgrade/run_experiment.py --model raw_tcnn --seed 63
python journal_upgrade/run_experiment.py --model raw_tcnn --seed 84
python journal_upgrade/run_experiment.py --model raw_tcnn --seed 105

# HGN-5 Temporal CNN
python journal_upgrade/run_experiment.py --model hgn_tcnn --seed 21
python journal_upgrade/run_experiment.py --model hgn_tcnn --seed 63
python journal_upgrade/run_experiment.py --model hgn_tcnn --seed 84
python journal_upgrade/run_experiment.py --model hgn_tcnn --seed 105

# Raw Transformer
python journal_upgrade/run_experiment.py --model raw_transformer --seed 21
python journal_upgrade/run_experiment.py --model raw_transformer --seed 63
python journal_upgrade/run_experiment.py --model raw_transformer --seed 84
python journal_upgrade/run_experiment.py --model raw_transformer --seed 105

# HGN-5 Transformer
python journal_upgrade/run_experiment.py --model hgn_transformer --seed 21
python journal_upgrade/run_experiment.py --model hgn_transformer --seed 63
python journal_upgrade/run_experiment.py --model hgn_transformer --seed 84
python journal_upgrade/run_experiment.py --model hgn_transformer --seed 105

# MATS-Net HGN-4
python journal_upgrade/run_experiment.py --model mats_hgn4 --seed 21
python journal_upgrade/run_experiment.py --model mats_hgn4 --seed 63
python journal_upgrade/run_experiment.py --model mats_hgn4 --seed 84
python journal_upgrade/run_experiment.py --model mats_hgn4 --seed 105
```

---

## 4. Phase 1 Completion Checklist

- [x] Existing five-seed HGN-5 experiments verified (all 5 checkpoints & metrics confirmed; 4/5 have full 5-artifact bundle including `predictions.npz`, seed 42 missing `predictions.npz`).
- [x] Dataset split remains unchanged (`contiguous_take_block_guard`, `2276 / 505 / 499`, zero overlap, SHA-256 locked).
- [x] Experiment registry created (`EXPERIMENT_REGISTRY.csv`, 46 rows).
- [x] Training commands are available (`journal_upgrade/run_experiment.py`, dry-run tested).
- [x] No existing results have been deleted or modified.
