# Phase 5 — Multi-Seed, Statistical & Robustness Evaluation Report

> **Version**: `3.0-phase5` (`src/eval_phase5_v3.py`, `src/multiseed_cv_v3.py`, `tests/test_phase5_v3.py`)  
> **Legacy Preservation**: All `v2.0` checkpoints and `experiments/*` remain untouched.

---

## 1. Cluster-Aware Bootstrap Statistical Analysis (`n_boot = 10,000`)

Resampling is performed over **recording take-block clusters** (`100` clusters on `test`, `474` on `mobile_data`, `244` on `webcam_data`) with `10,000` replicates (`research_upgrade/phase5/statistical_results.csv`):

| Model A | Model B | Eval Set | Macro-F1 A (95% CI) | Macro-F1 B | Diff (A - B) | Diff 95% CI | Paired `p` |
|---|---|---|---|---|---|---|---|
| `HGN-5_MATSNet_v3` | `Raw_TCNN_v3` | `test` (n=499) | `0.9806` `[0.9696, 0.9980]` | `0.9931` | `-0.0126` | `[-0.0246, 0.0081]` | `0.3430` |
| `HGN-5_MATSNet_v3` | `HGN_TCNN_v3` | `test` (n=499) | `0.9806` `[0.9696, 0.9980]` | `0.9914` | `-0.0108` | `[-0.0192, 0.0000]` | `0.0622` |
| `HGN-5_MATSNet_v3` | `Raw_TCNN_v3` | `mobile` (n=2236) | `0.7949` `[0.7692, 0.8079]` | `0.5254` | **`+0.2695`** | `[0.2467, 0.2955]` | **`0.0000`** |
| `HGN-5_MATSNet_v3` | `HGN_TCNN_v3` | `mobile` (n=2236) | `0.7949` `[0.7692, 0.8079]` | `0.7994` | `-0.0045` | `[-0.0213, 0.0131]` | `0.6354` |
| `HGN-5_MATSNet_v3` | `Raw_TCNN_v3` | `webcam` (n=1219) | `0.8854` `[0.8573, 0.9045]` | `0.8381` | **`+0.0473`** | `[0.0246, 0.0733]` | **`0.0008`** |
| `HGN-5_MATSNet_v3` | `HGN_TCNN_v3` | `webcam` (n=1219) | `0.8854` `[0.8573, 0.9045]` | `0.8537` | **`+0.0317`** | `[0.0107, 0.0529]` | **`0.0060`** |
| `v2_MATSNet` | `v2_Transformer` | `mobile` (n=2236) | `0.8913` | `0.5640` | **`+0.3273`** | `[0.3069, 0.3558]` | **`0.0000`** |
| `v2_MATSNet` | `v2_Transformer` | `webcam` (n=1219) | `0.9237` | `0.8040` | **`+0.1197`** | `[0.0954, 0.1545]` | **`0.0000`** |

---

## 2. Synthetic Robustness Evaluation (`test`, n=499, seed=42)

> **Important Distinction**: These are **synthetic perturbations** applied to `laptop_data` test clips, **not** real unseen-device recordings. Mirroring was excluded as a general perturbation.

- **Exact Invariance (Translation & Scale)**: Both `HGN-5_MATSNet_v3` (`0.9806`) and `HGN_TCNN_v3` (`0.9914`) are **100% invariant** across `translation` (`0.05–0.30`) and `scale` (`0.70–1.60`), while `Raw_TCNN_v3` drops to `0.8926` at `translation=0.30`.
- **Missing Frames (`50%` frames zeroed)**: `HGN-5_MATSNet_v3` (`0.9577`) and `HGN_TCNN_v3` (`0.9456`) strongly outperform `Raw_TCNN_v3` (`0.5421`).
- **Discovered Vulnerability (`landmark_mask`)**: Zeroing `2` individual joints per hand drops `HGN-5_MATSNet_v3` to `0.1200` and `HGN_TCNN_v3` to `0.1534` (vs `Raw_TCNN_v3` `0.6114`), because zeroing `WRIST` (0) or `MIDDLE_MCP` (9) corrupts wrist-centring and palm-length scaling in `HGN`.

Full table: `research_upgrade/phase5/robustness_results.csv` and `research_upgrade/phase5/figures/synthetic_robustness_spatial.png`.

---

## 3. Group-Aware Cross-Validation (`StratifiedGroupKFold`, 5 Folds)

Verified on `research_upgrade/phase1/split_assignments.csv` (`3,347` clips, `670` recording groups, `67` classes):
- Every fold has `669–670` validation clips (`134` groups) and `2,677–2,678` training clips (`536` groups).
- **Group overlap = `0`** in all 5 folds; **all `67/67` classes** are present in every fold (`cross_validation_results.csv`).
- *Caveat*: Recording groups represent consecutive 5-take blocks, not distinct signer identities.

---

## 4. Class-Wise Analysis & Multi-Seed Status

- Per-class reports and confusion matrices for `HGN-5_MATSNet_v3` on `test_67`, `mobile_67`, `mobile_61_common`, and `webcam_61` are saved in `research_upgrade/phase5/classwise/`.
- Top `mobile_data` confusions (`HGN5_mobile_top_confusions.csv`): `where -> bring` (44), `hello -> also` (34), `toothpaste -> toothbrush` (32), `thankyou -> also` (26), `garden -> bring` (20).
- **Multi-seed training (`[21, 42, 63, 84, 105]`)**: Seed `42` is executed (`0.9806` test, `0.8401` cross-device); seeds `21, 63, 84, 105` are implemented in `src/multiseed_cv_v3.py` (`python -m src.multiseed_cv_v3`) and marked `configured_not_run` in `multiseed_results.csv` due to CPU-only compute budget.
