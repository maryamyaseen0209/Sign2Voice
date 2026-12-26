# Dataset Audit — Sign2Voice-PK

> **Audit Scope**: Verification of `src/data_pipeline.py`, `configs/config.yaml`, `experiments/dataset_summary.json`, `experiments/data_manifest.csv`, `saved_models/preprocessors/{class_map.json,split_indices.json,split_assignments.csv,scaler.pkl}`, and `data/processed/dataset.npz`.

---

## 1. Dataset Accounting Reconciliation (7,097 -> 6,802) — VERIFIED

Direct inspection of `experiments/data_manifest.csv` (7,097 rows) and `data/processed/dataset.npz` reconciles every clip:

| Stage / Category | `laptop_data` | `mobile_data` | `webcam_data` | Total | Source |
|---|---:|---:|---:|---:|---|
| **Original clips read** | 3,455 | 2,381 | 1,261 | **7,097** | `data_manifest.csv` |
| Excluded: `entirely zero (no hand detected)` | -48 | -34 | -21 | **-103** | `data_manifest.csv` |
| Excluded: `class below minimum sample count` (<20 in primary) | -21 | -17 | -3 | **-41** | `data_manifest.csv` |
| Excluded: `placeholder class excluded by config` (`test_word`) | -28 | 0 | -3 | **-31** | `data_manifest.csv` |
| Excluded: `shorter than 15 frames` | -11 | 0 | -3 | **-14** | `data_manifest.csv` |
| **Total manifest exclusions** | **-108** | **-51** | **-30** | **-189** | `103+41+31+14 = 189` |
| **Clips marked `kept` in `data_manifest.csv`** | **3,347** | **2,330** | **1,231** | **6,908** | `7,097 - 189 = 6,908` |
| Dropped at `dataset.npz` build (not in 67 primary `label_key`s) | 0 | **-94** | **-12** | **-106** | `src/data_pipeline.py:230` |
| **Clips actually evaluated (`dataset.npz`)** | **3,347** | **2,236** | **1,219** | **6,802** | `dataset_summary.json` |

### Exact Breakdown of the 106 Un-evaluated `kept` External Clips
In `src/data_pipeline.py:230`, external subsets are filtered with `manifest.label_key.isin(keys)` where `keys` are the 67 classes present in `laptop_data`:
- **`mobile_data` (94 clips)**: `come` (33), `give` (30), `want` (31) — valid kept clips in `mobile_data` that have no corresponding class in `laptop_data`.
- **`webcam_data` (12 clips)**: `test2` (12) — an apparent publisher placeholder class (4 zero-hand and 1 short `test2` clip were excluded earlier, leaving 12 `kept` in `data_manifest.csv`). Note that `configs/config.yaml` only lists `exclude_labels: [test_word]`, not `test2`.

**Defect**: `data_manifest.csv` marks these 106 clips as `status == "kept"` with an empty `reason`, creating an apparent 106-clip discrepancy between `data_manifest.csv` (6,908 kept) and `dataset_summary.json` / `dataset.npz` (6,802 evaluated).

---

## 2. Class Mappings & Preprocessing Consistency — VERIFIED

- **Classes**: `67` classes in `saved_models/preprocessors/class_map.json` (`0..66`), sorted by `normalise_label(label)` (lowercased alphanumeric).
- **Consistency**: `dataset.npz` (`y`, `mobile_data_y`, `webcam_data_y`), `split_assignments.csv`, and all 10 checkpoints (`ck["class_names"]` / `ck["num_classes"] == 67`) use the same 67-class mapping.
- **Resampling**: Linear temporal interpolation (`src/utils.py:68-74`) to `T = 60` frames, `F = 126` features (`2 hands x 21 landmarks x (x, y, z)`).
- **Scaler**: `StandardScaler` in `saved_models/preprocessors/scaler.pkl` fitted on training frames only (`2343 * 60 = 140,580` frames), `n_features_in_ = 126`. Unpickled cleanly under `scikit-learn==1.9.1` in this environment without version warnings (note: `scaler.__dict__` has no `_sklearn_version` attribute).

---

## 3. Split Integrity & Leakage Analysis — VERIFIED

- **Split counts (`laptop_data`, 3,347 clips, 670 take-blocks of size 5)**:
  - `train`: `2,343` clips (`469` blocks, 70.00%)
  - `validation`: `505` clips (`101` blocks, 15.09%)
  - `test`: `499` clips (`100` blocks, 14.91%)
  - `group_overlap_between_splits`: `0` (verified in `src/data_pipeline.py:201-202` and `dataset_summary.json`).
- **Adjacent-Take Boundary Leakage (`1.60%`)**:
  - `experiments/split_leakage_check.csv` reports `nn_is_adjacent_take_rate = 0.016032` (`1.6%`, ~8 of 499 test clips) under `take-block group` vs `0.101392` (`10.1%`) under random stratified split.
  - **Root cause (verified in `src/data_pipeline.py:99-139`)**: Consecutive takes are partitioned into blocks of 5 (`takes // 5`), and blocks are shuffled independently per class. Thus, block `b` (e.g., takes `0..4`) can be assigned to `train` while block `b+1` (takes `5..9`) is assigned to `test`. Take `4` (train) and take `5` (test) have `|take_tr - take_te| = 1`, which triggers `adjacent = same & (|takes[nn] - takes[te]| <= 1)`.
  - **Signer-independence caveat**: The dataset has no signer ID metadata in `data_manifest.csv` or `split_assignments.csv`; `take_block_group_split` reduces temporal near-duplicate leakage across consecutive takes, **not** signer-independent generalisation.

---

## 4. Augmentation & Handedness Findings — VERIFIED

1. **Mirror Augmentation Violates Label Semantics (`src/train_proposed.py:51-53`)**:
   - `LandmarkAugmenter.__call__` applies `h[..., 0] = 1.0 - h[..., 0]` and swaps hand slots `h, present = h[:, ::-1], present[:, ::-1]` with `mirror_prob = 0.5`.
   - `class_map.json` contains `left_hand` (ID 44) and other potentially handedness-sensitive PSL signs. Flipping `x` and swapping hand slots turns a left-hand sign into a right-hand sign while keeping the `left_hand` label.
   - **Observed correlation**: In `experiments/lab4_failure_audit.csv` (Case 4), MATS-Net misclassifies `15/31` `left_hand` clips on `mobile_data` as `hello` (and `2/20` on `webcam_data`).
2. **Temporal Crop Interpolation Across Missing Hands (`src/train_proposed.py:70-71`)**:
   - `both = (np.abs(out[lo]).sum(1, keepdims=True) > 0) & (np.abs(out[hi]).sum(1, keepdims=True) > 0)` checks all 126 coordinates together. If hand 0 is present at `lo` and absent at `hi` while hand 1 is present at both, hand 0 is linearly interpolated toward `0.0` instead of snapping to the nearest valid frame.

---

## 5. Priority-Ranked Dataset Defects & Recommendations

1. **[High]** Disable or class-filter horizontal mirroring in `LandmarkAugmenter` (exclude handedness-sensitive classes like `left_hand`, or test mirror-off vs mirror-on).
2. **[High]** Clearly document that `take_block_group_split` is a **within-session/within-dataset take-block split**, not a signer-independent split, and optionally add a buffer/guard take between train and test blocks to eliminate the 1.6% boundary adjacency.
3. **[Medium]** Explicitly mark the 106 out-of-vocabulary external clips (`come`, `give`, `want`, `test2`) in `data_manifest.csv` (e.g., `status = "excluded"`, `reason = "class not in primary vocabulary"`), and add `test2` to `exclude_labels`.
4. **[Medium]** Fix per-hand presence masking during `time_crop` interpolation in `LandmarkAugmenter`.
5. **[Suspected]** Audit `mobile_data` `toothpaste` / `toothbrush` recordings in the raw dataset for publisher label-swap noise (`32/32` `toothpaste` -> `toothbrush` and `22/31` `toothbrush` -> `toothpaste` in `lab4_failure_audit.csv`).
