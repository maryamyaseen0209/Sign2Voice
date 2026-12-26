# Research Reproducibility Specification — Sign2Voice-PK (`v2.0` & `v3.0`)

1. **Dataset Version & Provenance**:
   - Hugging Face repo: `mohibkhansherwani/DynamicWordLevelPakistanSignLanguageDataset`
   - Pinned Git revision: `1ba8b9fc58ad01431e50031fe3fe31e4d01f689d` (`PakistanSignLanguageDatasetV2.zip`)
   - Total original clips: `7,097` (`3,455` `laptop_data`, `2,381` `mobile_data`, `1,261` `webcam_data`).
2. **Class Mapping**:
   - `67` PSL word classes (`0..66`), sorted by `normalise_label(label)`. Stored in `saved_models/preprocessors/class_map.json` and `research_upgrade/phase1/preprocessors/class_map.json`.
   - `webcam_data` covers `61` of the `67` classes (omitting `doctor`, `help`, `hungry`, `need`, `where`, `who`).
3. **Preprocessing**:
   - Linear temporal resampling to `T = 60` frames, `F = 126` features (`2 hands x 21 MediaPipe landmarks x (x, y, z)`).
   - `StandardScaler` fitted strictly on training frames only (`scaler.pkl` + `research_upgrade/phase1/preprocessors/scaler_params.json`).
4. **Split Construction**:
   - `v2.0`: `take_block_group` (`block_size=5`, `7` train blocks / `3` val+test blocks, `seed=42`) -> `2,343` train / `505` val / `499` test (`1.60%` adjacent-take boundary NN rate).
   - `v3.0`: `contiguous_take_block_guard` (`block_size=5`, `7` contiguous train blocks `0..6`, `guard_takes=1` purging `67` boundary takes) -> `2,276` train / `505` val / `499` test (`0.00%` adjacent-take boundary NN rate, `0` group overlap, `0` duplicate overlap).
5. **Architecture Configurations**:
   - `v2.0`: `TemporalCNN` (`139,715`), `BiLSTM` (`692,931`), `BiGRU` (`528,067`), `TransformerEncoderClassifier` (`429,123`), `MATSNet` (`398,820`).
   - `v3.0`: `MATSNetV3` (`HGN-0`..`HGN-5`, `398,820` for `HGN-5`), `HGNWrappedModel(TemporalCNN)` (`193,475`), `MotionTransformerAdapted`, `SkeletonGCNAdapted`.
6. **Hyperparameters**:
   - `v2.0` baselines: `AdamW (lr=1e-3, wd=1e-4)`, `batch=32`, `max_epochs=50`, `patience=8`, `CrossEntropyLoss()`.
   - `v2.0` MATS-Net & `v3.0` matched: `AdamW (lr=1e-3, wd=1e-4)`, `batch=32`, `max_epochs=80`, `patience=12`, `ReduceLROnPlateau (factor=0.5, patience=4)`, `grad_clip=5.0`, `label_smoothing=0.1`, validation-fitted temperature scaling ($T \in [0.5, 2.0]$).
7. **Random Seeds**:
   - Primary seed `42` (`v2.0` and `v3.0`). Multi-seed runner (`src/multiseed_cv_v3.py`) configures seeds `[21, 42, 63, 84, 105]`.
8. **Software Versions (Inspection Environment)**:
   - `Python 3.13.17`, `torch==2.15.0+cpu` (`v2.0` checkpoints trained on `2.15.0+cu132`), `numpy==2.5.4`, `pandas==3.1.2`, `scikit-learn==1.9.1`, `pytest==9.1.1`. (`Flask==3.1.3` required by `web/app.py` was not installed in the active environment).
9. **Training & Evaluation Procedures**:
   - Best checkpoint selected by `val_macro_f1`; test and external sets never used for model selection or temperature fitting.
   - `v3.0` augmentation (`LandmarkAugmenterV3`) disables horizontal mirroring by default (`mirror_prob: 0.0`, `left_hand` excluded) and fixes per-hand presence masking during `time_crop`.
10. **Checkpoint SHA-256 Hashes**:
    - `v2.0` (`saved_models/weights_manifest.json`):
      - `baseline_1_temporal_cnn_best.pt`: `0a348d0ca27ff460f9152026f488dde429ef3eef89257a487d9ad00ba0f4110b`
      - `baseline_2_bilstm_best.pt`: `6ad15669f8587dd2f3242bc09a963e72fb6a31b678e9f585057af6b86ebf0fe1`
      - `baseline_3_bigru_best.pt`: `03a30e99295f5a29c562312de1eea4a21979f7ea5f84c8f82afc7e794e859efb`
      - `baseline_4_transformer_best.pt`: `a0d40ed44f5f530124f798be2e36b9d00320d7eeb52dc37735eedcbf1e000b01`
      - `best_model.pt` (`v2.0 MATS-Net`): `d5c6f22cab431b46e675fadb3818853be53b0d091fb6067dd4a972e01956119a`
    - `v3.0` (executed):
      - `research_upgrade/phase3/checkpoints/HGN-5.pt`: `f74c53a5f2d7731c99f644faaa3df61107f730e30ead5d5d4971a972ab6593a2`
      - `research_upgrade/phase4/checkpoints/raw_tcnn_matched.pt`: `c44782b8e2eba64ca334ba88a07fb1fa49163b66d174e39ca77e6d05ed7df542`
      - `research_upgrade/phase4/checkpoints/hgn_tcnn_matched.pt`: `80e2980e12390121d6c6547a09fe99e9db158b3c82ac64c905281a4ec4d49955`
11. **Known Limitations**:
    - No signer IDs in dataset metadata (cannot claim signer-independent recognition).
    - Non-causal clip-level HGN statistics (requires full 60-frame window).
    - HGN vulnerability to single-joint masking of `WRIST` / `MIDDLE_MCP`.
    - Several CPU-expensive Phase 3/4/5 runs (`HGN-0`..`HGN-4`, architectural ablations, seeds `21, 63, 84, 105`) are implemented and tested but pending GPU batch execution.
