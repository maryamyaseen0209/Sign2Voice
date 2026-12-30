# Reproducibility Guide (Journal Package)

- **Dataset:** `mohibkhansherwani/DynamicWordLevelPakistanSignLanguageDataset` @ pinned revision `1ba8b9fc58ad01431e50031fe3fe31e4d01f689d` (`PakistanSignLanguageDatasetV2.zip`).
- **Locked v3 config & split SHA-256:**
  - `configs/config_v3.yaml` == `PaperRuns/config_v3.yaml`: `70a193c3c04508f2159d09d86044bed22bf71b9ceba3507187d25e6b89d28cf6`
  - `split_indices.json`: `422e828074247ea9f827cfa05684412510c38f4f72fe5b1a599db9a6584348d5`
  - `scaler_params.json`: `821ed07c033896bff0d074c7515a452996b83c95d2f2dea50ff2f618e10c6b21`
  - `class_map.json`: `117d1d6d8cce09bbfdae7799443c973bab94ac0b4f4456c234613dc60936ea99`
- **Verified environment:** Windows 11, AMD64 (6 PyTorch CPU threads, `CUDA=False`), Python `3.13.17`, PyTorch `2.15.0+cpu`, NumPy `2.5.4`, Pandas `3.1.2`, SciPy `1.18.1`, scikit-learn `1.9.1`, Matplotlib `3.11.2`.
- **Integrity tests:** `pytest tests/test_journal_integrity.py -v` → **`8 passed in 8.77s`**.
- **Self-contained package checksums:** [`ARTIFACT_MANIFEST.csv`](ARTIFACT_MANIFEST.csv).
- **Full CLI reproduction steps:** See repository root [`../REPRODUCIBILITY_GUIDE.md`](../REPRODUCIBILITY_GUIDE.md).
