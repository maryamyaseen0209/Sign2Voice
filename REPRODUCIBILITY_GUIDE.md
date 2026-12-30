# Reproducibility Guide — Sign2Voice-PK Journal Upgrade

## 1. Dataset Source & Pinned Revision
- **Hugging Face repo:** `mohibkhansherwani/DynamicWordLevelPakistanSignLanguageDataset`
- **Pinned revision:** `1ba8b9fc58ad01431e50031fe3fe31e4d01f689d`
- **Archive:** `PakistanSignLanguageDatasetV2.zip`
- **Cached tensors:** `data/processed/dataset.npz` (checksum recorded in [`ARTIFACT_MANIFEST.csv`](file:///d:/University%20work/7th%20semester/ANN%20and%20DL/ANN%20project%20final/Sign2Voice_Final/ARTIFACT_MANIFEST.csv))
- **Manifest:** `research_upgrade/phase1/dataset_manifest.csv` (7,097 original clips)

## 2. Locked v3 Split & Preprocessor Checksums
| Artifact | SHA-256 |
|---|---|
| `configs/config_v3.yaml` (== `PaperRuns/config_v3.yaml`) | `70a193c3c04508f2159d09d86044bed22bf71b9ceba3507187d25e6b89d28cf6` |
| `research_upgrade/phase1/preprocessors/split_indices.json` | `422e828074247ea9f827cfa05684412510c38f4f72fe5b1a599db9a6584348d5` |
| `research_upgrade/phase1/preprocessors/scaler_params.json` | `821ed07c033896bff0d074c7515a452996b83c95d2f2dea50ff2f618e10c6b21` |
| `research_upgrade/phase1/preprocessors/class_map.json` | `117d1d6d8cce09bbfdae7799443c973bab94ac0b4f4456c234613dc60936ea99` |

Split strategy: `contiguous_take_block_guard` (`block_size=5`, `train_blocks_per_class=7`, `guard_takes=1`, `purge_from=train`). Exact kept counts: `train=2,276`, `validation=505`, `test=499`, `mobile_data=2,236` (67 classes), `webcam_data=1,219` (61 classes).

## 3. Verified Environment & Hardware
Captured directly from `journal_upgrade/build_artifact_manifest.py`:
- **OS:** `Windows-11-10.0.26300-SP0`
- **CPU:** `AMD64 Family 25 Model 80 Stepping 0, AuthenticAMD` (6 PyTorch CPU threads)
- **CUDA:** `False` (all Phase 2–7 runs executed on CPU)
- **Python:** `3.13.17`
- **PyTorch:** `2.15.0+cpu`
- **NumPy:** `2.5.4` · **Pandas:** `3.1.2` · **SciPy:** `1.18.1` · **scikit-learn:** `1.9.1` · **Matplotlib:** `3.11.2`

## 4. Exact Execution Commands
```powershell
# Phase 1: Status & dry-run
python journal_upgrade/run_experiment.py --status
python journal_upgrade/run_experiment.py --model raw_tcnn --seed 21 --dry-run

# Phases 2–4: Train individual seeds (auto-resumes via resume_state.pt)
python journal_upgrade/run_experiment.py --model raw_tcnn --seed <21|63|84|105>
python journal_upgrade/run_experiment.py --model hgn_tcnn --seed <21|63|84|105>
python journal_upgrade/run_experiment.py --model raw_transformer --seed <21|63|84|105>
python journal_upgrade/run_experiment.py --model hgn_transformer --seed <21|63|84|105>
python journal_upgrade/run_experiment.py --model mats_hgn4 --seed <21|63|84|105>

# Independent verification scripts (no retraining)
python journal_upgrade/verify_phase2_tcnn.py
python journal_upgrade/verify_phase3_transformer.py
python journal_upgrade/verify_phase4_hgn4_vs_hgn5.py

# Phases 5–7: Statistics, capacity analysis, failure analysis, manifest & tests
python journal_upgrade/run_phase5_stats.py
python journal_upgrade/run_phase6_capacity.py
python journal_upgrade/run_phase7_failure_analysis.py
python journal_upgrade/build_artifact_manifest.py
pytest tests/test_journal_integrity.py -v
```

## 5. Artifact Inventory
All **175** authoritative files (configs, dataset, manifests, preprocessors, 30 checkpoints, 30 prediction arrays, histories, metrics, CSV tables, LaTeX tables, and PNG/PDF figures) are indexed with byte sizes and SHA-256 checksums in [`ARTIFACT_MANIFEST.csv`](file:///d:/University%20work/7th%20semester/ANN%20and%20DL/ANN%20project%20final/Sign2Voice_Final/ARTIFACT_MANIFEST.csv).

## 6. Scope Boundaries (Explicit Future Work)
The following remain **future work** and are not claimed as completed:
1. Continuous (unsegmented) sign language recognition.
2. Signer-independent evaluation (signer identifiers are unavailable in the current dataset).
3. New multi-signer / multi-environment dataset collection.
4. On-device mobile deployment (Android/iOS end-to-end camera-to-TTS benchmarking).
5. Human usability testing with Deaf/HoH Pakistan Sign Language users.
