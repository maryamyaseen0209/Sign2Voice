# Reviewer Rejection-Risk Assessment — Sign2Voice-PK / MATS-Net

> Each of the 13 strongest peer-reviewer objections is evaluated with strict honesty against what is currently executed (`v2.0` + `v3.0`) vs. pending.

---

### 1. "The proposed components already exist." — **[Critical]**
1. **Why raised**: Wrist-centring, palm-scale normalisation, velocity, dilated TCN, SE blocks, Transformers, and attention pooling are all published (2022–2026).
2. **Actually present?**: **Yes** — if claimed as algorithmic inventions.
3. **Evidence available**: `PRIOR_ART_REVIEW.md` and `NOVELTY_COMPARISON_MATRIX.csv`.
4. **Additional experiments**: Complete `HGN-0`..`HGN-4` and `No_MSR_Blocks`..`E3` to establish empirical attribution rather than component novelty.
5. **Manuscript fix**: Explicitly acknowledge all components as established building blocks and frame the contribution as a **controlled cross-recording empirical study and representation-vs-architecture decomposition** on 67-class dynamic PSL.
6. **Limitations/Future Work?**: No — belongs in Introduction / Related Work positioning.

### 2. "The architecture is merely a combination of known techniques." — **[Major]**
1. **Why raised**: MATS-Net combines HGN + 2× MSR-SE + 1L Transformer + AttentionPooling.
2. **Actually present?**: **Yes** — our Phase 4 result shows `HGN-5 + TemporalCNN` achieves `0.7994` on `mobile_data` vs `0.7949` for `MATSNetV3` (`p=0.6354`).
3. **Evidence available**: `baseline_comparison_v3.csv`, `statistical_results.csv`.
4. **Additional experiments**: Finish `hgn_transformer_matched`, `motion_transformer_adapted`, `skeleton_gcn_adapted`, and `No_MSR_Blocks`..`Mean_Pool`.
5. **Manuscript fix**: Present MATS-Net honestly as a lightweight *composite* architecture and highlight where it actually helps (Webcam `0.8854` vs `0.8537`, `p=0.0060`) vs where `HGN-5` alone drives the gain.
6. **Limitations/Future Work?**: Acknowledge architectural simplicity vs `HGN-TCNN` in Discussion.

### 3. "HGN provides no sufficiently independent contribution." — **[Critical]**
1. **Why raised**: `v2.0` Ablation B removed all 266 HGN features (normalisation + trajectory + velocity + presence) at once.
2. **Actually present?**: **Yes** — `HGN-0` through `HGN-4` are implemented (`src/proposed_model_v3.py`) but not yet trained on CPU.
3. **Evidence available**: `HGN-5` vs `Raw_TCNN_v3` / `HGN_TCNN_v3` proves HGN-5 as a block adds `+14.47` pp cross-device F1, but does not yet separate wrist-centring vs palm-scaling vs velocity.
4. **Additional experiments**: **Must run `python -m src.ablation_v3 --suite hgn --skip-existing`** on GPU before submission.
5. **Manuscript fix**: Report `HGN-0`..`HGN-5` progression table; never attribute the `v2.0` 24.1-pp drop solely to palm scaling.
6. **Limitations/Future Work?**: No — must be resolved experimentally before submission.

### 4. "The dataset is too limited." — **[Major]**
1. **Why raised**: `3,347` primary clips (`67` words) + `3,455` external clips (`2,236` mobile, `1,219` webcam); isolated words only.
2. **Actually present?**: **Partially** — `67` classes is actually larger than Kanwal et al. (2026, `20` classes) and PakSign (2025, `52` classes), though smaller than WLASL-100+.
3. **Evidence available**: `research_upgrade/phase1/dataset_summary.json`.
4. **Additional experiments**: None on this dataset; 61-class common-vocabulary evaluation already standardizes the two external sets.
5. **Manuscript fix**: Contextualize 67 classes against existing dynamic PSL datasets (20 and 52 classes).
6. **Limitations/Future Work?**: Yes — isolated 67-word scope belongs in Limitations.

### 5. "Only one public dataset is used." — **[Major]**
1. **Why raised**: Only `DynamicWordLevelPakistanSignLanguageDataset` is evaluated; Naz et al. (2025) evaluated PakSign + WLASL-100 + MINDS-Libras.
2. **Actually present?**: **Yes**.
3. **Evidence available**: `laptop_data`, `mobile_data`, `webcam_data` are three subsets of one public HF repo.
4. **Additional experiments**: Evaluate `MATSNetV3` / `HGN-5` on a second public skeleton SLR dataset (e.g., PakSign or WLASL-100 MediaPipe landmarks) if available.
5. **Manuscript fix**: Clearly state single-dataset scope with multi-session/multi-setup evaluation.
6. **Limitations/Future Work?**: Yes — multi-dataset validation belongs in Limitations/Future Work.

### 6. "No signer identities are available." — **[Critical]**
1. **Why raised**: Neither `v2.0` nor `v3.0` can prove signer-independent generalisation (unlike Kanwal et al. 2026 LOSO).
2. **Actually present?**: **Yes** — publisher metadata has no signer IDs.
3. **Evidence available**: `DATASET_AUDIT.md`, `DATASET_INTEGRITY_REPORT.md`.
4. **Additional experiments**: Cannot be synthesized from existing data without signer metadata.
5. **Manuscript fix**: **Never claim signer-independent recognition**; explicitly state `v3` evaluates take-block group generalisation and cross-recording-setup transfer.
6. **Limitations/Future Work?**: Yes — prominent in Limitations and Future Work.

### 7. "Recording-device identities are uncertain." — **[Minor]**
1. **Why raised**: Subsets are named `laptop_data`, `mobile_data`, `webcam_data` by the dataset publisher without EXIF/hardware specs.
2. **Actually present?**: **Yes** — device provenance rests on publisher folder names.
3. **Evidence available**: `data_manifest.csv`, `lab4_failure_audit.csv` (showing systematic `toothpaste <-> toothbrush` confusion on `mobile_data`).
4. **Additional experiments**: None possible without raw videos/EXIF.
5. **Manuscript fix**: Use "cross-recording-setup" / "held-out external subsets (`mobile_data`, `webcam_data`)" and note publisher provenance.
6. **Limitations/Future Work?**: Yes.

### 8. "External evaluation was used during architecture development." — **[Major]**
1. **Why raised**: `configs/config.yaml:84` listed `cross_device_macro_f1` as a primary metric, and `v2.0` gap analysis inspected `mobile_data`/`webcam_data`.
2. **Actually present?**: **Yes** for `v2.0` design; in `v3.0`, all hyperparameters and early stopping use `validation` (`laptop_data` only).
3. **Evidence available**: `src/ablation_v3.py`, `src/compare_baselines_v3.py`.
4. **Additional experiments**: Keep `mobile_data` and `webcam_data` strictly untouched during any remaining tuning.
5. **Manuscript fix**: Disclose that `v2.0` gap analysis motivated HGN, while `v3.0` model selection and temperature calibration use `validation` exclusively.
6. **Limitations/Future Work?**: Yes, briefly in Methodology/Limitations.

### 9. "The model is not statistically stable." — **[Critical]**
1. **Why raised**: Only `seed=42` has been trained from scratch for `v3.0`; `seeds 21, 63, 84, 105` are not yet run.
2. **Actually present?**: **Yes** (multi-seed training pending CPU/GPU compute), although 10,000-replicate cluster bootstrap CIs are already computed for `seed=42`.
3. **Evidence available**: `statistical_results.csv`, `multiseed_results.csv`.
4. **Additional experiments**: **Must run `python -m src.multiseed_cv_v3`** (5 seeds) and report mean ± std before journal submission.
5. **Manuscript fix**: Report mean ± std across 5 seeds alongside 10,000-replicate cluster bootstrap CIs.
6. **Limitations/Future Work?**: No — must be completed before submission.

### 10. "Comparisons with existing publications are not equivalent." — **[Minor]**
1. **Why raised**: `v2.0` baselines trained for `50` epochs without augmentation/LS vs `80` epochs with augmentation/LS for MATS-Net; `MotionTransformerAdapted` and `SkeletonGCNAdapted` are adaptations, not exact paper reproductions.
2. **Actually present?**: Fixed in `v3.0` design (`compare_baselines_v3.py`), though full `v3` runs of `BiLSTM`/`BiGRU`/`Transformer`/`MotionTransformerAdapted`/`SkeletonGCNAdapted` are pending.
3. **Evidence available**: `baseline_comparison_v3.csv` (`raw_tcnn_matched` vs `hgn_tcnn_matched`).
4. **Additional experiments**: Run `python -m src.compare_baselines_v3` on GPU.
5. **Manuscript fix**: Clearly label adapted baselines and report `matched` protocol comparisons.
6. **Limitations/Future Work?**: Minor note in Experimental Setup.

### 11. "The claimed performance advantage is caused by augmentation differences." — **[Critical]**
1. **Why raised**: `v2.0` MATS-Net used `mirror_prob=0.5` + `label_smoothing=0.1` + `80` epochs while baselines did not; `v2.0` Ablation E conflated augmentation and LS.
2. **Actually present?**: **Partially resolved** — `raw_tcnn_matched` vs `hgn_tcnn_matched` (`0.6818` vs `0.8265` cross-device) proves HGN-5 helps under **identical** augmentation (`mirror_prob=0.0`) and LS (`0.1`). However, `E1`, `E2`, `E3` are not yet trained.
3. **Evidence available**: `baseline_comparison_v3.csv`.
4. **Additional experiments**: Run `E1_No_Aug`, `E2_No_LS`, `E3_No_Aug_No_LS` via `ablation_v3.py`.
5. **Manuscript fix**: Report `matched` comparisons and `E1`/`E2`/`E3` results.
6. **Limitations/Future Work?**: No — must be completed before submission.

### 12. "The existing method is computationally more expensive than a simpler alternative." — **[Minor]**
1. **Why raised**: `v3_HGN-5_MATSNet` takes `3.92 ms` median CPU (`398,820` params) vs `v3_HGN_TCNN` at `0.87 ms` (`193,475` params) — `4.5×` slower for similar `mobile_data` F1 (`0.7949` vs `0.7994`).
2. **Actually present?**: **Yes** — verified in `latency_benchmark_v3.csv`.
3. **Evidence available**: `latency_benchmark_v3.csv`, `baseline_comparison_v3.csv`.
4. **Additional experiments**: None needed.
5. **Manuscript fix**: Present `HGN-5 + TemporalCNN` honestly as a Pareto-efficient `0.87 ms` alternative when mobile/edge latency is prioritized, and `MATS-Net` when Webcam accuracy (`+3.17` pp) and frame-attention XAI are prioritized.
6. **Limitations/Future Work?**: Acceptable trade-off, discussed in Efficiency section.

### 13. "Explainability claims are insufficiently validated." — **[Acceptable limitation]**
1. **Why raised**: Frame attention + 42-variant landmark occlusion are qualitative/plausibility visualizations without human/expert user-study validation or quantitative faithfulness metrics (e.g., insertion/deletion AUC).
2. **Actually present?**: **Yes**.
3. **Evidence available**: `src/inference.py`, `samples/explanations/`.
4. **Additional experiments**: Optional deletion/insertion faithfulness curve on `test` split.
5. **Manuscript fix**: Describe attention and occlusion as **post-hoc diagnostic visualisations** rather than clinically/linguistically validated explanations.
6. **Limitations/Future Work?**: Yes — human-centred XAI validation belongs in Future Work.
