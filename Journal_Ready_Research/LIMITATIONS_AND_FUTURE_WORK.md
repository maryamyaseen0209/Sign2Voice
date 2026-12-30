# Limitations, Publication Risks & Future Work

## 1. Key Limitations & Publication Risks

1. **No signer identifiers / not signer-independent:** Cross-recording evaluation tests generalization across camera setups and sessions, **not** unseen signers. Reviewers will reject any claim of signer independence.
2. **Prior inspection of external subsets:** `mobile_data` and `webcam_data` were inspected during iterative model/ablation development; results must be presented as exploratory/post-hoc paired evidence rather than strictly blinded confirmatory validation.
3. **Full HGN-5 capacity matching not yet run:** While `HGN-0/1/2` share exactly `380,900` parameters, HGN-5 adds `+53,760` params (TCNN) and `+17,920` params (Transformer) in the input projection layer. Proposed width-matched controls (`raw_tcnn_wide`, `raw_transformer_wide`) remain `proposed_not_run` pending approval.
4. **Single-seed ablations & robustness stress tests:** `HGN-0..HGN-3`, architectural ablations, auxiliary baselines (`BiLSTM`, `BiGRU`, `MotionTransformer`, `SkeletonGCN`), and `robustness_results.csv` are single-seed (`seed 42`) evidence.
5. **High seed variance in `HGN-4 vs. HGN-5`:** With `n = 5` seeds, seed 105 reverses the Mobile ranking (`−0.0574`), leaving seed-level tests non-significant (`p_Holm = 0.4813` Mobile, `0.2439` Webcam).
6. **Severe joint-level landmark-masking fragility:** HGN-5 collapses under `2/5/10` masked landmarks (`0.1200 / 0.0562 / 0.0158`), far worse than Raw TCNN (`0.6114 / 0.3442 / 0.1055`).
7. **Persistent zero-recall failure modes:** `mobile_phone`, `toothbrush`, and `toothpaste` show `0.0000` recall on 5/5 seeds on Mobile-67. Suspected label/convention issues remain unverified hypotheses.
8. **Small sample size for seed-level tests (`n = 5`):** Exact two-sided Wilcoxon floor at `n = 5` is `p = 0.0625`, limiting non-parametric power.
9. **Timing anomalies logged transparently:** `HGN-5_seed105` (`10,973.4 s`) and `hgn_transformer_s105` (`1,704.8 s`) reflect host sleep/throttling during training; their checkpoints and predictions passed full integrity checks (`max_prob_repro_diff = 0.0`).

## 2. Explicit Future Work

- Continuous (unsegmented) Pakistan Sign Language recognition.
- Signer-independent multi-signer dataset collection and evaluation.
- Multi-seed execution of `HGN-0..HGN-3`, width-matched raw controls, and robustness stress tests.
- Video-level human verification of persistent zero-recall classes (`mobile_phone`, `toothbrush`, `toothpaste`, `generator`).
- End-to-end mobile deployment (on-device MediaPipe + model + TTS latency/battery) and human usability testing with Deaf/HoH signers.
