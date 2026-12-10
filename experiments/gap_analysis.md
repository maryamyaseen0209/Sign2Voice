# Lab 3 Gap Analysis (generated from measured results)

- Best held-out Macro-F1: **Transformer Encoder** (0.9927); fastest: **Temporal CNN** (0.21 ms/sample).

## 1. Cross-device collapse (largest gap)
- Temporal CNN on **mobile_data** (n=2236): Macro-F1 0.5462 vs 0.9904 on same-device test (drop 0.4442).
- Temporal CNN on **webcam_data** (n=1219): Macro-F1 0.8257 vs 0.9904 on same-device test (drop 0.1646).
- BiLSTM on **mobile_data** (n=2236): Macro-F1 0.3214 vs 0.9751 on same-device test (drop 0.6537).
- BiLSTM on **webcam_data** (n=1219): Macro-F1 0.5024 vs 0.9751 on same-device test (drop 0.4727).
- BiGRU on **mobile_data** (n=2236): Macro-F1 0.3424 vs 0.9852 on same-device test (drop 0.6428).
- BiGRU on **webcam_data** (n=1219): Macro-F1 0.6161 vs 0.9852 on same-device test (drop 0.3690).
- Transformer Encoder on **mobile_data** (n=2236): Macro-F1 0.5640 vs 0.9927 on same-device test (drop 0.4287).
- Transformer Encoder on **webcam_data** (n=1219): Macro-F1 0.8040 vs 0.9927 on same-device test (drop 0.1887).

## 2. Classes every baseline struggles with
shower (0.87), crow (0.89), left_hand (0.89), thankyou (0.91), nailcutter (0.93), all (0.95), also (0.95), fan (0.95) — mean test F1 across the 4 models.
Most frequent confusions (summed over models): crow → left_hand (4); all → nailcutter (3); goodbye → fan (2); shower → also (2); atm → tissue (1); all → welldone (1).

## 3. Overfitting / convergence
- Temporal CNN: best epoch 21, train F1 0.998 vs val F1 0.991 (gap +0.007); stopped after 29 epochs.
- BiLSTM: best epoch 22, train F1 1.000 vs val F1 0.960 (gap +0.040); stopped after 30 epochs.
- BiGRU: best epoch 21, train F1 1.000 vs val F1 0.984 (gap +0.016); stopped after 29 epochs.
- Transformer Encoder: best epoch 18, train F1 1.000 vs val F1 0.984 (gap +0.016); stopped after 26 epochs.

## 4. Calibration and latency
- Temporal CNN: ECE 0.018, log-loss 0.035, 0.140 M params, 0.21 ms/sample (p95 0.30).
- BiLSTM: ECE 0.011, log-loss 0.079, 0.693 M params, 1.86 ms/sample (p95 2.28).
- BiGRU: ECE 0.016, log-loss 0.048, 0.528 M params, 4.32 ms/sample (p95 5.39).
- Transformer Encoder: ECE 0.006, log-loss 0.023, 0.429 M params, 0.69 ms/sample (p95 0.83).
