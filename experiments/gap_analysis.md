# Lab 3 Gap Analysis (generated from measured results)

- Best held-out Macro-F1: **Temporal CNN** (0.9925); fastest: **Temporal CNN** (0.45 ms/sample).

## 1. Cross-device collapse (largest gap)
- Temporal CNN on **mobile_data** (n=2236): Macro-F1 0.5508 vs 0.9925 on same-device test (drop 0.4417).
- Temporal CNN on **webcam_data** (n=1219): Macro-F1 0.8367 vs 0.9925 on same-device test (drop 0.1558).
- BiLSTM on **mobile_data** (n=2236): Macro-F1 0.3114 vs 0.9766 on same-device test (drop 0.6652).
- BiLSTM on **webcam_data** (n=1219): Macro-F1 0.4779 vs 0.9766 on same-device test (drop 0.4988).
- BiGRU on **mobile_data** (n=2236): Macro-F1 0.3431 vs 0.9852 on same-device test (drop 0.6420).
- BiGRU on **webcam_data** (n=1219): Macro-F1 0.6131 vs 0.9852 on same-device test (drop 0.3720).
- Transformer Encoder on **mobile_data** (n=2236): Macro-F1 0.5192 vs 0.9901 on same-device test (drop 0.4710).
- Transformer Encoder on **webcam_data** (n=1219): Macro-F1 0.7873 vs 0.9901 on same-device test (drop 0.2028).

## 2. Classes every baseline struggles with
shower (0.85), thankyou (0.89), crow (0.92), also (0.92), nailcutter (0.93), left_hand (0.93), all (0.95), bald (0.96) — mean test F1 across the 4 models.
Most frequent confusions (summed over models): all → nailcutter (3); crow → left_hand (3); cow → also (2); shower → bald (2); shower → also (2); all → welldone (1).

## 3. Overfitting / convergence
- Temporal CNN: best epoch 19, train F1 0.998 vs val F1 0.989 (gap +0.009); stopped after 27 epochs.
- BiLSTM: best epoch 30, train F1 1.000 vs val F1 0.957 (gap +0.042); stopped after 38 epochs.
- BiGRU: best epoch 21, train F1 1.000 vs val F1 0.984 (gap +0.016); stopped after 29 epochs.
- Transformer Encoder: best epoch 20, train F1 1.000 vs val F1 0.991 (gap +0.009); stopped after 28 epochs.

## 4. Calibration and latency
- Temporal CNN: ECE 0.022, log-loss 0.036, 0.140 M params, 0.45 ms/sample (p95 0.67).
- BiLSTM: ECE 0.008, log-loss 0.075, 0.693 M params, 1.95 ms/sample (p95 2.18).
- BiGRU: ECE 0.016, log-loss 0.048, 0.528 M params, 12.84 ms/sample (p95 21.54).
- Transformer Encoder: ECE 0.005, log-loss 0.026, 0.429 M params, 1.29 ms/sample (p95 3.09).
