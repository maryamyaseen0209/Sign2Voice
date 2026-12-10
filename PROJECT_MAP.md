# Project map: which file belongs to which assignment

Open this file (or the **Project map** tab of the website) in the viva whenever you need to find something.
Every code file also says its assignment in its first line, e.g. `[ASSIGNMENT 4 · Module 5]`.

**A3** = Assignment 3 (Phase I, tag `v1.0-lab3`) · **A4** = Assignment 4 (Phase II, tag `v2.0-lab4`) · **WEB** = web app · **BOTH** = shared

```
Sign2Voice/
├── configs/config.yaml ..................... BOTH  all settings (seed, split, baseline + MATS-Net hyperparameters)
├── src/
│   ├── data_pipeline.py .................... A3    Module 1: clean data, take-block group split, train-only scaler
│   ├── baselines/ .......................... A3    Module 2: temporal_cnn, bilstm, bigru, transformer, train_baselines
│   ├── metrics.py .......................... A3    Module 3: multi-metric evaluation (reused unchanged in A4)
│   ├── proposed_model.py ................... A4    Module 4: MATS-Net architecture
│   ├── train_proposed.py ................... A4    Module 4: augmentation, label smoothing, training, calibration
│   ├── ablation_study.py ................... A4    Module 5: ablation variants A–E
│   ├── compare_models.py ................... A4    Module 6: master comparison + 5 failure audits
│   ├── inference.py ........................ A4    ModelPredictor (saved weights only) + explanations
│   └── utils.py ............................ BOTH  helpers
├── saved_models/
│   ├── preprocessors/ ...................... A3    scaler, class map, locked split indices (also used by A4)
│   ├── baselines/ .......................... A3    4 baseline weights
│   ├── proposed/best_model.pt .............. A4    MATS-Net weights
│   ├── ablations/ .......................... A4    5 ablation weights
│   └── weights_manifest.json ............... BOTH  every checkpoint: params, size, epoch, SHA-256
├── experiments/
│   ├── lab3_baselines_table.csv, gap_analysis.md, learning_curves/, <model>/confusion_matrix.png ... A3
│   └── lab4_*.csv / .png, failure_cases/, mats_net/ ............................................. A4
├── samples/ ................................ A4    unseen raw clips for the live inference test
├── scripts/verify_saved_weights.py ......... BOTH  reloads all 10 checkpoints (viva check)
├── web/ .................................... WEB   website: app.py (server), templates/, static/
├── tests/test_pipeline.py .................. BOTH  automatic checks
├── notebooks/Run_Sign2Voice_Colab.ipynb .... BOTH  Colab driver
├── Sign2Voice_PK_Assignment_3_Report.docx .. A3
└── Sign2Voice_PK_Assignment_4_Report.docx/.pdf A4
```

## How the three parts connect

```
Assignment 3                    Assignment 4                         Web app
data_pipeline.py ──► locked split + scaler ──► train_proposed.py     web/app.py
baselines/  ──► 4 saved models ─────────────► compare_models.py ◄── "Compare models" tab
metrics.py  ───────────────────────────────► (same metrics)
gap_analysis.md ──► 4 gaps ──► proposed_model.py (MATS-Net)
                                   └──► inference.py (ModelPredictor) ◄── "Live recognition" tab
```

## Commands for the viva (no training needed)

| Part | Command |
|---|---|
| A3 | `python -m src.data_pipeline` (rebuild test data) · `python scripts/verify_saved_weights.py` · `python -m src.metrics` |
| A4 | `python -m src.compare_models` · `python -m src.ablation_study --skip-training` · `python src/inference.py` |
| WEB | `python web/app.py` → open http://127.0.0.1:5000 |
