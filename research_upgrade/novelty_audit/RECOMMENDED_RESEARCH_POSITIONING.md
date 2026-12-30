# Recommended Research Positioning — Sign2Voice-PK / MATS-Net

---

## 1. Title Evaluation & Recommended Revision

- **Provisional Title**:
  *"Geometry-Aware Temporal Learning for Cross-Recording-Setup Pakistan Sign Language Recognition: A Controlled Evaluation of MATS-Net."*
- **Assessment**: Good direction (avoids "cross-device" overclaim by using "Cross-Recording-Setup" and avoids "novel/first-ever" hype). However, because our executed Phase 4 evidence shows **Hand-Geometry Normalisation (HGN)** drives most of the gain (`+14.47` pp even on `TemporalCNN`), the title should emphasize **representation vs. architecture** and **controlled evaluation**:
- **Recommended Title**:
  > *"Hand-Geometry Normalisation vs. Temporal Architecture in Cross-Recording-Setup Pakistan Sign Language Recognition: A Controlled Evaluation of MATS-Net"*
  *(Alternative concise title)*:
  > *"Evaluating Hand-Geometry Normalisation and Lightweight Temporal Architectures for Cross-Recording-Setup Pakistan Sign Language Recognition"*

---

## 2. Defensible Contribution Statement (Evidence-Proportional)

> *"To the best of our knowledge, the present study investigates a controlled, leakage-audited evaluation of Hand-Geometry Normalisation (HGN) and lightweight temporal architectures (including MATS-Net) for 67-class dynamic Pakistan Sign Language word recognition across held-out recording setups (`laptop_data` → `mobile_data` and `webcam_data`). Rather than proposing HGN or multi-scale dilated/attention modules as new algorithmic primitives, we decompose their individual empirical contributions under matched training, calibration, and cluster-bootstrap protocols."*

### Forbidden Claims (Must Not Appear in Manuscript)
- ❌ *"First-ever"*, *"novel for the first time"*, *"completely new architecture"*, *"unprecedented"*
- ❌ *"State-of-the-art"* (without matching datasets/LOSO protocols against PakSign/Kanwal et al.)
- ❌ *"Solves cross-device generalisation"* (Phone Macro-F1 in `v3` is `0.7949`, leaving a `18.57`-pp gap vs `test` `0.9806`)
- ❌ *"Signer-independent recognition"* (no signer IDs exist in the dataset)
- ❌ *"End-to-end real-time streaming"* (HGN uses clip-level palm/wrist statistics over 60 frames)
