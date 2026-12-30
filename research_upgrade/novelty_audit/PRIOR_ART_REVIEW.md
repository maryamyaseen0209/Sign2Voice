# Prior-Art Review — Sign2Voice-PK / MATS-Net (Literature up to December 26, 2026)

> **Audit Principle**: Every component of MATS-Net and the Sign2Voice pipeline is compared against peer-reviewed literature (2022–2026) and public dataset/code repositories. Established techniques are explicitly acknowledged rather than reframed as new inventions.

---

## 1. Mandatory Benchmark Comparisons

### A. Hugar and Badiger (2026)
- **Citation**: Hugar, G., & Badiger, R. M. (2026). *A lightweight motion-aware skeletal transformer for signer-independent sign language recognition*. *Discover Computer Vision* (Springer Nature).
- **Methodology & Overlap**:
  - Uses compact skeletal sequences extracted via MediaPipe Holistic (pose + hand landmarks) rather than raw RGB video.
  - Fuses **first-order temporal differences** directly with coordinate features over fixed-length sequences (e.g., 30 frames) to capture motion dynamics.
  - Employs a lightweight Transformer encoder designed for low parameter count and real-time accessibility.
- **Comparison with MATS-Net**:
  - **Substantial overlap**: Both combine MediaPipe skeletal coordinates with first-order temporal differences (`dx`) and a lightweight Transformer encoder.
  - **Differences**: Hugar & Badiger (2026) target **signer-independent** isolated SLR using MediaPipe Holistic (pose + hands) without our specific clip-mean palm-scale HGN + 2× dilated multi-scale residual SE stem + 67-class dynamic PSL cross-device (`laptop_data` → `mobile_data` / `webcam_data`) evaluation. Conversely, MATS-Net lacks signer-independent evaluation because the PSL dataset has no signer IDs.

### B. Kanwal et al. (2026)
- **Citation**: Kanwal, T., Yousaf, R. M., Altaf, S., Ali, S., Shah, D., & Tahir, M. (2026). *Real-Time Recognition of Dynamic Gestures in Pakistan Sign Language Using YOLO and LSTM Networks*. *Journal of Electrical and Computer Engineering*.
- **Methodology & Overlap**:
  - Targets **dynamic** Pakistan Sign Language (PSL) gestures rather than static alphabets.
  - Custom dynamic PSL dataset: **2,220 RGB + Kinect sequences**, **20 participants**, **20 gesture classes**, **5 sessions**, varied lighting (bright, moderate, dim) and distances (2, 3, 4 ft).
  - Hybrid YOLOv8 hand localization + LSTM temporal/velocity modelling.
  - **Stronger evaluation protocol than Sign2Voice**: Reports genuine **Signer-Independent LOSO (`93.04% ± 1.61%`, Macro-F1 `0.930`)**, **Cross-Session (`95.62% ± 0.84%`)**, and **Cross-Environment (`91.18% ± 1.94%`)** evaluations.
- **Comparison with MATS-Net**:
  - Kanwal et al. (2026) have a smaller vocabulary (20 classes vs. 67 classes) and use RGB/Kinect + YOLOv8+LSTM rather than MediaPipe HGN + TCN/Transformer, **but** they have genuine signer-IDs and LOSO/cross-session/cross-environment validation that Sign2Voice lacks.

### C. Naz et al. (2025)
- **Citation**: Naz, N., et al. (2025). *PakSign: Advancing dynamic Pakistani Sign Language Recognition with a novel skeleton-based dataset and graph-enhanced architectures*.
- **Methodology & Overlap**:
  - Introduces a skeleton-based dynamic PSL dataset (**>1,280 pose sequences, 52 Urdu signs, multiple signers**).
  - Models hand/arm/upper-body joints as spatial-temporal skeleton graphs using **Graph Convolutional Networks** (*Efficient-Sign* B0/B4), benchmarked on PakSign as well as external datasets (WLASL-100, MINDS-Libras).
- **Comparison with MATS-Net**:
  - Naz et al. (2025) include upper-body/arm pose and multi-dataset validation (52 PSL signs + WLASL-100 + MINDS-Libras), whereas Sign2Voice uses hands-only MediaPipe landmarks on a single 67-class PSL dataset (`DynamicWordLevelPakistanSignLanguageDataset`) with held-out `mobile_data` and `webcam_data` subsets.

### D. Zhang and Notni (2025)
- **Citation**: Zhang, Y., & Notni, G. (2025). *3D geometric features based real-time American sign language recognition using PointNet and MLP with MediaPipe hand skeleton detection*. *Measurement: Sensors*, 38, 101697.
- **Methodology & Overlap**:
  - Extracts 21 3D hand landmarks $(x, y, z)$ via MediaPipe Hands and computes 3D geometric features processed by PointNet + MLP for real-time ASL recognition.
- **Comparison with MATS-Net**:
  - Demonstrates that geometric normalisation and 3D hand-skeleton features from MediaPipe are well-established for camera-invariant sign recognition. MATS-Net differs by targeting dynamic 67-word PSL sequences with temporal velocity, wrist trajectory, multi-scale dilated SE convolutions, and attention pooling.

---

## 2. Broader Prior-Art Mapping (2022–2026)

| Component / Technique | Prior-Art Status | Representative Literature |
|---|---|---|
| **MediaPipe 21-point 3D hand landmarks** | **Well-established** | Zhang & Notni (2025); Algethami et al. (2025); Hugar & Badiger (2026) |
| **Wrist-centred + palm-scale normalisation** | **Well-established** | Standard MediaPipe skeleton preprocessing (`P_i - P_wrist`, scaled by wrist–MCP palm length) |
| **Frame-to-frame velocity & wrist trajectory** | **Well-established** | Hugar & Badiger (2026) (first-order temporal differences); standard kinematic SLR pipelines |
| **Multi-scale dilated TCN + Squeeze-and-Excitation** | **Well-established** | Multi-scale dilated TCNs and SE channel attention in SLR/CSLR (2022–2026); Algethami et al. (2025) |
| **Transformer + Attention Pooling on landmarks** | **Well-established** | Hugar & Badiger (2026); Cherrate et al. (2026); HTMA (2026) |
| **DynamicWordLevelPakistanSignLanguageDataset (`laptop_data` / `mobile_data`)** | **Existing public dataset** | `mohibkhansherwani/DynamicWordLevelPakistanSignLanguageDataset` (`V2`), also used in SignBridge |
| **Attention + Occlusion XAI on landmarks** | **Established in XAI-SLR** | Attention rollout, occlusion sensitivity, Integrated Gradients / Grad-CAM in SLR (2023–2026) |

---

## 3. Summary of Prior-Art Overlap

**No individual architectural block or feature in MATS-Net is a new algorithmic invention.** Wrist-centring, palm-scale normalisation, temporal velocity, multi-scale dilated convolutions, Squeeze-and-Excitation, Transformer encoders, attention pooling, and landmark occlusion XAI are all established techniques in 2022–2026 SLR literature.

What **is** distinct and defensible (subject to completing pending ablations) is:
1. A **leakage-audited, cross-recording-setup empirical study** on the 67-class dynamic PSL dataset (`laptop_data` → `mobile_data` + `webcam_data`, including 61-class common-vocabulary alignment and `guard_takes=1` contiguous block splitting).
2. **Isolating representation vs. architecture**: Demonstrating with controlled, matched-policy experiments that **HGN-5 accounts for `+14.47` pp (`+27.40` pp on phone)** of cross-device generalisation even inside a simple 2-layer `TemporalCNN` (`0.6818 → 0.8265`), while the MATS-Net backbone adds a statistically significant `+3.17` pp (`p=0.0060`) on `webcam_data` (`0.8537 → 0.8854`).
