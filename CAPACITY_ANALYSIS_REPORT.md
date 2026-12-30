# Capacity & Parameter-Control Analysis Report (Phase 6)

**Question:** Can the cross-device generalization gains of geometry-aware normalization (HGN) be explained by increased model parameter counts?  
**Short answer:** **NO for HGN-0 → HGN-1 → HGN-2** (exact parameter match at `380,900` params already delivers **`+0.2747`** Mobile-67 Macro-F1 in seed-42 controlled evidence). **Partial caveat for full HGN-5:** HGN-3/4/5 add input-projection parameters (`+17,920` in MATS-Net / Transformer, `+53,760` in Temporal CNN), so full HGN-5 capacity matching is **not yet empirically established** without running the proposed control experiments below.

---

## 1. Verified Controlled HGN Ablation (Single-Seed Evidence: Seed 42)

All 6 checkpoints in `research_upgrade/phase3/checkpoints/HGN-{0..5}.pt` were reloaded, verified against exact SHA-256 hashes in `PaperRuns/research_upgrade/phase3/hgn_ablation_results.csv`, and parameter-counted directly via PyTorch.

| Variant | Component Added | Dim | Params | Δ Params | Exact Match? | Test F1 | Mobile F1 | Δ Mobile | Webcam F1 | Δ Webcam | XDev F1 | Δ XDev |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `HGN-0` | Raw 126-D landmarks | 126 | **380,900** | 0 | Baseline | 0.9940 | **0.4725** | 0.0000 | 0.8505 | 0.0000 | 0.6615 | 0.0000 |
| `HGN-1` | + Wrist centering | 126 | **380,900** | **0** | **Yes** | 0.9873 | **0.6941** | **`+0.2216`** | 0.8139 | **`−0.0366`** | 0.7540 | `+0.0925` |
| `HGN-2` | + Palm-scale norm | 126 | **380,900** | **0** | **Yes** | 0.9754 | **0.7472** | **`+0.0531`** | 0.8475 | `+0.0336` | 0.7973 | `+0.0433` |
| `HGN-3` | + Wrist trajectory | 132 | 381,668 | +768 | No | 0.9847 | 0.8031 | `+0.0559` | 0.8689 | `+0.0214` | 0.8360 | `+0.0387` |
| `HGN-4` | + Temporal velocity | 264 | 398,564 | +16,896 | No | 0.9824 | 0.8519 | `+0.0488` | 0.9040 | `+0.0351` | 0.8779 | `+0.0419` |
| `HGN-5` | + Hand presence | 266 | 398,820 | +256 | No | 0.9806 | 0.7949 | **`−0.0570`** | 0.8854 | **`−0.0186`** | 0.8401 | **`−0.0378`** |

> **Evidence caveat:** `HGN-0`, `HGN-1`, `HGN-2`, and `HGN-3` are **single-seed (seed 42)** ablations. Only `HGN-4` and `HGN-5` have 5-seed validation (Phase 4), which confirmed that HGN-5's drop relative to HGN-4 is smaller on average (`Δ Mobile = −0.0368 ± 0.0598`) and reverses on seed 105.

**Notable negative changes (reported honestly):**
1. Wrist centering alone (`HGN-1 − HGN-0`) improves Mobile by `+0.2216` **but drops Webcam by `−0.0366`** (seed 42).
2. Hand-presence indicators (`HGN-5 − HGN-4`) drop Mobile by `−0.0570` and Webcam by `−0.0186` on seed 42 (and show high seed variance across 5 seeds).

---

## 2. Parameter Differences: Raw vs. HGN-5 Backbones

| Family | Model | Input Dim | Hidden | Params | Δ vs. HGN-5 | % Δ | 5-Seed Mobile F1 | 5-Seed XDev F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Temporal CNN | `raw_tcnn` | 126 | 128 | 139,715 | −53,760 | −27.79% | 0.5471 | 0.6869 |
| Temporal CNN | `hgn_tcnn` (HGN-5) | 266 | 128 | 193,475 | 0 | 0.00% | 0.7971 | 0.8286 |
| Transformer | `raw_transformer` | 126 | 128 | 429,123 | −17,920 | −4.01% | 0.6345 | 0.7389 |
| Transformer | `hgn_transformer` (HGN-5) | 266 | 128 | 447,043 | 0 | 0.00% | 0.7705 | 0.8133 |

Every extra parameter in HGN-5 models lives exclusively in the first input projection layer (`266 → hidden` vs. `126 → hidden`), **not** in deeper representation capacity.

---

## 3. Proposed Optional Capacity-Matched Control Experiments (Awaiting Approval — NOT Executed)

No training beyond the completed 20 Phase 2–4 runs has been started. Below are the exact proposed controls if you approve running them:

| Control Config | Architecture | Input | Exact Params | Δ vs. HGN-5 | Seeds | Runs | Est. CPU Time (6 threads) |
|---|---|---|---:|---:|---|---:|---:|
| `raw_tcnn_wide` | `TemporalCNN(hidden=157)` | Raw-126 | **194,119** | `+644` (+0.33%) | `21, 42, 63, 84, 105` | **5** | ~12–15 min total |
| `raw_transformer_wide` | `Transformer(hidden=132, nhead=4)` | Raw-126 | **455,203** | `+8,160` (+1.83%) | `21, 42, 63, 84, 105` | **5** | ~28–35 min total |
| *(Alternative Option B)* `raw_tcnn_pad266` | `TemporalCNN(hidden=128)` | Raw-126 + 140 zero/const dims | **193,475** | **`0`** (0.00%) | `21, 42, 63, 84, 105` | **5** | ~10–12 min total |
| *(Alternative Option B)* `raw_transformer_pad266` | `Transformer(hidden=128, nhead=4)` | Raw-126 + 140 zero/const dims | **447,043** | **`0`** (0.00%) | `21, 42, 63, 84, 105` | **5** | ~25–30 min total |

### Recommended minimal approval option
- **Width-matched controls** (`raw_tcnn_wide` + `raw_transformer_wide`, **10 runs total**, ~40–50 min CPU) give the **strongest** test against the capacity hypothesis because the extra parameters are actually **usable** inside deeper layers (unlike zero-padding dead input channels).
- **Or single-seed screen first** (seed 42 only, **2 runs**, ~7 min CPU) before deciding on 5 seeds.

### Remaining Methodological Limitations
1. Even when total parameter count is matched (`hidden=157` or `132`), architectural inductive bias differs slightly from `hidden=128` (and FLOPs / activation widths increase slightly).
2. Zero-padded 266-D controls match parameter count **exactly** (`Δ = 0`), but dead zero input channels do not provide genuinely usable nonlinear capacity.
3. Because `HGN-0..HGN-3` are currently single-seed (`seed 42`), variance bounds on individual early geometry steps remain unmeasured unless multi-seed HGN-0/1/2 ablations are also run.
4. Full HGN-5 capacity matching **cannot be claimed as empirically established** until approved control runs execute and pass verification.
