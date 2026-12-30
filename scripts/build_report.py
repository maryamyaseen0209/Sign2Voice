"""[ASSIGNMENT 3 · report builder]  Build the 4-page Lab 3 technical report from the measured result files."""
import json
import sys
from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle, KeepTogether

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "Lab3_Technical_Report_Sign2Voice_PK.pdf"
E = ROOT / "experiments"
F = "/usr/share/fonts/truetype/dejavu/"
pdfmetrics.registerFont(TTFont("DV", F + "DejaVuSans.ttf"))
pdfmetrics.registerFont(TTFont("DVB", F + "DejaVuSans-Bold.ttf"))
pdfmetrics.registerFont(TTFont("DVI", F + "DejaVuSans-Oblique.ttf"))
from reportlab.pdfbase.pdfmetrics import registerFontFamily
registerFontFamily("DV", normal="DV", bold="DVB", italic="DVI", boldItalic="DVB")

body = ParagraphStyle("b", fontName="DV", fontSize=9.6, leading=12.8, spaceAfter=3)
small = ParagraphStyle("s", parent=body, fontSize=7, leading=8.6, spaceAfter=0)
cell = ParagraphStyle("c", parent=body, fontSize=6.8, leading=8.2, spaceAfter=0)
h1 = ParagraphStyle("h1", fontName="DVB", fontSize=10.5, leading=13, spaceBefore=5, spaceAfter=3,
                    textColor=colors.HexColor("#1F3B5C"))
title = ParagraphStyle("t", fontName="DVB", fontSize=13.5, leading=17, alignment=TA_CENTER)
sub = ParagraphStyle("st", parent=body, alignment=TA_CENTER, fontSize=8.2, leading=10.5)
cap = ParagraphStyle("cap", parent=small, fontName="DVI", alignment=TA_CENTER, spaceAfter=4)

HEAD = colors.HexColor("#1F3B5C")


def table(rows, widths, font=6.8, head=True, zebra=True):
    data = [[Paragraph(str(c), ParagraphStyle("x", parent=cell, fontSize=font, leading=font + 1.6,
                       fontName="DVB" if (head and i == 0) else "DV",
                       textColor=colors.white if (head and i == 0) else colors.black))
             for c in r] for i, r in enumerate(rows)]
    t = Table(data, colWidths=widths, repeatRows=1)
    st = [("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#9AA8B8")),
          ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
          ("TOPPADDING", (0, 0), (-1, -1), 1.6), ("BOTTOMPADDING", (0, 0), (-1, -1), 1.6),
          ("LEFTPADDING", (0, 0), (-1, -1), 2.5), ("RIGHTPADDING", (0, 0), (-1, -1), 2.5)]
    if head:
        st.append(("BACKGROUND", (0, 0), (-1, 0), HEAD))
    if zebra:
        for i in range(1, len(rows)):
            if i % 2 == 0:
                st.append(("BACKGROUND", (0, i), (-1, i), colors.HexColor("#EEF2F7")))
    t.setStyle(TableStyle(st))
    return t


def img(path, width):
    from PIL import Image as PI
    w, h = PI.open(path).size
    return Image(str(path), width=width, height=width * h / w)


summ = json.loads((E / "dataset_summary.json").read_text())
man = json.loads((ROOT / "saved_models/weights_manifest.json").read_text())
res = pd.read_csv(E / "lab3_baselines_table.csv")
ext = pd.read_csv(E / "external_device_table.csv")
leak = pd.read_csv(E / "split_leakage_check.csv")
W = A4[0] - 3.0 * cm
story = []

# ------------------------------------------------------------------ header
story += [Paragraph("Sign2Voice-PK — Lab Assignment 3 Technical Report", title),
          Paragraph("Literature-Backed Baseline Deep Learning Models, Weight Archiving &amp; Multi-Metric Benchmarking", sub),
          Paragraph("AIC380 Artificial Neural Networks &amp; Deep Learning (Lab) · Instructor: Ms. Maryam Bibi · "
                    "COMSATS University Islamabad, Attock Campus · Fall 2026", sub),
          Paragraph("Group: Maryam Yaseen (FA23-BCS-058), Ayesha Ahmed Saeed (FA23-BCS-018) · "
                    "Repository: github.com/maryamyaseen0209/Sign2Voice · Release tag: <b>v1.0-lab3</b>", sub),
          Spacer(1, 4)]

# ------------------------------------------------------------------ 1
story.append(Paragraph("1. Problem Specification", h1))
story.append(Paragraph(
    "Sign2Voice-PK recognises an isolated, dynamic Pakistan Sign Language (PSL) word from a sequence of MediaPipe "
    "hand landmarks. <b>Input tensor:</b> [batch, 60, 126] — 60 frames × (2 hands × 21 landmarks × x, y, z). "
    f"<b>Output space:</b> {summ['classes']} word classes (softmax over logits). <b>Loss:</b> categorical "
    "cross-entropy. <b>Dataset:</b> Dynamic Word-Level PSL Dataset (SignSpeak team, Hugging Face, DOI 10.57967/hf/8164, "
    f"Apache-2.0), pinned revision {summ['revision'][:10]}. The V2 archive holds three recording setups: "
    f"<i>laptop</i> (primary, 50 takes per word), <i>mobile</i> phone and a separate <i>webcam</i> session. "
    "Only laptop clips are used for training/validation/test; the other two are kept as unseen-device stress tests.", body))

# ------------------------------------------------------------------ 2
story.append(Paragraph("2. Literature Survey (2024–2026 peer-reviewed journals)", h1))
lit = [["Paper (journal, publisher)", "Dataset", "Architecture", "Evaluation metrics / key result", "Our baseline"],
       ["[1] Mujeeb et al., 2024, <i>Eng. Appl. of AI</i> 135:108761 (Elsevier)",
        "PSL Urdu alphabet: 36 static + dynamic gestures, MediaPipe landmarks",
        "Dense NN on landmarks (static) and sequence model (dynamic); web app",
        "Accuracy; 99.9% static, 100% dynamic gestures", "Landmark input, Temporal CNN"],
       ["[2] Naz et al., 2025, <i>Comput. Vis. Image Underst.</i> 260:104458 (Elsevier)",
        "PakSign: 1,280+ skeleton sequences, 52 Urdu signs, 5 signers",
        "Benchmarks existing SLR models; proposes Efficient-Sign (graph-enhanced)",
        "Accuracy, params, FLOPs; signer-diverse + cross-dataset tests", "All 4; params/latency reporting"],
       ["[3] Algethami et al., 2025, <i>Sensors</i> 25(9):2916 (MDPI)",
        "Custom ArSL, 30 sentences, MediaPipe keypoints",
        "TCN vs. enhanced RNN-BiLSTM",
        "Accuracy, precision, recall, F1; TCN and BiLSTM both high", "Temporal CNN, BiLSTM"],
       ["[4] Kanwal et al., 2026, <i>J. Electr. Comput. Eng.</i> 2415428 (Wiley)",
        "Dynamic PSL: 2,220 sequences, 20 classes, 20 participants, 5 sessions",
        "YOLOv8 hand crops + LSTM; GRU and 3D-CNN ablations",
        "LOSO accuracy 93.04%, macro-F1 0.930; cross-session 95.62%; cross-environment 91.18%",
        "BiLSTM, BiGRU; group/session split"],
       ["[5] Cherrate et al., 2026, <i>Algorithms</i> 19(5):399 (MDPI)",
        "WLASL subset, 37 classes, data-constrained",
        "Identical-condition comparison: RNN, LSTM, GRU, Transformer encoder",
        "Accuracy (5 seeds), P/R/F1, confusion matrix; LSTM 90.0%, GRU 89.1%, Transformer 87.1%",
        "BiGRU, Transformer; fair-comparison protocol"]]
story.append(table(lit, [3.6 * cm, 3.4 * cm, 3.6 * cm, 4.1 * cm, W - 14.7 * cm], font=6.4))
story.append(Paragraph(
    "Take-aways: landmark sequences + temporal networks are the standard for dynamic PSL [1,4]; recent work insists "
    "on signer/session-independent evaluation [2,4] and on comparing architectures under identical conditions [5]. "
    "We therefore benchmark one convolutional, two recurrent and one attention baseline under one protocol.", body))

# ------------------------------------------------------------------ 3
story.append(Paragraph("3. Leakage-Free Data Pipeline (src/data_pipeline.py)", h1))
ex = summ["excluded_by_reason"]
story.append(Paragraph(
    f"The pipeline reads {summ['clips_read']:,} clips, checks frame order, shape, NaN/inf values and empty sequences, "
    f"and removes: {ex.get('entirely zero (no hand detected)', 0)} all-zero clips, "
    f"{ex.get('shorter than 15 frames', 0)} clips shorter than 15 frames, the publisher placeholder class "
    f"<i>test_word</i> ({ex.get('placeholder class excluded by config', 0)} clips) and classes with fewer than 20 clips "
    f"({ex.get('class below minimum sample count', 0)} clips). Exact duplicates are checked by SHA-256 across all subsets. "
    f"{summ['clips_kept_primary']:,} laptop clips remain, resampled to 60 frames. "
    "<b>Split strategy (video-group split):</b> the 50 takes of each word were recorded back-to-back, so neighbouring "
    "takes are near-copies. Takes are grouped into blocks of 5 consecutive recordings and a whole block goes to exactly "
    "one split (7 blocks train, 3 shared between validation and test; seed 42). The StandardScaler is fitted on training "
    "frames only. scaler.pkl, class_map.json, split_indices.json and split_assignments.csv are saved in "
    "saved_models/preprocessors/, so Lab 4 loads the identical test set through <i>load_splits()</i>.", body))
sc = summ["split_counts"]; gp = summ["groups_per_split"]
lk = leak.set_index("split")
r_old, r_new = lk.iloc[0], lk.iloc[1]
split_rows = [["Split verification", "Train", "Validation", "Test"],
              ["Clips (all 67 classes present)", sc["train"], sc["validation"], sc["test"]],
              ["Recording groups (no group in two splits)", gp["train"], gp["validation"], gp["test"]],
              ["Share of clips", f"{sc['train']/sum(sc.values()):.1%}", f"{sc['validation']/sum(sc.values()):.1%}",
               f"{sc['test']/sum(sc.values()):.1%}"]]
leak_rows = [["Leakage check (test clip → nearest train clip)", "Random split", "Group split"],
             ["Nearest neighbour is an adjacent take of same word", f"{r_old.nn_is_adjacent_take_rate:.1%}",
              f"{r_new.nn_is_adjacent_take_rate:.1%}"],
             ["Mean nearest-neighbour distance (z-units)", f"{r_old.mean_nn_distance:.2f}", f"{r_new.mean_nn_distance:.2f}"]]
story.append(Spacer(1, 2)); story.append(Table([[table(split_rows, [4.6 * cm, 1.2 * cm, 1.4 * cm, 1.1 * cm]),
                     table(leak_rows, [5.3 * cm, 1.6 * cm, 1.6 * cm])]],
                   colWidths=[8.6 * cm, W - 8.6 * cm], style=[("VALIGN", (0, 0), (-1, -1), "TOP"),
                                                             ("LEFTPADDING", (0, 0), (-1, -1), 0)]))
story.append(Paragraph(
    f"With a random split, {r_old.nn_is_adjacent_take_rate:.0%} of test clips have a neighbouring take as their closest "
    f"training clip; the group split cuts this to {r_new.nn_is_adjacent_take_rate:.1%}. Signer IDs are not published, "
    "so the split is session/take-group independent, not signer-independent (stated as a limitation).", small))

# ------------------------------------------------------------------ 4
story.append(Paragraph("4. Four Baselines and Weight Archiving (src/baselines/)", h1))
story.append(Paragraph(
    "<b>Temporal CNN</b> (2 Conv1D layers, k = 3 and 5, BatchNorm, global average pooling); <b>BiLSTM</b> and "
    "<b>BiGRU</b> (linear projection to 128, 2 bidirectional layers, mean pooling); <b>Transformer Encoder</b> "
    "(projection, learned positional embedding, 2 layers, 4 heads, FFN 512). Identical conditions for all four: same "
    "split and scaler, AdamW (lr 1e-3, weight decay 1e-4), batch 32, dropout 0.2, gradient clipping 5.0, "
    "ReduceLROnPlateau (×0.5, patience 4), early stopping (patience 8) and a best-checkpoint callback on validation "
    "Macro-F1, maximum 50 epochs, seed 42. Each best checkpoint is reloaded into a fresh model and its outputs are "
    "asserted identical before saving. File names, parameters, size, framework, best validation epoch and SHA-256 are "
    "recorded in saved_models/weights_manifest.json.", body))
mrows = [["ID", "Model", "Weights file", "Params", "Size (MB)", "Best val epoch / run", "Val Macro-F1", "Train time (CPU)"]]
for m in man["models"]:
    mrows.append([m["baseline_id"].replace("baseline_", "B"), m["model"], m["file"], f"{m['params']:,}",
                  f"{m['size_MB']:.2f}", f"{m['best_val_epoch']} / {m['epochs_trained']}",
                  f"{m['best_val_macro_f1']:.4f}", f"{m['train_time_s']:.0f} s"])
story.append(KeepTogether(table(mrows, [0.8 * cm, 2.8 * cm, 4.6 * cm, 1.5 * cm, 1.3 * cm, 2.2 * cm, 1.7 * cm, W - 14.9 * cm])))
story.append(Spacer(1, 3))
curves = Table([[img(E / "learning_curves" / f"{k}_learning_curves.png", W / 2 - 4) for k in ("temporal_cnn", "bilstm")],
                [img(E / "learning_curves" / f"{k}_learning_curves.png", W / 2 - 4) for k in ("bigru", "transformer")]],
               colWidths=[W / 2, W / 2], style=[("LEFTPADDING", (0, 0), (-1, -1), 1), ("RIGHTPADDING", (0, 0), (-1, -1), 1)])
story.append(KeepTogether([curves, Paragraph("Figure 1. Learning curves; dashed line = saved best epoch. All four converge "
                                             "cleanly; train F1 reaches ~1.0 while validation plateaus.", cap)]))

# ------------------------------------------------------------------ 5
story.append(Paragraph("5. Multi-Metric Benchmark on the Locked Test Set (src/metrics.py)", h1))
story.append(Paragraph(
    f"src/metrics.py reloads every checkpoint from saved_models/baselines/, verifies its SHA-256 against the manifest, and "
    f"evaluates the {sc['test']} held-out test clips. Latency is the median of 100 single-sample forward passes after 10 "
    "warm-ups on CPU (p95 also stored).", body))
rr = [["Model", "Acc.", "Bal. acc.", "Macro P", "Macro R", "Macro-F1", "Wtd. F1", "ROC-AUC", "PR-AUC",
       "Top-5", "ECE", "Params (M)", "Latency (ms)"]]
best = res.macro_f1.max()
for r in res.itertuples():
    f1 = f"<b>{r.macro_f1:.4f}</b>" if r.macro_f1 == best else f"{r.macro_f1:.4f}"
    rr.append([r.model, f"{r.accuracy:.4f}", f"{r.balanced_accuracy:.4f}", f"{r.macro_precision:.4f}",
               f"{r.macro_recall:.4f}", f1, f"{r.weighted_f1:.4f}", f"{r.roc_auc_macro_ovr:.4f}",
               f"{r.pr_auc_macro:.4f}", f"{r.top5_accuracy:.4f}", f"{r.ece:.3f}", f"{r.params_M:.3f}",
               f"{r.latency_ms_per_sample:.2f}"])
story.append(table(rr, [2.6 * cm] + [(W - 2.6 * cm) / 12] * 12, font=6.5))
story.append(Spacer(1, 4))
story.append(img(E / "comparison_metrics.png", W * 0.95))
story.append(Paragraph("Figure 2. Held-out test metrics per baseline (y-axis zoomed to 0.93–1.0).", cap))
story.append(Table([[img(E / "per_class_f1_hardest.png", W * 0.52), img(E / "transformer" / "confusion_matrix.png", W * 0.45)]],
                   colWidths=[W * 0.54, W * 0.46]))
story.append(Paragraph("Figure 3. Left: the 15 hardest words (test F1 per baseline). Right: row-normalised confusion matrix of the "
                       "best model; all four matrices (PNG + CSV) are in experiments/&lt;model&gt;/.", cap))
er = [["Model", "Test (laptop) Macro-F1", "Mobile phone Macro-F1 (n=%d)" % ext[ext.eval_set == "mobile_data"].n.iloc[0],
       "Separate webcam Macro-F1 (n=%d)" % ext[ext.eval_set == "webcam_data"].n.iloc[0]]]
for r in res.itertuples():
    mo = ext[(ext.model == r.model) & (ext.eval_set == "mobile_data")].iloc[0]
    we = ext[(ext.model == r.model) & (ext.eval_set == "webcam_data")].iloc[0]
    er.append([r.model, f"{r.macro_f1:.3f}", f"{mo.macro_f1:.3f} (−{r.macro_f1 - mo.macro_f1:.3f})",
               f"{we.macro_f1:.3f} (−{r.macro_f1 - we.macro_f1:.3f})"])
story.append(table(er, [4 * cm, 3.6 * cm, (W - 7.6 * cm) / 2, (W - 7.6 * cm) / 2]))
story.append(Spacer(1, 3))
story.append(img(E / "cross_device_macro_f1.png", W * 0.8))
story.append(Paragraph("Table 4 / Figure 4. The same saved weights on recording devices never seen in training (same 67 words).", cap))

# ------------------------------------------------------------------ 6
story.append(Paragraph("6. Gap Analysis — failure modes the Lab 4 model must solve", h1))
f1c = pd.read_csv(E / "per_class_f1_all_models.csv", index_col=0)
worst = f1c.mean(axis=1).sort_values().head(5)
tcn = res.set_index("model")
gaps = [
    ("Cross-device collapse (main gap).",
     f"Same-device Macro-F1 is 0.975–0.993, but on phone recordings it falls to "
     f"{ext[ext.eval_set=='mobile_data'].macro_f1.min():.2f}–{ext[ext.eval_set=='mobile_data'].macro_f1.max():.2f} and on the "
     f"separate webcam to {ext[ext.eval_set=='webcam_data'].macro_f1.min():.2f}–{ext[ext.eval_set=='webcam_data'].macro_f1.max():.2f}. "
     "The baselines learn absolute camera-space coordinates (position, scale and angle of the hands in that one setup), "
     "not the sign itself. The recurrent models suffer most (BiLSTM loses 0.65 Macro-F1 on mobile)."),
    ("Over-fitting to the training takes.",
     "All recurrent/attention models reach train Macro-F1 = 1.000 within 10–20 epochs while validation stops at "
     f"0.960–0.984 (BiLSTM gap +0.040). No augmentation or invariance is used, so the networks memorise 35 takes per word."),
    ("Hard, similar signs.",
     "Lowest mean test F1: " + ", ".join(f"{k} ({v:.2f})" for k, v in worst.items()) +
     "; frequent confusions crow→left_hand, all→nailcutter, shower→also — signs with similar hand shape whose "
     "difference lies in finger detail or motion direction, which mean pooling over time blurs."),
    ("Latency/size trade-off.",
     f"BiGRU and BiLSTM are 9–20× slower than the Temporal CNN ({tcn.loc['BiGRU','latency_ms_per_sample']:.1f} and "
     f"{tcn.loc['BiLSTM','latency_ms_per_sample']:.1f} ms vs {tcn.loc['Temporal CNN','latency_ms_per_sample']:.2f} ms per clip) "
     "and 4–5× larger, yet less accurate — sequential recurrence is the wrong cost for a real-time web demo."),
]
for i, (a, b) in enumerate(gaps, 1):
    story.append(Paragraph(f"<b>G{i}. {a}</b> {b}", body))
story.append(Paragraph(
    "<b>Lab 4 direction:</b> a compact convolution + attention model (keeping the speed of the Temporal CNN and the "
    "context of the Transformer) trained on <i>wrist-centred, scale-normalised</i> landmarks with explicit velocity "
    "features and geometric augmentation (rotation, scaling, mirroring, temporal jitter). Success is measured with this "
    "same src/metrics.py on the same locked test set <i>and</i> on the mobile/webcam sets, with an ablation per component.", body))
story.append(Paragraph(
    "<b>Limitations:</b> one seed; no signer IDs (split is take-group independent, not signer-independent); "
    "latency is CPU forward pass only.", small))

# ------------------------------------------------------------------ refs
story.append(Paragraph("References", h1))
refs = [
    "[1] A. A. Mujeeb, A. H. Khan, S. Khalid, M. S. Mirza, S. J. Khan, “A neural-network based web application on real-time recognition of Pakistani sign language,” <i>Engineering Applications of Artificial Intelligence</i>, vol. 135, 108761, 2024. doi:10.1016/j.engappai.2024.108761",
    "[2] N. Naz, M. Salman, F. Ayub, Z. A. Asif, S. Ali, “PakSign: Advancing dynamic Pakistani Sign Language Recognition with a novel skeleton-based dataset and graph-enhanced architectures,” <i>Computer Vision and Image Understanding</i>, vol. 260, 104458, 2025. doi:10.1016/j.cviu.2025.104458",
    "[3] N. Algethami, R. Farhud, M. Alghamdi, H. Almutairi, M. Sorani, N. Aleisa, “Continuous Arabic Sign Language Recognition Models,” <i>Sensors</i>, vol. 25, no. 9, 2916, 2025. doi:10.3390/s25092916",
    "[4] T. Kanwal, R. M. Yousaf, S. Altaf, S. Ali, D. Shah, M. Tahir, “Real-Time Recognition of Dynamic Gestures in Pakistan Sign Language Using YOLO and LSTM Networks,” <i>Journal of Electrical and Computer Engineering</i>, vol. 2026, 2415428, 2026. doi:10.1155/jece/2415428",
    "[5] M. Cherrate, I. El Manaa, M. A. Sabri, Y. Abouch, A. Yahyaouy, A. Aarab, “Efficient Temporal Modeling for Real-World Sign Language Recognition: A Comparative Study Under Data-Constrained Scenarios,” <i>Algorithms</i>, vol. 19, no. 5, 399, 2026. doi:10.3390/a19050399",
    "[6] M. U. K. Sherwani (SignSpeak team), “Dynamic Word Level Pakistan Sign Language Dataset,” Hugging Face, 2025. doi:10.57967/hf/8164",
]
for r in refs:
    story.append(Paragraph(r, small))


def footer(c, d):
    c.saveState(); c.setFont("DV", 7); c.setFillColor(colors.grey)
    c.drawString(1.5 * cm, 0.8 * cm, "AIC380 Lab Assignment 3 · Sign2Voice-PK · v1.0-lab3")
    c.drawRightString(A4[0] - 1.5 * cm, 0.8 * cm, f"Page {d.page}")
    c.restoreState()


doc = SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=1.5 * cm, rightMargin=1.5 * cm, topMargin=1.2 * cm,
                        bottomMargin=1.3 * cm, title="Sign2Voice-PK Lab 3 Technical Report",
                        author="Maryam Yaseen, Ayesha Ahmed Saeed")
doc.build(story, onFirstPage=footer, onLaterPages=footer)
print("pages written")
