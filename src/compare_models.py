"""[ASSIGNMENT 4 · Module 6]  Module 6 — unified comparison: 4 Lab 3 baselines vs. proposed MATS-Net.

Run:  python -m src.compare_models            (after train_proposed.py)

Uses the SAME src/metrics.py functions and the SAME locked test set as Lab 3, and measures
latency for every model in one process under identical settings (batch 1, 10 warm-ups, 100 runs).

Outputs (experiments/):
  lab4_master_comparison.csv         Master Comparison Table (template columns + extras)
  lab4_roc_pr_curves.png             micro-averaged ROC and PR curves, all 5 models
  lab4_tradeoff.png                  accuracy vs latency vs robustness
  mats_net/confusion_matrix.png|csv  confusion matrix + per-class report of the proposed model
  lab4_failure_audit.csv / .png      5 concrete failure cases with measured root-cause evidence
"""
from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import auc, classification_report, confusion_matrix, precision_recall_curve, roc_curve
from sklearn.preprocessing import label_binarize

from .data_pipeline import load_splits
from .metrics import (classification_metrics, count_parameters, load_checkpoint_model, measure_latency,
                      plot_confusion_matrix, predict_proba)
from .utils import file_sha256, get_device, load_config, load_json

REFS = {"Temporal CNN": "Temporal CNN / TCN — Algethami et al., Sensors 2025",
        "BiLSTM": "BiLSTM — Kanwal et al., J. Electr. Comput. Eng. 2026",
        "BiGRU": "BiGRU — Cherrate et al., Algorithms 2026",
        "Transformer Encoder": "Transformer Encoder — Cherrate et al., Algorithms 2026",
        "MATS-Net": "MATS-Net (ours): HGN + multi-scale residual SE + attention pooling"}


def collect_models(cfg):
    man = load_json(cfg["paths"]["manifest"])
    out = [("Baseline %s" % m["baseline_id"].split("_")[1], m["model"], cfg["paths"]["baselines_dir"] / m["file"], m["sha256"])
           for m in man["models"]]
    p = man["proposed"]
    out.append(("Proposed (Ours)", p["model"], cfg["paths"]["proposed_dir"] / p["file"], p["sha256"]))
    return out


def failure_audit(cfg, data, model, prob_test, device, exp, K):
    """Pick 5 failures: every proposed-model error on the locked test set, topped up with the most
    confident errors on unseen phone recordings, and attach measurable root-cause evidence."""
    from .inference import ModelPredictor
    names = data["class_names"]
    scaler_mean, scaler_scale = model.hgn.mean.cpu().numpy(), model.hgn.scale.cpu().numpy()
    Xtr, ytr = data["train"]

    def raw(x):
        return x * scaler_scale + scaler_mean

    with torch.no_grad():   # class prototypes in the model's own hand-geometry feature space
        feats = torch.cat([model.hgn(torch.from_numpy(Xtr[i:i + 256]).to(device)).mean(1).cpu()
                           for i in range(0, len(Xtr), 256)]).numpy()
    proto = np.stack([feats[ytr == c].mean(0) for c in range(K)])
    motion_tr = np.abs(np.diff(raw(Xtr), axis=1)).sum((1, 2))
    class_motion = np.array([motion_tr[ytr == c].mean() for c in range(K)])

    # candidate failures: locked test first, then the unseen phone / webcam sets
    cases, pools = [], []
    Xte, yte = data["test"]
    for i in np.flatnonzero(prob_test.argmax(1) != yte):
        cases.append(("locked test", Xte[i], int(yte[i]), prob_test[i], int(i)))
    ext_pred = {}
    for key, label in (("external_mobile_data", "unseen phone"), ("external_webcam_data", "unseen webcam")):
        if key in data:
            Xe, ye = data[key]
            pe = predict_proba(model, Xe, device)
            ext_pred[label] = (ye, pe.argmax(1))
            for i in np.flatnonzero(pe.argmax(1) != ye):
                pools.append((label, int(ye[i]), int(pe[i].argmax()), float(pe[i].max()), Xe[i], pe[i], int(i)))
    if len(cases) < 5:   # one case per distinct confusion, most frequent confusions first, distinct true words
        pair_count = pd.Series([(s, t, p) for s, t, p, *_ in pools]).value_counts()
        used = {c[2] for c in cases}
        for (src, t, pr), cnt in pair_count.items():
            if len(cases) >= 5:
                break
            if t in used:
                continue
            best = max((c for c in pools if c[0] == src and c[1] == t and c[2] == pr), key=lambda c: c[3])
            cases.append((src, best[4], t, best[5], best[6]))
            used.add(t)

    def device_pattern(source, true, pred):
        """How often the same confusion happens for this word on each device."""
        out = []
        for label, (ye, pe) in ext_pred.items():
            m = ye == true
            if m.any():
                out.append(f"{label}: {int((pe[m] == pred).sum())}/{int(m.sum())} '{names[true]}' clips -> '{names[pred]}', "
                           f"{int((pe[m] == true).sum())}/{int(m.sum())} correct")
        return out

    predictor = ModelPredictor()
    rows = []
    fig, axes = plt.subplots(len(cases), 1, figsize=(13, 3.6 * len(cases)))
    for n, (source, x, true, p, idx) in enumerate(cases, 1):
        pred = int(p.argmax())
        r = raw(x)
        present = (np.abs(r.reshape(60, 2, 63)).sum(-1) > 1e-4)
        motion = np.abs(np.diff(r, axis=0)).sum()
        with torch.no_grad():
            f = model.hgn(torch.from_numpy(x[None]).to(device)).mean(1).cpu().numpy()[0]
        d_true, d_pred = np.linalg.norm(f - proto[true]), np.linalg.norm(f - proto[pred])
        proto_sim = float(np.dot(proto[true], proto[pred]) / (np.linalg.norm(proto[true]) * np.linalg.norm(proto[pred])))
        causes = []
        if present.any(1).mean() < 0.85:
            causes.append(f"hands missing in {100 * (1 - present.any(1).mean()):.0f}% of frames (tracking loss)")
        if motion / class_motion[true] < 0.6:
            causes.append(f"only {motion / class_motion[true]:.0%} of the usual motion for '{names[true]}' (incomplete sign)")
        elif motion / class_motion[true] > 1.6:
            causes.append(f"{motion / class_motion[true]:.1f}x the usual motion (extra movement / transition frames)")
        if d_pred < d_true:
            causes.append(f"clip lies closer to the '{names[pred]}' prototype than to its own class "
                          f"(distance {d_pred:.2f} vs {d_true:.2f})")
        if proto_sim > 0.9:
            causes.append(f"'{names[true]}' and '{names[pred]}' have near-identical hand shapes (prototype cosine {proto_sim:.2f})")
        if p.max() < 0.5:
            causes.append(f"low confidence ({p.max():.2f}) — the model was unsure")
        pattern = device_pattern(source, true, pred)
        if source != "locked test":
            ye, pe = ext_pred[source]
            m = ye == true
            share = float((pe[m] == pred).mean())
            other_ok = [float((p2[y2 == true] == true).mean()) for l2, (y2, p2) in ext_pred.items()
                        if l2 != source and (y2 == true).any()]
            if share > 0.6 and other_ok and other_ok[0] > 0.9:
                causes.insert(0, f"systematic: {share:.0%} of '{names[true]}' clips from this device become '{names[pred]}' "
                                 f"while the other device is {other_ok[0]:.0%} correct -> likely label noise / recording "
                                 f"difference in the publisher's {source.split()[1]} subset")
            elif share > 0.3:
                causes.insert(0, f"device-specific: {share:.0%} of '{names[true]}' clips from this device are confused the same way")
        if not causes:
            causes.append("signing-style variation not covered by the training takes")
        rows.append({"case": n, "source": source, "index": idx, "true": names[true], "predicted": names[pred],
                     "confidence": round(float(p.max()), 3), "true_class_prob": round(float(p[true]), 3),
                     "true_class_rank": int((p > p[true]).sum() + 1),
                     "frames_with_hands": round(float(present.any(1).mean()), 3),
                     "motion_vs_class_mean": round(float(motion / class_motion[true]), 2),
                     "prototype_cosine_true_vs_pred": round(proto_sim, 3), "same_word_by_device": " | ".join(pattern),
                     "root_cause_evidence": "; ".join(causes)})
        png = exp / "failure_cases" / f"case_{n}.png"
        prob = p
        imp = predictor.landmark_importance(r.astype(np.float32), pred)
        with torch.no_grad():
            _, att = model(torch.from_numpy(x[None]).to(device), return_attention=True)
        predictor.plot_explanation(r.astype(np.float32), att[0].cpu().numpy(), imp, prob, png,
                                   title=f"Case {n} ({source}): true '{names[true]}' → predicted '{names[pred]}' "
                                         f"(confidence {p.max():.2f})")
        axes[n - 1].imshow(plt.imread(png)); axes[n - 1].axis("off")
    fig.tight_layout(); fig.savefig(exp / "lab4_failure_audit.png", dpi=110); plt.close(fig)
    pd.DataFrame(rows).to_csv(exp / "lab4_failure_audit.csv", index=False)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description="Lab 4 unified comparison")
    parser.add_argument("--config", default="configs/config.yaml")
    cfg = load_config(parser.parse_args().config)
    device, exp, ev = get_device(), cfg["paths"]["experiments_dir"], cfg["evaluation"]
    data = load_splits(cfg)
    K, names = len(data["class_names"]), data["class_names"]
    Xte, yte = data["test"]
    onehot = label_binarize(yte, classes=np.arange(K))

    rows, curves, proposed = [], {}, None
    for category, name, path, sha in collect_models(cfg):
        assert file_sha256(path) == sha, f"{path.name} differs from weights_manifest.json"
        model, ck = load_checkpoint_model(path, device)
        prob = predict_proba(model, Xte, device)
        m = classification_metrics(yte, prob, K, ev["top_k"])
        lat, p95 = measure_latency(model, torch.from_numpy(Xte[:1]), device, ev["latency_warmup"], ev["latency_repeats"])
        ext = {k.replace("external_", ""): classification_metrics(v[1], predict_proba(model, v[0], device), K)["macro_f1"]
               for k, v in data.items() if k.startswith("external_")}
        rows.append({"Category": category, "Model": name, "Reference / design": REFS.get(name, name),
                     "Params (M)": count_parameters(model) / 1e6, "Accuracy": m["accuracy"],
                     "Precision (macro)": m["macro_precision"], "Recall (macro)": m["macro_recall"],
                     "Macro-F1": m["macro_f1"], "Weighted-F1": m["weighted_f1"], "Balanced accuracy": m["balanced_accuracy"],
                     "ROC-AUC (macro OvR)": m["roc_auc_macro_ovr"], "PR-AUC (macro)": m["pr_auc_macro"],
                     "Top-5 accuracy": m["top5_accuracy"], "Log-loss": m["log_loss"], "ECE": m["ece"],
                     "Latency (ms/sample)": lat, "Latency p95 (ms)": p95, "Test errors (of %d)" % len(yte): int((prob.argmax(1) != yte).sum()),
                     "Phone Macro-F1": ext.get("mobile_data"), "Webcam Macro-F1": ext.get("webcam_data"),
                     "Cross-device Macro-F1": float(np.mean(list(ext.values())))})
        fpr, tpr, _ = roc_curve(onehot.ravel(), prob.ravel())
        pr, rc, _ = precision_recall_curve(onehot.ravel(), prob.ravel())
        curves[name] = (fpr, tpr, auc(fpr, tpr), rc, pr, auc(rc, pr))
        if ck["model_key"] == "mats_net":
            proposed = (model, prob)
        print(f"{name:20s} F1 {m['macro_f1']:.4f} | cross-device {rows[-1]['Cross-device Macro-F1']:.4f} | {lat:.2f} ms")

    table = pd.DataFrame(rows)
    table.to_csv(exp / "lab4_master_comparison.csv", index=False, float_format="%.4f")

    # ROC / PR curves (micro-average over 67 one-vs-rest problems)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.4))
    for name, (fpr, tpr, a1, rc, pr, a2) in curves.items():
        lw = 2.4 if name == "MATS-Net" else 1.2
        ax[0].plot(fpr, tpr, lw=lw, label=f"{name} (AUC {a1:.4f})")
        ax[1].plot(rc, pr, lw=lw, label=f"{name} (AUC {a2:.4f})")
    ax[0].set(xscale="log", xlim=(1e-4, 1), ylim=(0.95, 1.002), xlabel="False positive rate (log)", ylabel="True positive rate",
              title="ROC — micro-average, locked test set")
    ax[1].set(xlim=(0.8, 1.001), ylim=(0.5, 1.01), xlabel="Recall", ylabel="Precision", title="Precision-Recall — micro-average")
    for a in ax:
        a.legend(fontsize=7, loc="lower right"); a.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(exp / "lab4_roc_pr_curves.png", dpi=140); plt.close(fig)

    # trade-off plot
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    for _, r in table.iterrows():
        star = r["Model"] == "MATS-Net"
        xy = (r["Latency (ms/sample)"], r["Macro-F1"] * 100)
        ax[0].scatter(*xy, s=260 if star else 110, marker="*" if star else "o")
        ax[0].annotate(r["Model"], xy, textcoords="offset points", xytext=(6, 4), fontsize=8)
    ax[0].set_ylim(top=100.3)
    ax[0].set(xscale="log", xlabel="Latency, ms per clip (CPU, log)", ylabel="Test Macro-F1 (%)",
              title="Accuracy vs latency (top-left is best)")
    t = table.set_index("Model")[["Macro-F1", "Phone Macro-F1", "Webcam Macro-F1"]]
    t.columns = ["Locked test", "Unseen phone", "Unseen webcam"]
    t.plot.bar(ax=ax[1], rot=12, ylim=(0, 1.05), title="Macro-F1: same device vs unseen devices")
    ax[1].legend(fontsize=8, loc="lower left")
    fig.tight_layout(); fig.savefig(exp / "lab4_tradeoff.png", dpi=140); plt.close(fig)

    # proposed model: confusion matrix + per-class report
    model, prob = proposed
    out = exp / "mats_net"; out.mkdir(exist_ok=True)
    pred = prob.argmax(1)
    cm = confusion_matrix(yte, pred, labels=np.arange(K))
    pd.DataFrame(cm, index=names, columns=names).to_csv(out / "confusion_matrix.csv")
    plot_confusion_matrix(cm, names, out / "confusion_matrix.png", f"MATS-Net — locked test set (n={len(yte)})")
    pd.DataFrame(classification_report(yte, pred, labels=np.arange(K), target_names=names, output_dict=True,
                                       zero_division=0)).T.to_csv(out / "per_class_report.csv")
    audit = failure_audit(cfg, data, model, prob, device, exp, K)
    print(table[["Category", "Model", "Params (M)", "Accuracy", "Macro-F1", "Cross-device Macro-F1", "Latency (ms/sample)"]].to_string(index=False))
    print(audit[["case", "source", "true", "predicted", "confidence", "root_cause_evidence"]].to_string(index=False))


if __name__ == "__main__":
    main()
