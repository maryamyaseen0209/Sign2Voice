"""[ASSIGNMENT 3 · Module 3 — reused unchanged by Assignment 4]  Module 3 — shared multi-metric evaluation (reused unchanged in Lab 4).

Run after training:  python -m src.metrics

For every checkpoint listed in saved_models/weights_manifest.json it reloads the
weights, evaluates the held-out test split (plus the cross-device external sets),
and writes:
  experiments/lab3_baselines_table.csv     one row per baseline, all metrics
  experiments/external_device_table.csv     same models on phone / webcam recordings
  experiments/<model>/confusion_matrix.png  + per-class report and test predictions
  experiments/comparison_metrics.png, complexity_latency.png, per_class_f1.png
  experiments/gap_analysis.md               failure modes measured from the results
"""
from __future__ import annotations

import argparse
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             classification_report, confusion_matrix, log_loss,
                             precision_recall_fscore_support, roc_auc_score, top_k_accuracy_score)
from sklearn.preprocessing import label_binarize

from .baselines import BASELINES, build_model
from .utils import file_sha256, get_device, load_config, load_json, save_json

METRIC_COLUMNS = ["accuracy", "balanced_accuracy", "macro_precision", "macro_recall", "macro_f1",
                  "weighted_precision", "weighted_recall", "weighted_f1", "roc_auc_macro_ovr",
                  "pr_auc_macro", "top5_accuracy", "log_loss", "ece"]


# --------------------------------------------------------------------------- core metrics
def expected_calibration_error(y_true, y_prob, bins: int = 15) -> float:
    conf, pred = y_prob.max(1), y_prob.argmax(1)
    correct = (pred == y_true).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(ece)


def classification_metrics(y_true: np.ndarray, y_prob: np.ndarray, num_classes: int, top_k: int = 5) -> dict:
    """All Lab 3 classification metrics from true labels and class probabilities.

    Precision/recall/F1, ROC-AUC and PR-AUC are averaged over the classes present in
    ``y_true`` (all 67 on the test split), so they stay well defined on the external
    device sets, which miss a few classes. ROC/PR-AUC are one-vs-rest.
    """
    labels = np.arange(num_classes)
    present = np.unique(y_true)
    y_pred = y_prob.argmax(1)
    out = {"accuracy": accuracy_score(y_true, y_pred),
           "balanced_accuracy": balanced_accuracy_score(y_true, y_pred)}
    for avg in ("macro", "weighted"):
        p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, labels=present,
                                                     average=avg, zero_division=0)
        out.update({f"{avg}_precision": p, f"{avg}_recall": r, f"{avg}_f1": f})
    onehot = label_binarize(y_true, classes=labels)
    out["roc_auc_macro_ovr"] = float(np.mean([roc_auc_score(onehot[:, c], y_prob[:, c]) for c in present]))
    out["pr_auc_macro"] = float(np.mean([average_precision_score(onehot[:, c], y_prob[:, c]) for c in present]))
    out["top5_accuracy"] = top_k_accuracy_score(y_true, y_prob, k=top_k, labels=labels)
    out["log_loss"] = log_loss(y_true, np.clip(y_prob, 1e-12, 1), labels=labels)
    out["ece"] = expected_calibration_error(y_true, y_prob)
    return {k: float(v) for k, v in out.items()}


def count_parameters(model: torch.nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


@torch.inference_mode()
def predict_proba(model, X: np.ndarray, device, batch_size: int = 256) -> np.ndarray:
    model.eval()
    probs = [model(torch.from_numpy(X[i:i + batch_size]).to(device)).softmax(1).cpu().numpy()
             for i in range(0, len(X), batch_size)]
    return np.concatenate(probs)


@torch.inference_mode()
def measure_latency(model, sample: torch.Tensor, device, warmup: int = 10, repeats: int = 100):
    """Median and 95th-percentile forward-pass time in ms for ONE sample (batch size 1)."""
    model.eval()
    sample = sample.to(device)
    sync = torch.cuda.synchronize if device.type == "cuda" else (lambda: None)
    for _ in range(warmup):
        model(sample)
    times = []
    for _ in range(repeats):
        sync(); t0 = time.perf_counter(); model(sample); sync()
        times.append((time.perf_counter() - t0) * 1000)
    return float(np.median(times)), float(np.percentile(times, 95))


def plot_confusion_matrix(cm: np.ndarray, class_names, path, title: str) -> None:
    norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(14, 12))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(class_names)), class_names, rotation=90, fontsize=6)
    ax.set_yticks(range(len(class_names)), class_names, fontsize=6)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.04, label="Row-normalised recall")
    fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


def load_checkpoint_model(path, device):
    """Rebuild a baseline or the proposed MATS-Net from its saved checkpoint."""
    ck = torch.load(path, map_location=device, weights_only=False)
    h = ck["hparams"]
    if ck["model_key"] == "mats_net":           # Lab 4 proposed model (buffers restored by load_state_dict)
        from .proposed_model import build_proposed
        model = build_proposed(ck["num_classes"], np.zeros(ck["input_dim"]), np.ones(ck["input_dim"]),
                               input_dim=ck["input_dim"], sequence_length=ck["sequence_length"], **h).to(device)
        ck["state_dict"].setdefault("temperature", torch.ones(1))   # uncalibrated checkpoints
    else:
        model = build_model(ck["model_key"], ck["input_dim"], ck["num_classes"], hidden=h["hidden"],
                            dropout=h["dropout"], sequence_length=ck["sequence_length"]).to(device)
    model.load_state_dict(ck["state_dict"])
    return model.eval(), ck


# --------------------------------------------------------------------------- full benchmark
def evaluate_all(cfg: dict) -> pd.DataFrame:
    from .data_pipeline import load_splits

    torch.set_num_threads(max(1, torch.get_num_threads()))
    device, p, ev = get_device(), cfg["paths"], cfg["evaluation"]
    exp = p["experiments_dir"]
    data = load_splits(cfg)
    names = data["class_names"]
    K = len(names)
    X_test, y_test = data["test"]
    manifest = load_json(p["manifest"])

    rows, ext_rows, per_class = [], [], {}
    for entry in manifest["models"]:
        ckpt = p["baselines_dir"] / entry["file"]
        if file_sha256(ckpt) != entry["sha256"]:
            raise ValueError(f"{ckpt.name}: checksum differs from weights_manifest.json")
        model, ck = load_checkpoint_model(ckpt, device)
        key, label = ck["model_key"], BASELINES[ck["model_key"]][0]
        out_dir = exp / key
        out_dir.mkdir(parents=True, exist_ok=True)

        prob = predict_proba(model, X_test, device)
        pred = prob.argmax(1)
        m = classification_metrics(y_test, prob, K, ev["top_k"])
        med, p95 = measure_latency(model, torch.from_numpy(X_test[:1]), device,
                                   ev["latency_warmup"], ev["latency_repeats"])
        n_params = count_parameters(model)
        rows.append({"baseline": entry["baseline_id"], "model": label, **m,
                     "params_M": n_params / 1e6, "size_MB": ckpt.stat().st_size / 1e6,
                     "latency_ms_per_sample": med, "latency_p95_ms": p95, "latency_device": str(device),
                     "best_val_epoch": ck["best_epoch"], "val_macro_f1": ck["val_metrics"]["macro_f1"]})

        cm = confusion_matrix(y_test, pred, labels=np.arange(K))
        pd.DataFrame(cm, index=names, columns=names).to_csv(out_dir / "confusion_matrix.csv")
        plot_confusion_matrix(cm, names, out_dir / "confusion_matrix.png",
                              f"{label} — held-out test (n={len(y_test)})")
        report = pd.DataFrame(classification_report(y_test, pred, labels=np.arange(K), target_names=names,
                                                    output_dict=True, zero_division=0)).T
        report.to_csv(out_dir / "per_class_report.csv")
        per_class[label] = report.loc[names, "f1-score"]
        pd.DataFrame({"true": [names[i] for i in y_test], "pred": [names[i] for i in pred],
                      "confidence": prob.max(1)}).to_csv(out_dir / "test_predictions.csv", index_label="test_row")

        for split_name in (k for k in data if k.startswith("external_")):
            Xe, ye = data[split_name]
            me = classification_metrics(ye, predict_proba(model, Xe, device), K, ev["top_k"])
            ext_rows.append({"model": label, "eval_set": split_name.replace("external_", ""), "n": len(ye),
                             **{k: me[k] for k in ("accuracy", "macro_f1", "weighted_f1", "roc_auc_macro_ovr")}})
        print(f"{label:22s} acc {m['accuracy']:.4f} | macro-F1 {m['macro_f1']:.4f} | "
              f"ROC-AUC {m['roc_auc_macro_ovr']:.4f} | {n_params/1e6:.3f} M | {med:.2f} ms")

    table = pd.DataFrame(rows)
    table.to_csv(exp / "lab3_baselines_table.csv", index=False, float_format="%.4f")
    ext = pd.DataFrame(ext_rows)
    ext.to_csv(exp / "external_device_table.csv", index=False, float_format="%.4f")
    f1 = pd.DataFrame(per_class)
    f1.to_csv(exp / "per_class_f1_all_models.csv", float_format="%.4f")
    make_plots(table, ext, f1, exp)
    write_gap_analysis(cfg, table, ext, f1, exp)
    return table


def make_plots(table, ext, f1, exp):
    cols = ["accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1", "roc_auc_macro_ovr", "pr_auc_macro"]
    t = table.set_index("model")
    ax = t[cols].T.plot.bar(figsize=(12, 4.5), rot=20, width=0.8)
    lo = max(0.0, t[cols].values.min() - 0.05)
    ax.set_ylim(lo, 1.0); ax.set_title("Held-out test metrics (take-block group split)"); ax.set_ylabel("Score")
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=8); plt.tight_layout(); plt.savefig(exp / "comparison_metrics.png", dpi=140); plt.close()

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    t["params_M"].plot.bar(ax=axes[0], rot=15, color="#4C72B0", title="Parameters (millions)")
    t["latency_ms_per_sample"].plot.bar(ax=axes[1], rot=15, color="#DD8452",
                                        title=f"Latency, ms / sample (batch 1, {t.latency_device.iloc[0]})")
    fig.tight_layout(); fig.savefig(exp / "complexity_latency.png", dpi=140); plt.close(fig)

    if len(ext):
        pv = ext.pivot(index="model", columns="eval_set", values="macro_f1")
        pv.insert(0, "test (laptop)", t["macro_f1"])
        ax = pv.plot.bar(figsize=(10, 4), rot=0, ylim=(0, 1), title="Macro-F1: same-device test vs. unseen recording devices")
        ax.set_ylabel("Macro-F1"); ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=8); plt.tight_layout(); plt.savefig(exp / "cross_device_macro_f1.png", dpi=140); plt.close()

    worst = f1.mean(axis=1).sort_values().head(15).index
    ax = f1.loc[worst].plot.barh(figsize=(9, 6), width=0.8, title="15 hardest classes — test F1 per baseline")
    ax.set_xlabel("F1"); plt.tight_layout(); plt.savefig(exp / "per_class_f1_hardest.png", dpi=140); plt.close()


def write_gap_analysis(cfg, table, ext, f1, exp):
    """Turn the measured numbers into a short failure-mode diagnosis for Lab 4."""
    lines = ["# Lab 3 Gap Analysis (generated from measured results)", ""]
    best = table.loc[table.macro_f1.idxmax()]
    fastest = table.loc[table.latency_ms_per_sample.idxmin()]
    lines += [f"- Best held-out Macro-F1: **{best.model}** ({best.macro_f1:.4f}); "
              f"fastest: **{fastest.model}** ({fastest.latency_ms_per_sample:.2f} ms/sample).", ""]

    lines.append("## 1. Cross-device collapse (largest gap)")
    if len(ext):
        for r in ext.itertuples():
            same = table.set_index("model").loc[r.model, "macro_f1"]
            lines.append(f"- {r.model} on **{r.eval_set}** (n={r.n}): Macro-F1 {r.macro_f1:.4f} "
                         f"vs {same:.4f} on same-device test (drop {same - r.macro_f1:.4f}).")
    lines.append("")

    lines.append("## 2. Classes every baseline struggles with")
    worst = f1.mean(axis=1).sort_values().head(8)
    lines.append(", ".join(f"{k} ({v:.2f})" for k, v in worst.items()) + " — mean test F1 across the 4 models.")
    pairs = []
    for key in BASELINES:
        path = exp / key / "test_predictions.csv"
        if path.exists():
            d = pd.read_csv(path)
            pairs.append(d[d.true != d.pred].groupby(["true", "pred"]).size())
    if pairs:
        top = pd.concat(pairs).groupby(level=[0, 1]).sum().sort_values(ascending=False).head(6)
        lines.append("Most frequent confusions (summed over models): " +
                     "; ".join(f"{a} → {b} ({n})" for (a, b), n in top.items()) + ".")
    lines.append("")

    lines.append("## 3. Overfitting / convergence")
    for key in BASELINES:
        h = exp / "learning_curves" / f"{key}_history.csv"
        if h.exists():
            d = pd.read_csv(h)
            b = d.loc[d.val_macro_f1.idxmax()]
            lines.append(f"- {BASELINES[key][0]}: best epoch {int(b.epoch)}, train F1 {b.train_macro_f1:.3f} vs "
                         f"val F1 {b.val_macro_f1:.3f} (gap {b.train_macro_f1 - b.val_macro_f1:+.3f}); "
                         f"stopped after {len(d)} epochs.")
    lines.append("")

    lines.append("## 4. Calibration and latency")
    for r in table.itertuples():
        lines.append(f"- {r.model}: ECE {r.ece:.3f}, log-loss {r.log_loss:.3f}, {r.params_M:.3f} M params, "
                     f"{r.latency_ms_per_sample:.2f} ms/sample (p95 {r.latency_p95_ms:.2f}).")
    (exp / "gap_analysis.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description="Evaluate every saved baseline on the locked test set")
    parser.add_argument("--config", default="configs/config.yaml")
    evaluate_all(load_config(parser.parse_args().config))


if __name__ == "__main__":
    main()
