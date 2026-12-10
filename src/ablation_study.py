"""[ASSIGNMENT 4 · Module 5]  Module 5 — controlled ablation study of MATS-Net.

Run:  python -m src.ablation_study            (after src.train_proposed, which provides variant A)

Every variant keeps the split, seed, optimiser, scheduler, batch size, epochs/patience and
checkpoint rule fixed and changes exactly ONE factor:

  A  Full MATS-Net                         (weights from train_proposed.py)
  B  w/o Hand-Geometry Normalisation        primary component  -> raw standardised landmarks
  C  w/o Multi-Scale Residual SE blocks     secondary component -> plain single-scale conv, no SE, no skip
  D  w/o Temporal Attention                 secondary component -> no MHSA, mean pooling instead of attention pooling
  E  w/o Training Enhancements              no augmentation, plain cross-entropy (no label smoothing)

Weights:  saved_models/ablations/ablation_<X>_<name>.pt
Results:  experiments/lab4_ablation_table.csv  +  experiments/lab4_ablation_delta.png
All variants are scored with the shared src/metrics.py on the locked test set and on the two
unseen-device sets.
"""
from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from .data_pipeline import load_splits
from .metrics import classification_metrics, count_parameters, load_checkpoint_model, measure_latency, predict_proba
from .train_proposed import FULL, train_variant, update_manifest
from .utils import file_sha256, get_device, load_config, load_json, rel

VARIANTS = [
    ("A", "full", "Full MATS-Net", {}, True, True),
    ("B", "no_geometry", "w/o Hand-Geometry Normalisation (primary)", {"use_geometry": False}, True, True),
    ("C", "no_multiscale", "w/o Multi-Scale Residual SE blocks", {"use_multiscale": False}, True, True),
    ("D", "no_attention", "w/o Temporal Attention + attention pooling", {"use_attention": False}, True, True),
    ("E", "no_training_enh", "w/o Augmentation + Label Smoothing", {}, False, False),
]


def score(model, data, device, K):
    row = {}
    m = classification_metrics(data["test"][1], predict_proba(model, data["test"][0], device), K)
    row.update({"test_accuracy": m["accuracy"], "test_macro_f1": m["macro_f1"], "test_weighted_f1": m["weighted_f1"],
                "test_roc_auc": m["roc_auc_macro_ovr"], "test_pr_auc": m["pr_auc_macro"], "test_log_loss": m["log_loss"],
                "test_ece": m["ece"]})
    ext = []
    for key in (k for k in data if k.startswith("external_")):
        Xe, ye = data[key]
        me = classification_metrics(ye, predict_proba(model, Xe, device), K)
        row[f"{key.replace('external_', '')}_macro_f1"] = me["macro_f1"]
        ext.append(me["macro_f1"])
    row["cross_device_macro_f1"] = float(np.mean(ext))
    return row


def main():
    parser = argparse.ArgumentParser(description="MATS-Net ablation study")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--skip-training", action="store_true", help="only re-score saved ablation weights")
    args = parser.parse_args()
    cfg = load_config(args.config)
    device = get_device()
    data = load_splits(cfg)
    K = len(data["class_names"])
    abl_dir = cfg["paths"]["ablations_dir"]
    ls = cfg["proposed"]["label_smoothing"]

    rows, entries = [], []
    for letter, short, label, change, augment, smooth in VARIANTS:
        path = abl_dir / f"ablation_{letter}_{short}.pt"
        if letter == "A":
            path = abl_dir / "ablation_A_full.pt"
            if not path.exists():
                raise FileNotFoundError("Run `python -m src.train_proposed` first (it creates variant A).")
            entry = dict(load_json(cfg["paths"]["manifest"])["proposed"], variant="A_full", file=path.name,
                         path=rel(path), sha256=file_sha256(path))
        elif args.skip_training and path.exists():
            entry = next(e for e in load_json(cfg["paths"]["manifest"]).get("ablations", []) if e["file"] == path.name)
            ck = torch.load(path, map_location="cpu", weights_only=False)
            entry.update(sha256=file_sha256(path), size_MB=round(path.stat().st_size / 1e6, 4),
                         temperature=round(float(ck.get("temperature", 1.0)), 4))
        else:
            print(f"\n===== Ablation {letter}: {label} =====")
            entry = train_variant(cfg, data, {**FULL, **change}, augment=augment,
                                  label_smoothing=ls if smooth else 0.0, out_path=path, tag=f"ablation_{letter}_{short}",
                                  device=device)
        entries.append(entry)
        model, ck = load_checkpoint_model(path, device)
        lat, _ = measure_latency(model, torch.from_numpy(data["test"][0][:1]), device)
        rows.append({"variant": letter, "description": label, "removed": short if letter != "A" else "-",
                     "params_M": count_parameters(model) / 1e6, "latency_ms": lat, "best_val_epoch": ck["best_epoch"],
                     "val_macro_f1": ck["val_metrics"]["macro_f1"], **score(model, data, device, K)})
        print(pd.Series(rows[-1]).to_string())

    table = pd.DataFrame(rows)
    full = table.iloc[0]
    for col in ("test_macro_f1", "test_accuracy", "cross_device_macro_f1", "mobile_data_macro_f1",
                "webcam_data_macro_f1", "test_log_loss"):
        table[f"delta_{col}"] = table[col] - full[col]
    exp = cfg["paths"]["experiments_dir"]
    table.to_csv(exp / "lab4_ablation_table.csv", index=False, float_format="%.4f")
    update_manifest(cfg, "ablations", entries)

    # delta plot: how much each removed component costs
    t = table.iloc[1:].set_index("variant")
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for ax, col, title in zip(axes, ("delta_test_macro_f1", "delta_mobile_data_macro_f1", "delta_webcam_data_macro_f1"),
                              ("Locked test set", "Unseen phone recordings", "Unseen webcam session")):
        vals = t[col] * 100
        bars = ax.bar(t.index, vals, color=["#C44E52" if v < 0 else "#55A868" for v in vals])
        ax.axhline(0, color="black", lw=0.8)
        ax.set_title(f"Δ Macro-F1 vs full model — {title}", fontsize=9)
        ax.set_ylabel("percentage points")
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v:+.1f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=8)
    fig.text(0.5, -0.02, "B: w/o geometry normalisation · C: w/o multi-scale residual SE · D: w/o attention · "
             "E: w/o augmentation + label smoothing", ha="center", fontsize=8)
    fig.tight_layout(); fig.savefig(exp / "lab4_ablation_delta.png", dpi=140, bbox_inches="tight"); plt.close(fig)
    print(table[["variant", "description", "test_macro_f1", "mobile_data_macro_f1", "webcam_data_macro_f1",
                 "delta_test_macro_f1", "delta_cross_device_macro_f1"]].to_string(index=False))


if __name__ == "__main__":
    main()
