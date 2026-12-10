"""[ASSIGNMENT 3 · Module 2]  Module 2 — train the four baselines under identical conditions and store best weights.

Run:  python -m src.baselines.train_baselines            (all four)
      python -m src.baselines.train_baselines --only bigru

Same split, same scaler, same optimiser, same early stopping on validation Macro-F1.
The best epoch of each model is saved to saved_models/baselines/baseline_<n>_<name>_best.pt
and recorded in saved_models/weights_manifest.json (file, params, size, framework,
best validation epoch, SHA-256). The test split is never touched here.
"""
from __future__ import annotations

import argparse
import copy
import time
from datetime import datetime, timezone

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from ..data_pipeline import load_splits
from ..metrics import classification_metrics, count_parameters, load_checkpoint_model, predict_proba
from ..utils import file_sha256, get_device, load_config, load_json, rel, save_json, set_seed
from . import BASELINES, build_model, checkpoint_name


def make_loader(X, y, batch_size, shuffle, seed):
    g = torch.Generator().manual_seed(seed)
    return DataLoader(TensorDataset(torch.from_numpy(X), torch.from_numpy(y)),
                      batch_size=batch_size, shuffle=shuffle, generator=g)


def train_one(cfg, key, position, data, device):
    tr, mc = cfg["training"], cfg["models"]
    set_seed(cfg["seed"])
    (Xtr, ytr), (Xva, yva) = data["train"], data["validation"]
    K, T, F = len(data["class_names"]), Xtr.shape[1], Xtr.shape[2]
    model = build_model(key, F, K, hidden=mc["hidden"], dropout=mc["dropout"], sequence_length=T).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=tr["learning_rate"], weight_decay=tr["weight_decay"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=tr["lr_scheduler"]["factor"],
                                                       patience=tr["lr_scheduler"]["patience"])
    loss_fn = nn.CrossEntropyLoss()
    history, best_f1, best_state, best_epoch, wait = [], -1.0, None, 0, 0
    t0 = time.time()
    for epoch in range(1, tr["max_epochs"] + 1):
        model.train()
        total, preds, trues = 0.0, [], []
        for xb, yb in make_loader(Xtr, ytr, tr["batch_size"], True, cfg["seed"] + epoch):
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            logits = model(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), tr["gradient_clip_norm"])
            opt.step()
            total += loss.item() * len(yb)
            preds.append(logits.argmax(1).cpu()); trues.append(yb.cpu())
        train_f1 = classification_metrics(torch.cat(trues).numpy(),
                                          np.eye(K)[torch.cat(preds).numpy()], K)["macro_f1"]
        val_prob = predict_proba(model, Xva, device)
        val = classification_metrics(yva, val_prob, K)
        history.append({"epoch": epoch, "lr": opt.param_groups[0]["lr"], "train_loss": total / len(ytr),
                        "train_macro_f1": train_f1, "val_loss": val["log_loss"],
                        "val_accuracy": val["accuracy"], "val_macro_f1": val["macro_f1"]})
        improved = val["macro_f1"] > best_f1
        if improved:   # best-checkpoint callback
            best_f1, best_epoch, wait = val["macro_f1"], epoch, 0
            best_state, best_val = copy.deepcopy(model.state_dict()), val
        else:
            wait += 1
        sched.step(val["macro_f1"])
        print(f"[{key}] epoch {epoch:02d} loss {total/len(ytr):.4f} train-F1 {train_f1:.4f} "
              f"val-loss {val['log_loss']:.4f} val-F1 {val['macro_f1']:.4f}{' *' if improved else ''}", flush=True)
        if wait >= tr["early_stopping_patience"]:  # early stopping
            break
    train_time = time.time() - t0

    out_dir = cfg["paths"]["baselines_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / checkpoint_name(position, key)
    torch.save({"model_key": key, "state_dict": best_state, "input_dim": F, "num_classes": K,
                "sequence_length": T, "hparams": {"hidden": mc["hidden"], "dropout": mc["dropout"]},
                "best_epoch": best_epoch, "val_metrics": best_val, "class_names": data["class_names"],
                "seed": cfg["seed"], "framework": f"PyTorch {torch.__version__}"}, path)

    # Reload check: a freshly built model must reproduce the saved model's outputs.
    reloaded, _ = load_checkpoint_model(path, device)
    model.load_state_dict(best_state)
    assert np.allclose(predict_proba(model, Xva[:64], device), predict_proba(reloaded, Xva[:64], device), atol=1e-6)

    curves = cfg["paths"]["experiments_dir"] / "learning_curves"
    curves.mkdir(parents=True, exist_ok=True)
    hist = pd.DataFrame(history)
    hist.to_csv(curves / f"{key}_history.csv", index=False, float_format="%.5f")
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
    ax[0].plot(hist.epoch, hist.train_loss, label="train"); ax[0].plot(hist.epoch, hist.val_loss, label="validation")
    ax[0].set(title="Cross-entropy loss", xlabel="epoch"); ax[0].legend()
    ax[1].plot(hist.epoch, hist.train_macro_f1, label="train"); ax[1].plot(hist.epoch, hist.val_macro_f1, label="validation")
    ax[1].set(title="Macro-F1", xlabel="epoch"); ax[1].legend()
    for a in ax:
        a.axvline(best_epoch, color="grey", ls="--", lw=1)
    fig.suptitle(f"{BASELINES[key][0]} — best epoch {best_epoch}")
    fig.tight_layout(); fig.savefig(curves / f"{key}_learning_curves.png", dpi=130); plt.close(fig)

    n = count_parameters(model)
    return {"baseline_id": f"baseline_{position}", "model": BASELINES[key][0], "model_key": key,
            "file": path.name, "path": rel(path), "framework": f"PyTorch {torch.__version__}",
            "params": n, "params_M": round(n / 1e6, 4), "size_MB": round(path.stat().st_size / 1e6, 4),
            "best_val_epoch": best_epoch, "epochs_trained": len(history),
            "best_val_macro_f1": round(best_f1, 4), "best_val_accuracy": round(best_val["accuracy"], 4),
            "train_time_s": round(train_time, 1), "sha256": file_sha256(path)}


def main():
    parser = argparse.ArgumentParser(description="Train the 4 Lab 3 baselines")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--only", choices=list(BASELINES), help="train a single baseline")
    args = parser.parse_args()
    cfg = load_config(args.config)
    device = get_device()
    data = load_splits(cfg)
    keys = cfg["models"]["baselines"]
    manifest_path = cfg["paths"]["manifest"]
    old = {m["model_key"]: m for m in load_json(manifest_path)["models"]} if manifest_path.exists() else {}
    for position, key in enumerate(keys, start=1):
        if args.only and key != args.only:
            continue
        print(f"\n===== baseline_{position}: {BASELINES[key][0]} on {device} =====")
        old[key] = train_one(cfg, key, position, data, device)
    split = load_json(cfg["paths"]["preprocessors_dir"] / "split_indices.json")
    save_json(manifest_path, {
        "project": "Sign2Voice-PK", "lab": "AIC380 Lab Assignment 3 (v1.0-lab3)",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "input_shape": list(data["train"][0].shape[1:]), "num_classes": len(data["class_names"]),
        "split_strategy": split["strategy"], "split_sha256": split["split_sha256"], "seed": cfg["seed"],
        "device": str(device), "models": [old[k] for k in keys if k in old]})
    print(pd.DataFrame([old[k] for k in keys if k in old]).drop(columns=["sha256", "path"]).to_string(index=False))


if __name__ == "__main__":
    main()
