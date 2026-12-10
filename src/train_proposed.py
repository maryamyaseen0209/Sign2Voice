"""[ASSIGNMENT 4 · Module 4]  Module 4 — train the proposed MATS-Net on the locked Lab 3 split.

Run:  python -m src.train_proposed

Same split, scaler, seed, optimiser (AdamW 1e-3, wd 1e-4), batch size, LR scheduler, gradient
clipping and best-checkpoint rule (validation Macro-F1) as the Lab 3 baselines. Added on top:
geometric/temporal augmentation of raw landmarks and label-smoothed cross-entropy.
The best weights go to saved_models/proposed/best_model.pt and weights_manifest.json is updated.
The test split is never used here.
"""
from __future__ import annotations

import argparse
import copy
import pickle
import shutil
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn

from .data_pipeline import load_splits
from .metrics import (classification_metrics, count_parameters, load_checkpoint_model, measure_latency,
                      predict_proba)
from .proposed_model import build_proposed
from .utils import file_sha256, get_device, load_config, load_json, rel, save_json, set_seed

FULL = {"use_geometry": True, "use_multiscale": True, "use_attention": True}


# --------------------------------------------------------------------------- augmentation
class LandmarkAugmenter:
    """Random, label-preserving changes to RAW MediaPipe coordinates of one clip [T, 126]."""

    def __init__(self, cfg: dict, seed: int):
        self.c, self.rng = cfg, np.random.default_rng(seed)

    def __call__(self, clip: np.ndarray) -> np.ndarray:
        c, rng = self.c, self.rng
        T = len(clip)
        h = clip.reshape(T, 2, 21, 3).copy()
        present = np.abs(h).sum(axis=(2, 3)) > 1e-4                     # [T, 2]
        if not present.any():
            return clip
        if rng.random() < c["mirror_prob"]:                              # mirrored camera / other hand
            h[..., 0] = np.where(present[..., None], 1.0 - h[..., 0], 0.0)
            h, present = h[:, ::-1].copy(), present[:, ::-1].copy()
        pts = h[present]                                                 # [N, 21, 3]
        centre = pts[..., :2].reshape(-1, 2).mean(0)
        a = np.deg2rad(rng.uniform(-c["rotation_deg"], c["rotation_deg"]))
        rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]], dtype=np.float32)
        s = rng.uniform(*c["scale"])
        shift = rng.uniform(-c["translate"], c["translate"], size=2)
        xy = (h[..., :2] - centre) @ rot.T * s + centre + shift
        h[..., :2] = xy
        h[..., 2] *= s
        h += rng.normal(0, c["jitter_std"], size=h.shape).astype(np.float32)
        h *= present[..., None, None]                                    # absent hands stay exactly 0
        out = h.reshape(T, 126)
        # temporal crop + re-stretch (signing speed / start-stop variation)
        a0, a1 = rng.uniform(0, c["time_crop"]), 1 - rng.uniform(0, c["time_crop"])
        src_t = np.linspace(a0, a1, T) * (T - 1)
        lo = np.floor(src_t).astype(int); hi = np.minimum(lo + 1, T - 1); w = (src_t - lo)[:, None]
        both = (np.abs(out[lo]).sum(1, keepdims=True) > 0) & (np.abs(out[hi]).sum(1, keepdims=True) > 0)
        out = np.where(both, out[lo] * (1 - w) + out[hi] * w, out[np.rint(src_t).astype(int)])
        if rng.random() < c["time_mask_prob"]:                           # tracking drop-out
            start = rng.integers(0, T - c["time_mask_frames"])
            out[start:start + c["time_mask_frames"]] = 0.0
        return out.astype(np.float32)


# --------------------------------------------------------------------------- one training run
def train_variant(cfg: dict, data: dict, flags: dict, augment: bool, label_smoothing: float,
                  out_path, tag: str, device=None) -> dict:
    """Train one MATS-Net variant with the fixed protocol and save its best checkpoint."""
    device = device or get_device()
    pc, tr = cfg["proposed"], cfg["training"]
    set_seed(cfg["seed"])
    with open(cfg["paths"]["preprocessors_dir"] / "scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    (Xtr, ytr), (Xva, yva) = data["train"], data["validation"]
    K, T, F = len(data["class_names"]), Xtr.shape[1], Xtr.shape[2]
    hp = {"hidden": pc["hidden"], "dropout": pc["dropout"], "heads": pc["heads"],
          "num_blocks": pc["num_blocks"], **flags}
    model = build_proposed(K, scaler.mean_, scaler.scale_, input_dim=F, sequence_length=T, **hp).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=tr["learning_rate"], weight_decay=tr["weight_decay"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=tr["lr_scheduler"]["factor"],
                                                       patience=tr["lr_scheduler"]["patience"])
    loss_fn = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    aug = LandmarkAugmenter(pc["augmentation"], cfg["seed"]) if augment else None
    raw_tr = Xtr * scaler.scale_.astype(np.float32) + scaler.mean_.astype(np.float32)
    rng = np.random.default_rng(cfg["seed"])

    history, best_f1, best_state, best_epoch, wait, best_val = [], -1.0, None, 0, 0, None
    t0 = time.time()
    for epoch in range(1, pc["max_epochs"] + 1):
        model.train()
        order = rng.permutation(len(ytr))
        total, preds = 0.0, []
        for i in range(0, len(order), tr["batch_size"]):
            idx = order[i:i + tr["batch_size"]]
            if aug is not None:
                xb = np.stack([aug(raw_tr[j]) for j in idx])
                xb = ((xb - scaler.mean_) / scaler.scale_).astype(np.float32)
            else:
                xb = Xtr[idx]
            xb, yb = torch.from_numpy(xb).to(device), torch.from_numpy(ytr[idx]).to(device)
            opt.zero_grad()
            logits = model(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), tr["gradient_clip_norm"])
            opt.step()
            total += loss.item() * len(idx)
            preds.append((idx, logits.argmax(1).cpu().numpy()))
        pred_all = np.empty(len(ytr), dtype=np.int64)
        for idx, p in preds:
            pred_all[idx] = p
        train_f1 = classification_metrics(ytr, np.eye(K)[pred_all], K)["macro_f1"]
        val = classification_metrics(yva, predict_proba(model, Xva, device), K)
        history.append({"epoch": epoch, "lr": opt.param_groups[0]["lr"], "train_loss": total / len(ytr),
                        "train_macro_f1": train_f1, "val_loss": val["log_loss"],
                        "val_accuracy": val["accuracy"], "val_macro_f1": val["macro_f1"]})
        improved = val["macro_f1"] > best_f1 + 1e-9
        if improved:
            best_f1, best_epoch, wait, best_val = val["macro_f1"], epoch, 0, val
            best_state = copy.deepcopy(model.state_dict())
        else:
            wait += 1
        sched.step(val["macro_f1"])
        print(f"[{tag}] epoch {epoch:02d} loss {total/len(ytr):.4f} train-F1 {train_f1:.4f} "
              f"val-F1 {val['macro_f1']:.4f}{' *' if improved else ''}", flush=True)
        if wait >= pc["early_stopping_patience"]:
            break
    train_time = time.time() - t0

    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_key": "mats_net", "variant": tag, "state_dict": best_state, "input_dim": F,
                "num_classes": K, "sequence_length": T, "hparams": hp, "augment": augment,
                "label_smoothing": label_smoothing, "best_epoch": best_epoch, "val_metrics": best_val,
                "class_names": data["class_names"], "seed": cfg["seed"],
                "framework": f"PyTorch {torch.__version__}"}, out_path)
    reloaded, _ = load_checkpoint_model(out_path, device)
    model.load_state_dict(best_state)
    assert np.allclose(predict_proba(model, Xva[:64], device), predict_proba(reloaded, Xva[:64], device), atol=1e-5)
    temperature = calibrate_checkpoint(out_path, data, device)

    curves = cfg["paths"]["experiments_dir"] / "learning_curves"
    curves.mkdir(parents=True, exist_ok=True)
    hist = pd.DataFrame(history)
    hist.to_csv(curves / f"{tag}_history.csv", index=False, float_format="%.5f")
    n = count_parameters(model)
    lat, lat95 = measure_latency(model, torch.from_numpy(Xva[:1]), device)
    return {"variant": tag, "file": out_path.name, "path": rel(out_path), "framework": f"PyTorch {torch.__version__}",
            "params": n, "params_M": round(n / 1e6, 4), "size_MB": round(out_path.stat().st_size / 1e6, 4),
            "best_val_epoch": best_epoch, "epochs_trained": len(history), "best_val_macro_f1": round(best_f1, 4),
            "augmentation": augment, "label_smoothing": label_smoothing, **flags,
            "temperature": round(temperature, 4), "latency_ms": round(lat, 3), "train_time_s": round(train_time, 1),
            "sha256": file_sha256(out_path)}


@torch.no_grad()
def calibrate_checkpoint(path, data: dict, device=None) -> float:
    """Fit the temperature on the VALIDATION split (grid search minimising log-loss) and store it in
    the checkpoint. Predictions are unchanged; only the confidence values are corrected."""
    device = device or get_device()
    model, ck = load_checkpoint_model(path, device)
    model.temperature.fill_(1.0)
    Xva, yva = data["validation"]
    logits = torch.cat([model(torch.from_numpy(Xva[i:i + 256]).to(device)) for i in range(0, len(Xva), 256)])
    y = torch.from_numpy(yva).to(device)
    # bounded to [0.5, 2]: on a perfectly separated validation set the unbounded optimum is T -> 0
    grid = torch.logspace(np.log10(0.5), np.log10(2.0), 200, device=device)
    nll = torch.stack([nn.functional.cross_entropy(logits / t, y) for t in grid])
    t = float(grid[nll.argmin()])
    ck["state_dict"]["temperature"] = torch.tensor([t])
    ck["temperature"] = t
    torch.save(ck, path)
    return t


def plot_curves(history_csv, path, title):
    hist = pd.read_csv(history_csv)
    best = int(hist.loc[hist.val_macro_f1.idxmax(), "epoch"])
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
    ax[0].plot(hist.epoch, hist.train_loss, label="train (augmented, smoothed)")
    ax[0].plot(hist.epoch, hist.val_loss, label="validation")
    ax[0].set(title="Loss", xlabel="epoch"); ax[0].legend(fontsize=8)
    ax[1].plot(hist.epoch, hist.train_macro_f1, label="train"); ax[1].plot(hist.epoch, hist.val_macro_f1, label="validation")
    ax[1].set(title="Macro-F1", xlabel="epoch"); ax[1].legend(fontsize=8)
    for a in ax:
        a.axvline(best, color="grey", ls="--", lw=1)
    fig.suptitle(f"{title} — best epoch {best}"); fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def update_manifest(cfg, key: str, value):
    path = cfg["paths"]["manifest"]
    man = load_json(path)
    man[key] = value
    man["lab"] = "AIC380 Lab Assignments 3-4 (v1.0-lab3 baselines, v2.0-lab4 proposed + ablations)"
    save_json(path, man)


def main():
    parser = argparse.ArgumentParser(description="Train the proposed MATS-Net")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--calibrate-only", action="store_true",
                        help="re-fit the temperature of existing proposed/ablation checkpoints without retraining")
    args = parser.parse_args()
    cfg = load_config(args.config)
    data = load_splits(cfg)
    out = cfg["paths"]["proposed_dir"] / "best_model.pt"
    if args.calibrate_only:
        man = load_json(cfg["paths"]["manifest"])
        t = calibrate_checkpoint(out, data)
        man["proposed"].update(temperature=round(t, 4), sha256=file_sha256(out), size_MB=round(out.stat().st_size / 1e6, 4))
        update_manifest(cfg, "proposed", man["proposed"])
        shutil.copy(out, cfg["paths"]["ablations_dir"] / "ablation_A_full.pt")
        for p in sorted(cfg["paths"]["ablations_dir"].glob("ablation_[B-Z]_*.pt")):
            print(p.name, "temperature", round(calibrate_checkpoint(p, data), 4))
        print("best_model.pt temperature", round(t, 4))
        return
    entry = train_variant(cfg, data, FULL, augment=True, label_smoothing=cfg["proposed"]["label_smoothing"],
                          out_path=out, tag="mats_net")
    plot_curves(cfg["paths"]["experiments_dir"] / "learning_curves" / "mats_net_history.csv",
                cfg["paths"]["experiments_dir"] / "learning_curves" / "mats_net_learning_curves.png", "MATS-Net (proposed)")
    entry.update({"model": cfg["proposed"]["name"], "model_key": "mats_net"})
    update_manifest(cfg, "proposed", entry)
    # the full model is also ablation variant A (same run, same weights)
    abl = cfg["paths"]["ablations_dir"]; abl.mkdir(parents=True, exist_ok=True)
    shutil.copy(out, abl / "ablation_A_full.pt")
    print(pd.Series(entry).to_string())


if __name__ == "__main__":
    main()
