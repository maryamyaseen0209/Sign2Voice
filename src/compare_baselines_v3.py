"""[RESEARCH UPGRADE · Phase 4] Fair baseline, modern adapted baseline, and Representation-vs-Architecture runner.

Writes all checkpoints and CSVs to `research_upgrade/phase4/`.
Preserves all v2.0 checkpoints and `experiments/*` untouched.
"""
from __future__ import annotations

import argparse
import copy
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from .ablation_v3 import load_v3_splits
from .augmentation_v3 import LandmarkAugmenterV3
from .baselines import build_model
from .data_pipeline_v3 import load_v3_config
from .metrics import classification_metrics, count_parameters, measure_latency, predict_proba
from .modern_baselines_v3 import HGNWrappedModel, MotionTransformerAdapted, SkeletonGCNAdapted
from .utils import PROJECT_ROOT, file_sha256, get_device, set_seed


def build_phase4_model(arch: str, use_hgn: bool, K: int, T: int, F: int, scaler, tc: dict, device):
    hgn_dim = 266 if use_hgn else F
    if arch == "temporal_cnn":
        core = build_model("temporal_cnn", hgn_dim, K, hidden=tc["hidden"], dropout=tc["dropout"], sequence_length=T)
    elif arch == "bilstm":
        core = build_model("bilstm", hgn_dim, K, hidden=tc["hidden"], dropout=tc["dropout"], sequence_length=T)
    elif arch == "bigru":
        core = build_model("bigru", hgn_dim, K, hidden=tc["hidden"], dropout=tc["dropout"], sequence_length=T)
    elif arch == "transformer":
        core = build_model("transformer", hgn_dim, K, hidden=tc["hidden"], dropout=tc["dropout"], sequence_length=T)
    elif arch == "motion_transformer_adapted":
        core = MotionTransformerAdapted(hgn_dim, K, hidden=tc["hidden"], dropout=tc["dropout"], sequence_length=T)
    elif arch == "skeleton_gcn_adapted":
        core = SkeletonGCNAdapted(F, K, hidden=tc["hidden"], dropout=tc["dropout"])
    else:
        raise ValueError(f"Unknown arch '{arch}'")

    if use_hgn:
        model = HGNWrappedModel(core, scaler.mean_, scaler.scale_, hgn_mode="hgn5")
    else:
        if not hasattr(core, "temperature"):
            core.register_buffer("temperature", torch.ones(1))
        model = core
    return model.to(device)


@torch.no_grad()
def fit_temp(model: nn.Module, Xva: np.ndarray, yva: np.ndarray, device) -> float:
    model.eval()
    model.temperature.fill_(1.0)
    logits = torch.cat([model(torch.from_numpy(Xva[i:i + 256]).to(device)) for i in range(0, len(Xva), 256)])
    y = torch.from_numpy(yva).to(device)
    grid = torch.logspace(np.log10(0.5), np.log10(2.0), 200, device=device)
    nll = torch.stack([nn.functional.cross_entropy(logits / t, y) for t in grid])
    t = float(grid[nll.argmin()])
    model.temperature.fill_(t)
    return t


def train_and_eval_p4(
    cfg: dict,
    data: dict,
    tag: str,
    arch: str,
    use_hgn: bool,
    policy: str,  # "original" | "matched"
    ckpt_path: Path,
    device,
) -> dict:
    tc = cfg["training_v3"]
    set_seed(cfg["seed"])
    scaler = data["scaler"]
    (Xtr, ytr), (Xva, yva) = data["train"], data["validation"]
    K, T, F = len(data["class_names"]), Xtr.shape[1], Xtr.shape[2]
    model = build_phase4_model(arch, use_hgn, K, T, F, scaler, tc, device)

    max_epochs = 50 if policy == "original" else tc["max_epochs"]
    patience = 8 if policy == "original" else tc["early_stopping_patience"]
    use_aug = policy == "matched"
    ls = tc["label_smoothing"] if policy == "matched" else 0.0

    opt = torch.optim.AdamW(model.parameters(), lr=tc["learning_rate"], weight_decay=tc["weight_decay"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="max", factor=tc["lr_scheduler"]["factor"], patience=tc["lr_scheduler"]["patience"]
    )
    loss_fn = nn.CrossEntropyLoss(label_smoothing=ls)
    aug = LandmarkAugmenterV3(cfg["augmentation_v3"], seed=cfg["seed"]) if use_aug else None
    raw_tr = Xtr * scaler.scale_.astype(np.float32) + scaler.mean_.astype(np.float32)
    rng = np.random.default_rng(cfg["seed"])
    class_names = data["class_names"]

    best_f1, best_state, best_epoch, wait, best_val = -1.0, None, 0, 0, None
    t0 = time.time()
    for epoch in range(1, max_epochs + 1):
        model.train()
        order = rng.permutation(len(ytr))
        total = 0.0
        for i in range(0, len(order), tc["batch_size"]):
            idx = order[i:i + tc["batch_size"]]
            if aug is not None:
                xb = np.stack([aug(raw_tr[j], class_name=class_names[int(ytr[j])]) for j in idx])
                xb = ((xb - scaler.mean_) / scaler.scale_).astype(np.float32)
            else:
                xb = Xtr[idx]
            xb_t = torch.from_numpy(xb).to(device)
            yb_t = torch.from_numpy(ytr[idx]).to(device)
            opt.zero_grad()
            loss = loss_fn(model(xb_t), yb_t)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), tc["gradient_clip_norm"])
            opt.step()
            total += loss.item() * len(idx)

        val = classification_metrics(yva, predict_proba(model, Xva, device), K)
        improved = val["macro_f1"] > best_f1 + 1e-9
        if improved:
            best_f1, best_epoch, wait, best_val = val["macro_f1"], epoch, 0, val
            best_state = copy.deepcopy(model.state_dict())
        else:
            wait += 1
        sched.step(val["macro_f1"])
        print(f"[{tag}] ep {epoch:02d} loss {total/len(ytr):.4f} valF1 {val['macro_f1']:.4f}{' *' if improved else ''}", flush=True)
        if wait >= patience:
            break

    train_time = time.time() - t0
    model.load_state_dict(best_state)
    temp = fit_temp(model, Xva, yva, device) if policy == "matched" else 1.0
    model.temperature.fill_(temp)

    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "tag": tag, "arch": arch, "use_hgn": use_hgn, "policy": policy,
        "state_dict": model.state_dict(), "best_epoch": best_epoch, "val_metrics": best_val,
        "temperature": temp, "seed": cfg["seed"],
    }, ckpt_path)

    Xte, yte = data["test"]
    m_test = classification_metrics(yte, predict_proba(model, Xte, device), K, top_k=cfg["evaluation"]["top_k"])
    m_mob = classification_metrics(data["external_mobile_data"][1], predict_proba(model, data["external_mobile_data"][0], device), K)
    m_web = classification_metrics(data["external_webcam_data"][1], predict_proba(model, data["external_webcam_data"][0], device), K)
    lat_med, lat_p95 = measure_latency(model, torch.from_numpy(Xte[:1]), device)
    n_params = count_parameters(model)

    return {
        "tag": tag, "arch": arch, "representation": "HGN-5" if use_hgn else "Raw-126", "policy": policy,
        "params": n_params, "params_M": round(n_params / 1e6, 4), "size_MB": round(ckpt_path.stat().st_size / 1e6, 4),
        "best_val_epoch": best_epoch, "val_macro_f1": round(best_f1, 4), "train_time_s": round(train_time, 1),
        "temperature": round(temp, 4),
        "accuracy": round(m_test["accuracy"], 4), "macro_precision": round(m_test["macro_precision"], 4),
        "macro_recall": round(m_test["macro_recall"], 4), "macro_f1": round(m_test["macro_f1"], 4),
        "weighted_f1": round(m_test["weighted_f1"], 4), "top5_accuracy": round(m_test["top5_accuracy"], 4),
        "log_loss": round(m_test["log_loss"], 4), "roc_auc_macro_ovr": round(m_test["roc_auc_macro_ovr"], 4),
        "pr_auc_macro": round(m_test["pr_auc_macro"], 4), "ece": round(m_test["ece"], 4),
        "phone_macro_f1": round(m_mob["macro_f1"], 4), "webcam_macro_f1": round(m_web["macro_f1"], 4),
        "cross_device_macro_f1": round((m_mob["macro_f1"] + m_web["macro_f1"]) / 2.0, 4),
        "latency_ms": round(lat_med, 3), "latency_p95_ms": round(lat_p95, 3),
        "sha256": file_sha256(ckpt_path),
    }


EXPERIMENTS = [
    # Representation vs Architecture (matched policy)
    ("raw_tcnn_matched", "temporal_cnn", False, "matched"),
    ("hgn_tcnn_matched", "temporal_cnn", True, "matched"),
    ("raw_transformer_matched", "transformer", False, "matched"),
    ("hgn_transformer_matched", "transformer", True, "matched"),
    # Matched baselines
    ("raw_bilstm_matched", "bilstm", False, "matched"),
    ("raw_bigru_matched", "bigru", False, "matched"),
    # Adapted modern baselines
    ("motion_transformer_adapted", "motion_transformer_adapted", False, "matched"),
    ("skeleton_gcn_adapted", "skeleton_gcn_adapted", False, "matched"),
    # Original policy baselines on v3 split
    ("raw_tcnn_original", "temporal_cnn", False, "original"),
    ("raw_transformer_original", "transformer", False, "original"),
]


def main():
    parser = argparse.ArgumentParser(description="Phase 4 fair baseline & modern architecture runner")
    parser.add_argument("--config", default="configs/config_v3.yaml")
    parser.add_argument("--only", nargs="*", help="Run only specific experiment tags")
    args = parser.parse_args()

    cfg = load_v3_config(args.config)
    p4_dir = PROJECT_ROOT / "research_upgrade" / "phase4"
    ckpt_dir = p4_dir / "checkpoints"
    p4_dir.mkdir(parents=True, exist_ok=True)
    device = get_device()
    data = load_v3_splits(cfg)

    csv_path = p4_dir / "baseline_comparison_v3.csv"
    existing = pd.read_csv(csv_path).set_index("tag").to_dict(orient="index") if csv_path.exists() else {}

    for tag, arch, use_hgn, policy in EXPERIMENTS:
        if args.only and tag not in args.only:
            continue
        row = train_and_eval_p4(cfg, data, tag, arch, use_hgn, policy, ckpt_dir / f"{tag}.pt", device)
        existing[tag] = row
        pd.DataFrame(list(existing.values())).to_csv(csv_path, index=False, float_format="%.4f")


if __name__ == "__main__":
    main()
