"""[RESEARCH UPGRADE · Phase 3] Controlled HGN feature ablation & architectural study.

Trains every variant from scratch on the Phase 1 v3 split (`research_upgrade/phase1/preprocessors/`)
under identical conditions (seed 42, AdamW, batch size 32, val_macro_f1 early stopping,
LandmarkAugmenterV3 with mirror_prob=0.0, label smoothing, validation temperature calibration).

Supports incremental/resumable execution via `--only` or `--skip-existing`.
"""
from __future__ import annotations

import argparse
import copy
import pickle
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn

from .augmentation_v3 import LandmarkAugmenterV3
from .data_pipeline_v3 import load_v3_config
from .metrics import classification_metrics, count_parameters, measure_latency, predict_proba
from .proposed_model_v3 import MATSNetV3
from .utils import PROJECT_ROOT, file_sha256, get_device, load_json, save_json, set_seed


HGN_VARIANTS = [
    ("HGN-0", "Raw 126-D landmarks", {"hgn_mode": "hgn0"}, True, True, True),
    ("HGN-1", "Wrist-centred only (126-D)", {"hgn_mode": "hgn1"}, True, True, True),
    ("HGN-2", "Wrist-centred + palm scale (126-D)", {"hgn_mode": "hgn2"}, True, True, True),
    ("HGN-3", "HGN-2 + wrist trajectory (132-D)", {"hgn_mode": "hgn3"}, True, True, True),
    ("HGN-4", "HGN-3 + temporal velocity (264-D)", {"hgn_mode": "hgn4"}, True, True, True),
    ("HGN-5", "Complete HGN + hand presence (266-D)", {"hgn_mode": "hgn5"}, True, True, True),
]

ARCH_VARIANTS = [
    ("Full_MATSNet_v3", "Full MATS-Net v3 (HGN-5)", {"hgn_mode": "hgn5"}, True, True, True),
    ("No_MSR_Blocks", "Remove multi-scale residual SE blocks", {"hgn_mode": "hgn5", "conv_block": "none"}, True, True, True),
    ("Plain_Conv", "Replace MSR with ordinary temporal conv", {"hgn_mode": "hgn5", "conv_block": "plain_conv"}, True, True, True),
    ("No_Transformer", "Remove Transformer encoder (keep attn pool)", {"hgn_mode": "hgn5", "use_transformer": False}, True, True, True),
    ("Mean_Pool", "Replace attention pooling with mean pooling", {"hgn_mode": "hgn5", "pool_type": "mean"}, True, True, True),
    ("E1_No_Aug", "E1: Augmentation off, label smoothing on", {"hgn_mode": "hgn5"}, False, True, True),
    ("E2_No_LS", "E2: Augmentation on, label smoothing off", {"hgn_mode": "hgn5"}, True, False, True),
    ("E3_No_Aug_No_LS", "E3: Augmentation off, label smoothing off", {"hgn_mode": "hgn5"}, False, False, True),
    ("No_Temp_Cal", "Full MATS-Net v3 without temperature scaling", {"hgn_mode": "hgn5"}, True, True, False),
]


def load_v3_splits(cfg: dict) -> dict:
    """Load Phase 1 v3 splits using v3 preprocessors (never touches v2.0 preprocessors)."""
    p = cfg["paths"]
    data_npz = np.load(p["legacy_processed_dir"] / "dataset.npz")
    with open(p["preprocessors_dir"] / "scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    idx = load_json(p["preprocessors_dir"] / "split_indices.json")["indices"]
    class_names = load_json(p["preprocessors_dir"] / "class_map.json")["class_names"]

    def norm(x):
        return scaler.transform(x.reshape(-1, x.shape[-1])).reshape(x.shape).astype(np.float32)

    X, y = data_npz["X"], data_npz["y"]
    out = {s: (norm(X[i]), y[i]) for s, i in ((k, np.asarray(v)) for k, v in idx.items())}
    for key in data_npz.files:
        if key.endswith("_X") and key != "X":
            sub = key[:-2]
            out[f"external_{sub}"] = (norm(data_npz[key]), data_npz[f"{sub}_y"])
    out["class_names"] = class_names
    out["scaler"] = scaler
    return out


@torch.no_grad()
def fit_temperature(model: MATSNetV3, Xva: np.ndarray, yva: np.ndarray, device) -> float:
    model.eval()
    model.temperature.fill_(1.0)
    logits = torch.cat([model(torch.from_numpy(Xva[i:i + 256]).to(device)) for i in range(0, len(Xva), 256)])
    y = torch.from_numpy(yva).to(device)
    grid = torch.logspace(np.log10(0.5), np.log10(2.0), 200, device=device)
    nll = torch.stack([nn.functional.cross_entropy(logits / t, y) for t in grid])
    t = float(grid[nll.argmin()])
    model.temperature.fill_(t)
    return t


def load_v3_checkpoint(path: Path, device) -> tuple[MATSNetV3, dict]:
    ck = torch.load(path, map_location=device, weights_only=False)
    model = MATSNetV3(
        ck["num_classes"],
        np.zeros(ck["input_dim"]),
        np.ones(ck["input_dim"]),
        input_dim=ck["input_dim"],
        sequence_length=ck["sequence_length"],
        **ck["hparams"],
    ).to(device)
    model.load_state_dict(ck["state_dict"])
    return model.eval(), ck


def evaluate_v3_model(model: MATSNetV3, ck: dict, data: dict, device) -> dict:
    K = len(data["class_names"])
    Xte, yte = data["test"]
    m_test = classification_metrics(yte, predict_proba(model, Xte, device), K)
    lat_med, lat_p95 = measure_latency(model, torch.from_numpy(Xte[:1]), device, warmup=10, repeats=100)

    ext_scores = {}
    for key in (k for k in data if k.startswith("external_")):
        Xe, ye = data[key]
        me = classification_metrics(ye, predict_proba(model, Xe, device), K)
        ext_scores[key.replace("external_", "")] = me

    mob_f1 = ext_scores["mobile_data"]["macro_f1"]
    web_f1 = ext_scores["webcam_data"]["macro_f1"]
    return {
        "params": count_parameters(model),
        "params_M": round(count_parameters(model) / 1e6, 4),
        "hgn_dim": model.hgn.out_features,
        "best_val_epoch": ck["best_epoch"],
        "val_macro_f1": round(ck["val_metrics"]["macro_f1"], 4),
        "train_time_s": round(ck["train_time_s"], 1),
        "temperature": round(float(model.temperature.item()), 4),
        "test_accuracy": round(m_test["accuracy"], 4),
        "test_macro_f1": round(m_test["macro_f1"], 4),
        "test_weighted_f1": round(m_test["weighted_f1"], 4),
        "test_log_loss": round(m_test["log_loss"], 4),
        "test_ece": round(m_test["ece"], 4),
        "mobile_macro_f1": round(mob_f1, 4),
        "webcam_macro_f1": round(web_f1, 4),
        "cross_device_macro_f1": round(float((mob_f1 + web_f1) / 2.0), 4),
        "latency_ms": round(lat_med, 3),
        "latency_p95_ms": round(lat_p95, 3),
    }


def train_v3_variant(
    cfg: dict,
    data: dict,
    tag: str,
    arch_kwargs: dict,
    use_aug: bool,
    use_ls: bool,
    use_temp: bool,
    ckpt_path: Path,
    curves_dir: Path,
    device,
) -> tuple[MATSNetV3, dict]:
    tc = cfg["training_v3"]
    set_seed(cfg["seed"])
    scaler = data["scaler"]
    (Xtr, ytr), (Xva, yva) = data["train"], data["validation"]
    K, T, F = len(data["class_names"]), Xtr.shape[1], Xtr.shape[2]

    hp = {
        "hidden": tc["hidden"],
        "dropout": tc["dropout"],
        "heads": tc["heads"],
        "num_blocks": tc["num_blocks"],
        **arch_kwargs,
    }
    model = MATSNetV3(K, scaler.mean_, scaler.scale_, input_dim=F, sequence_length=T, **hp).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=tc["learning_rate"], weight_decay=tc["weight_decay"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="max", factor=tc["lr_scheduler"]["factor"], patience=tc["lr_scheduler"]["patience"]
    )
    ls = tc["label_smoothing"] if use_ls else 0.0
    loss_fn = nn.CrossEntropyLoss(label_smoothing=ls)
    aug = LandmarkAugmenterV3(cfg["augmentation_v3"], seed=cfg["seed"]) if use_aug else None
    raw_tr = Xtr * scaler.scale_.astype(np.float32) + scaler.mean_.astype(np.float32)
    rng = np.random.default_rng(cfg["seed"])
    class_names = data["class_names"]

    history, best_f1, best_state, best_epoch, wait, best_val = [], -1.0, None, 0, 0, None
    t0 = time.time()
    for epoch in range(1, tc["max_epochs"] + 1):
        model.train()
        order = rng.permutation(len(ytr))
        total, preds = 0.0, []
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
            logits = model(xb_t)
            loss = loss_fn(logits, yb_t)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), tc["gradient_clip_norm"])
            opt.step()
            total += loss.item() * len(idx)
            preds.append((idx, logits.argmax(1).cpu().numpy()))

        pred_all = np.empty(len(ytr), dtype=np.int64)
        for idx, p in preds:
            pred_all[idx] = p
        train_f1 = classification_metrics(ytr, np.eye(K)[pred_all], K)["macro_f1"]
        val = classification_metrics(yva, predict_proba(model, Xva, device), K)
        history.append({
            "epoch": epoch,
            "lr": opt.param_groups[0]["lr"],
            "train_loss": total / len(ytr),
            "train_macro_f1": train_f1,
            "val_loss": val["log_loss"],
            "val_accuracy": val["accuracy"],
            "val_macro_f1": val["macro_f1"],
        })
        improved = val["macro_f1"] > best_f1 + 1e-9
        if improved:
            best_f1, best_epoch, wait, best_val = val["macro_f1"], epoch, 0, val
            best_state = copy.deepcopy(model.state_dict())
        else:
            wait += 1
        sched.step(val["macro_f1"])
        print(f"[{tag}] ep {epoch:02d} loss {total/len(ytr):.4f} trF1 {train_f1:.4f} valF1 {val['macro_f1']:.4f}{' *' if improved else ''}", flush=True)
        if wait >= tc["early_stopping_patience"]:
            break

    train_time = time.time() - t0
    model.load_state_dict(best_state)
    temp = fit_temperature(model, Xva, yva, device) if use_temp else 1.0
    model.temperature.fill_(temp)

    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    ck = {
        "model_key": "mats_net_v3",
        "variant": tag,
        "state_dict": copy.deepcopy(model.state_dict()),
        "input_dim": F,
        "num_classes": K,
        "sequence_length": T,
        "hparams": hp,
        "use_aug": use_aug,
        "label_smoothing": ls,
        "temperature": temp,
        "best_epoch": best_epoch,
        "val_metrics": best_val,
        "train_time_s": train_time,
        "seed": cfg["seed"],
    }
    torch.save(ck, ckpt_path)
    curves_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(history).to_csv(curves_dir / f"{tag}_history.csv", index=False, float_format="%.5f")
    return model.eval(), ck


def plot_ablation_figures(hgn_df: pd.DataFrame, arch_df: pd.DataFrame, fig_dir: Path) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    if len(hgn_df) > 0:
        fig, ax = plt.subplots(figsize=(10, 4.2))
        x = np.arange(len(hgn_df))
        w = 0.25
        ax.bar(x - w, hgn_df["test_macro_f1"] * 100, w, label="Test (laptop)")
        ax.bar(x, hgn_df["mobile_macro_f1"] * 100, w, label="Phone (mobile)")
        ax.bar(x + w, hgn_df["webcam_macro_f1"] * 100, w, label="Webcam")
        ax.set_xticks(x, hgn_df["variant"], rotation=15)
        ax.set_ylabel("Macro-F1 (%)")
        ax.set_ylim(0, 105)
        ax.set_title("HGN Feature-Level Progression (HGN-0 to HGN-5)")
        ax.legend()
        fig.tight_layout()
        fig.savefig(fig_dir / "hgn_progression.png", dpi=150)
        plt.close(fig)

    if len(arch_df) > 0:
        fig, ax = plt.subplots(figsize=(11, 4.5))
        x = np.arange(len(arch_df))
        ax.bar(x, arch_df["cross_device_macro_f1"] * 100, color="#4C72B0")
        ax.set_xticks(x, arch_df["variant"], rotation=25, ha="right")
        ax.set_ylabel("Cross-Device Macro-F1 (%)")
        ax.set_ylim(0, 105)
        ax.set_title("Controlled Architectural & Training Ablations (v3)")
        fig.tight_layout()
        fig.savefig(fig_dir / "architecture_ablation.png", dpi=150)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Phase 3 controlled HGN & architectural ablation runner")
    parser.add_argument("--config", default="configs/config_v3.yaml")
    parser.add_argument("--suite", choices=["all", "hgn", "arch"], default="all")
    parser.add_argument("--only", nargs="*", help="Run only specific variant names")
    parser.add_argument("--skip-existing", action="store_true", help="Reuse existing checkpoints if present")
    args = parser.parse_args()

    cfg = load_v3_config(args.config)
    p3 = {k: PROJECT_ROOT / v for k, v in cfg["paths_phase3"].items()}
    p3["output_dir"].mkdir(parents=True, exist_ok=True)
    device = get_device()
    data = load_v3_splits(cfg)

    def run_list(variants, csv_name: str):
        csv_path = p3["output_dir"] / csv_name
        existing = pd.read_csv(csv_path).set_index("variant").to_dict(orient="index") if csv_path.exists() else {}
        for tag, desc, arch_kw, use_aug, use_ls, use_temp in variants:
            if args.only and tag not in args.only:
                continue
            ckpt = p3["checkpoints_dir"] / f"{tag}.pt"
            if tag == "No_Temp_Cal" and not ckpt.exists():
                full_ckpt = p3["checkpoints_dir"] / "Full_MATSNet_v3.pt"
                if not full_ckpt.exists():
                    full_ckpt = p3["checkpoints_dir"] / "HGN-5.pt"
                if full_ckpt.exists():
                    model, ck = load_v3_checkpoint(full_ckpt, device)
                    model.temperature.fill_(1.0)
                    metrics = evaluate_v3_model(model, ck, data, device)
                    existing[tag] = {"variant": tag, "description": desc, "augment": True, "label_smoothing": cfg["training_v3"]["label_smoothing"], **metrics}
                    pd.DataFrame(list(existing.values())).to_csv(csv_path, index=False, float_format="%.4f")
                    continue
            if args.skip_existing and ckpt.exists():
                model, ck = load_v3_checkpoint(ckpt, device)
            else:
                model, ck = train_v3_variant(cfg, data, tag, arch_kw, use_aug, use_ls, use_temp, ckpt, p3["curves_dir"], device)
            metrics = evaluate_v3_model(model, ck, data, device)
            existing[tag] = {
                "variant": tag,
                "description": desc,
                "augment": use_aug,
                "label_smoothing": ck["label_smoothing"],
                "sha256": file_sha256(ckpt),
                **metrics,
            }
            df_out = pd.DataFrame(list(existing.values()))
            df_out.to_csv(csv_path, index=False, float_format="%.4f")
        return pd.read_csv(csv_path) if csv_path.exists() else pd.DataFrame()

    hgn_df = run_list(HGN_VARIANTS, "hgn_ablation_results.csv") if args.suite in ("all", "hgn") else pd.DataFrame()
    arch_df = run_list(ARCH_VARIANTS, "architecture_ablation_results.csv") if args.suite in ("all", "arch") else pd.DataFrame()
    plot_ablation_figures(hgn_df, arch_df, p3["figures_dir"])


if __name__ == "__main__":
    main()
