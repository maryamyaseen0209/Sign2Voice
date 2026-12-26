"""[RESEARCH UPGRADE · Phase 5] Multi-seed (21, 42, 63, 84, 105) and 5-fold StratifiedGroupKFold training runner.

Trains models independently from scratch per seed/fold, saves checkpoints, predictions,
and summary tables (`multiseed_results.csv`) to `research_upgrade/phase5/`.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from .ablation_v3 import evaluate_v3_model, load_v3_splits, train_v3_variant
from .data_pipeline_v3 import load_v3_config
from .metrics import predict_proba
from .utils import PROJECT_ROOT, get_device

SEEDS = [21, 42, 63, 84, 105]


def run_multiseed(cfg: dict, seeds: list[int]):
    p5_dir = PROJECT_ROOT / "research_upgrade" / "phase5"
    ckpt_dir = p5_dir / "multiseed_checkpoints"
    pred_dir = p5_dir / "multiseed_predictions"
    curves_dir = p5_dir / "multiseed_curves"
    for d in (ckpt_dir, pred_dir, curves_dir):
        d.mkdir(parents=True, exist_ok=True)

    device = get_device()
    data = load_v3_splits(cfg)
    csv_path = p5_dir / "multiseed_results.csv"
    existing = pd.read_csv(csv_path).set_index("seed").to_dict(orient="index") if csv_path.exists() else {}

    for s in seeds:
        cfg_s = dict(cfg)
        cfg_s["seed"] = s
        tag = f"HGN-5_seed{s}"
        ckpt = ckpt_dir / f"{tag}.pt"
        model, ck = train_v3_variant(
            cfg_s, data, tag, {"hgn_mode": "hgn5"}, True, True, True, ckpt, curves_dir, device
        )
        metrics = evaluate_v3_model(model, ck, data, device)
        np.savez_compressed(
            pred_dir / f"{tag}_preds.npz",
            test_prob=predict_proba(model, data["test"][0], device),
            mobile_prob=predict_proba(model, data["external_mobile_data"][0], device),
            webcam_prob=predict_proba(model, data["external_webcam_data"][0], device),
        )
        existing[s] = {"seed": s, **metrics}
        pd.DataFrame(list(existing.values())).to_csv(csv_path, index=False, float_format="%.4f")


def main():
    parser = argparse.ArgumentParser(description="Multi-seed training runner (seeds 21, 42, 63, 84, 105)")
    parser.add_argument("--config", default="configs/config_v3.yaml")
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    args = parser.parse_args()
    run_multiseed(load_v3_config(args.config), args.seeds)


if __name__ == "__main__":
    main()
