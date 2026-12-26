"""[RESEARCH UPGRADE · Phase 1] Reproducible, leakage-audited data pipeline (v3).

Preserves the v2.0 baseline pipeline (`src/data_pipeline.py`), `saved_models/preprocessors/*`,
and `experiments/*` completely untouched. Writes all Phase 1 artefacts to `research_upgrade/phase1/`.

Run:
    python -m src.data_pipeline_v3
"""
from __future__ import annotations

import argparse
import json
import pickle
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from .data_pipeline import nearest_neighbour_leakage, normalise_label
from .metrics import classification_metrics, load_checkpoint_model, predict_proba
from .utils import PROJECT_ROOT, array_sha256, file_sha256, get_device, load_json, save_json, set_seed


DEVICE_TYPE_MAP = {
    "laptop_data": "laptop",
    "mobile_data": "mobile",
    "webcam_data": "webcam",
}


def load_v3_config(path: str | Path = "configs/config_v3.yaml") -> dict:
    p = Path(path)
    if not p.is_absolute():
        p = PROJECT_ROOT / p
    cfg = yaml.safe_load(p.read_text(encoding="utf-8"))
    cfg["_config_path"] = str(p)
    cfg["paths"] = {k: PROJECT_ROOT / v for k, v in cfg["paths"].items()}
    return cfg


def map_exclusion_status(reason: str, label_key: str, excluded_labels: set[str]) -> str:
    """Map legacy manifest exclusion reasons to canonical Phase 1 sample_status values."""
    if label_key in excluded_labels:
        return "excluded_placeholder"
    r = (reason or "").strip().lower()
    if "nan" in r or "infinite" in r or "inconsistent" in r or "missing or repeated" in r:
        return "excluded_invalid"
    if "entirely zero" in r:
        return "excluded_no_hand"
    if "shorter than" in r:
        return "excluded_short"
    if "placeholder" in r:
        return "excluded_placeholder"
    if "below minimum" in r:
        return "excluded_low_frequency"
    if "different labels" in r:
        return "excluded_label_conflict"
    if "duplicate" in r:
        return "excluded_duplicate"
    return "excluded_invalid"


def contiguous_take_block_guard_split(
    labels: np.ndarray,
    takes: np.ndarray,
    block_size: int,
    train_blocks: int,
    guard_takes: int = 1,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Assign contiguous take-blocks per class and purge boundary takes within `guard_takes`.

    - Blocks `0 .. train_blocks-1` -> train
    - Remaining blocks (`train_blocks ..`) -> validation and test (alternating 1/2 and 2/1 per class)
    - Any training clip whose `take` is within `<= guard_takes` of any validation/test clip
      of the same class is marked as purged (`guard_purged = True`).
    """
    blocks = takes // block_size
    split = np.empty(len(labels), dtype=object)
    guard_purged = np.zeros(len(labels), dtype=bool)

    for k, cls in enumerate(np.unique(labels)):
        mask = labels == cls
        cls_blocks = np.sort(np.unique(blocks[mask]))
        if len(cls_blocks) < train_blocks + 2:
            raise ValueError(f"class {cls} has too few take blocks ({len(cls_blocks)})")
        tr_blocks = cls_blocks[:train_blocks]
        rest = cls_blocks[train_blocks:]
        n_val = int(np.ceil(len(rest) / 2)) if k % 2 == 0 else len(rest) // 2
        val_blocks = rest[:n_val]
        test_blocks = rest[n_val:]

        assignment = {b: "train" for b in tr_blocks}
        assignment.update({b: "validation" for b in val_blocks})
        assignment.update({b: "test" for b in test_blocks})

        cls_idx = np.flatnonzero(mask)
        cls_split = np.array([assignment[b] for b in blocks[cls_idx]], dtype=object)
        split[cls_idx] = cls_split

        if guard_takes > 0:
            eval_takes = takes[cls_idx[cls_split != "train"]]
            for i_local, i_global in enumerate(cls_idx):
                if cls_split[i_local] == "train":
                    if np.any(np.abs(eval_takes - takes[i_global]) <= guard_takes):
                        guard_purged[i_global] = True

    splits = {
        s: np.flatnonzero((split == s) & (~guard_purged))
        for s in ("train", "validation", "test")
    }
    return splits, guard_purged


def investigate_adjacent_nn(
    X: np.ndarray,
    labels: np.ndarray,
    takes: np.ndarray,
    splits: dict[str, np.ndarray],
    class_names: list[str],
) -> list[dict]:
    """Return every test clip whose nearest training neighbour is an adjacent take (|dt| <= 1) of the same class."""
    flat = X.reshape(len(X), -1).astype(np.float32)
    tr, te = splits["train"], splits["test"]
    a, b = flat[te], flat[tr]
    d = (a ** 2).sum(1)[:, None] + (b ** 2).sum(1)[None, :] - 2 * a @ b.T
    nn_local = d.argmin(1)
    nn_global = tr[nn_local]
    cases = []
    for i, te_idx in enumerate(te):
        tr_idx = nn_global[i]
        if labels[tr_idx] == labels[te_idx] and abs(int(takes[tr_idx]) - int(takes[te_idx])) <= 1:
            cases.append({
                "test_idx": int(te_idx),
                "train_idx": int(tr_idx),
                "class": class_names[int(labels[te_idx])],
                "test_take": int(takes[te_idx]),
                "train_take": int(takes[tr_idx]),
                "test_block": int(takes[te_idx]) // 5,
                "train_block": int(takes[tr_idx]) // 5,
                "nn_distance": round(float(np.sqrt(max(d[i, nn_local[i]], 0.0))), 4),
            })
    return cases


def compute_clip_hand_detection_rate(X: np.ndarray) -> np.ndarray:
    """Fraction of frames (out of T) where at least one hand has non-zero coordinates."""
    hands = np.abs(X.reshape(len(X), X.shape[1], 2, 63)).sum(axis=-1) > 1e-4
    return hands.any(axis=-1).mean(axis=-1)


def run_common_class_evaluation(cfg: dict, data_npz: np.lib.npyio.NpzFile, class_names: list[str]) -> pd.DataFrame:
    """Evaluate all 5 saved v2.0 models on 67-class phone, 61-class webcam, and common 61-class phone."""
    p = cfg["paths"]
    with open(p["legacy_preprocessors_dir"] / "scaler.pkl", "rb") as f:
        scaler = pickle.load(f)

    def norm(arr: np.ndarray) -> np.ndarray:
        return scaler.transform(arr.reshape(-1, arr.shape[-1])).reshape(arr.shape).astype(np.float32)

    X_mob = norm(data_npz["mobile_data_X"])
    y_mob = data_npz["mobile_data_y"]
    X_web = norm(data_npz["webcam_data_X"])
    y_web = data_npz["webcam_data_y"]

    common_classes = sorted(set(np.unique(y_mob).tolist()) & set(np.unique(y_web).tolist()))
    mob_only = sorted(set(np.unique(y_mob).tolist()) - set(np.unique(y_web).tolist()))
    mob_common_mask = np.isin(y_mob, common_classes)

    manifest = load_json(p["legacy_weights_manifest"])
    models = [
        (m["model"], p["legacy_baselines_dir"] / m["file"], m["sha256"])
        for m in manifest["models"]
    ]
    prop = manifest["proposed"]
    models.append((prop["model"], p["legacy_proposed_dir"] / prop["file"], prop["sha256"]))

    device = get_device()
    K = len(class_names)
    rows = []
    eval_sets = [
        ("mobile_67_all", "mobile_data", "67_all", X_mob, y_mob),
        ("mobile_61_common", "mobile_data", "61_common", X_mob[mob_common_mask], y_mob[mob_common_mask]),
        ("webcam_61_all", "webcam_data", "61_common", X_web, y_web),
    ]

    for model_name, ckpt_path, expected_sha in models:
        if file_sha256(ckpt_path) != expected_sha:
            raise ValueError(f"Checksum mismatch for {ckpt_path}")
        model, _ = load_checkpoint_model(ckpt_path, device)
        probs_cache = {}
        for eval_id, subset, vocab_scope, Xe, ye in eval_sets:
            if subset not in probs_cache:
                probs_cache[subset] = predict_proba(model, Xe if vocab_scope == "67_all" or subset == "webcam_data" else X_mob, device)
            prob = probs_cache[subset] if (subset == "webcam_data" or vocab_scope == "67_all") else probs_cache[subset][mob_common_mask]
            m = classification_metrics(ye, prob, K, top_k=cfg["evaluation"]["top_k"])
            rows.append({
                "model": model_name,
                "eval_id": eval_id,
                "subset": subset,
                "vocab_scope": vocab_scope,
                "n_clips": int(len(ye)),
                "n_classes": int(len(np.unique(ye))),
                "accuracy": round(m["accuracy"], 4),
                "balanced_accuracy": round(m["balanced_accuracy"], 4),
                "macro_precision": round(m["macro_precision"], 4),
                "macro_recall": round(m["macro_recall"], 4),
                "macro_f1": round(m["macro_f1"], 4),
                "weighted_f1": round(m["weighted_f1"], 4),
                "roc_auc_macro_ovr": round(m["roc_auc_macro_ovr"], 4),
                "ece": round(m["ece"], 4),
            })

    df = pd.DataFrame(rows)
    # Add two-device unweighted and sample-weighted common-61 averages per model
    summary_rows = []
    for model_name, grp in df[df.vocab_scope == "61_common"].groupby("model", sort=False):
        mob_r = grp[grp.subset == "mobile_data"].iloc[0]
        web_r = grp[grp.subset == "webcam_data"].iloc[0]
        n_tot = mob_r.n_clips + web_r.n_clips
        summary_rows.append({
            "model": model_name,
            "eval_id": "common_61_average",
            "subset": "mobile+webcam",
            "vocab_scope": "61_common",
            "n_clips": int(n_tot),
            "n_classes": 61,
            "accuracy": round((mob_r.accuracy * mob_r.n_clips + web_r.accuracy * web_r.n_clips) / n_tot, 4),
            "balanced_accuracy": round((mob_r.balanced_accuracy + web_r.balanced_accuracy) / 2, 4),
            "macro_precision": round((mob_r.macro_precision + web_r.macro_precision) / 2, 4),
            "macro_recall": round((mob_r.macro_recall + web_r.macro_recall) / 2, 4),
            "macro_f1": round((mob_r.macro_f1 + web_r.macro_f1) / 2, 4),
            "weighted_f1": round((mob_r.weighted_f1 * mob_r.n_clips + web_r.weighted_f1 * web_r.n_clips) / n_tot, 4),
            "roc_auc_macro_ovr": round((mob_r.roc_auc_macro_ovr + web_r.roc_auc_macro_ovr) / 2, 4),
            "ece": round((mob_r.ece * mob_r.n_clips + web_r.ece * web_r.n_clips) / n_tot, 4),
        })
    out = pd.concat([df, pd.DataFrame(summary_rows)], ignore_index=True)
    out.attrs["mobile_only_classes"] = [class_names[i] for i in mob_only]
    return out


def build_v3(cfg: dict) -> dict:
    set_seed(cfg["seed"])
    p, ds, sp = cfg["paths"], cfg["dataset"], cfg["split_v3"]
    out_dir = p["phase1_dir"]
    pre_dir = p["preprocessors_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    pre_dir.mkdir(parents=True, exist_ok=True)

    # Load authoritative legacy manifest + cached tensors + legacy preprocessors
    legacy_manifest = pd.read_csv(p["legacy_manifest_csv"])
    legacy_splits_df = pd.read_csv(p["legacy_preprocessors_dir"] / "split_assignments.csv")
    legacy_split_idx = load_json(p["legacy_preprocessors_dir"] / "split_indices.json")["indices"]
    class_map = load_json(p["legacy_preprocessors_dir"] / "class_map.json")
    class_names = class_map["class_names"]
    label_to_id = class_map["label_to_id"]
    primary_keys = set(label_to_id.keys())

    data_npz = np.load(p["legacy_processed_dir"] / "dataset.npz")
    X_prim, y_prim, takes_prim = data_npz["X"], data_npz["y"], data_npz["takes"]

    # Verify primary ordering matches legacy_splits_df
    assert len(X_prim) == len(legacy_splits_df) == 3347

    # Compute v3 stricter group-aware split with guard band
    v3_splits, guard_purged = contiguous_take_block_guard_split(
        y_prim, takes_prim, sp["block_size"], sp["train_blocks_per_class"], sp["guard_takes"]
    )
    v3_groups = np.array([f"{l}:{t // sp['block_size']}" for l, t in zip(y_prim, takes_prim)])

    # Verify zero group overlap and zero exact duplicate overlap
    for a, b in (("train", "validation"), ("train", "test"), ("validation", "test")):
        assert not (set(v3_groups[v3_splits[a]]) & set(v3_groups[v3_splits[b]])), f"Group overlap {a}/{b}"
    hashes_prim = legacy_splits_df["content_hash"].to_numpy()
    for a, b in (("train", "validation"), ("train", "test"), ("validation", "test")):
        assert not (set(hashes_prim[v3_splits[a]]) & set(hashes_prim[v3_splits[b]])), f"Hash overlap {a}/{b}"
    for name, idx in v3_splits.items():
        assert len(np.unique(y_prim[idx])) == len(class_names), f"Missing class in {name}"

    # Fit v3 StandardScaler on v3 TRAINING frames only
    scaler_v3 = StandardScaler().fit(X_prim[v3_splits["train"]].reshape(-1, X_prim.shape[2]))
    scaler_v3.scale_[scaler_v3.scale_ < 1e-6] = 1.0
    with open(pre_dir / "scaler.pkl", "wb") as f:
        pickle.dump(scaler_v3, f)
    save_json(pre_dir / "scaler_params.json", {
        "n_features_in": int(scaler_v3.n_features_in_),
        "n_samples_seen": int(scaler_v3.n_samples_seen_),
        "mean": scaler_v3.mean_.tolist(),
        "scale": scaler_v3.scale_.tolist(),
    })
    save_json(pre_dir / "class_map.json", class_map)
    save_json(pre_dir / "split_indices.json", {
        "strategy": sp["strategy"],
        "block_size": sp["block_size"],
        "train_blocks_per_class": sp["train_blocks_per_class"],
        "guard_takes": sp["guard_takes"],
        "seed": cfg["seed"],
        "dataset_revision": ds["revision"],
        "subset": ds["primary_subset"],
        "split_sha256": array_sha256(np.concatenate([v3_splits[s] for s in ("train", "validation", "test")])),
        "indices": {k: v.tolist() for k, v in v3_splits.items()},
        "guard_purged_indices": np.flatnonzero(guard_purged).tolist(),
    })
    shutil.copyfile(cfg["_config_path"], pre_dir / "config_snapshot.yaml")

    # Map primary (label_key, take) -> v3 split & status
    v3_split_arr = np.empty(len(y_prim), dtype=object)
    for s_name, idx in v3_splits.items():
        v3_split_arr[idx] = s_name
    v3_split_arr[guard_purged] = "purged_guard_band"

    prim_lookup = {}
    hand_det_prim = compute_clip_hand_detection_rate(X_prim)
    for i, r in legacy_splits_df.iterrows():
        prim_lookup[(r["label_key"], int(r["take"]))] = {
            "v3_split": v3_split_arr[i],
            "original_split": r["split"],
            "group": r["group"],
            "hand_detection_rate": float(hand_det_prim[i]),
            "purged": bool(guard_purged[i]),
        }

    # Build authoritative 7,097-row dataset_manifest.csv
    excluded_labels = {normalise_label(l) for l in ds["exclude_labels"]}
    manifest_rows = []
    for r in legacy_manifest.itertuples():
        lk = r.label_key
        sub = r.subset
        take = int(r.take)
        dev = DEVICE_TYPE_MAP.get(sub, sub)
        clip_id = f"{sub}/{r.label}/{take}"
        rec_group = f"{lk}:{take // sp['block_size']}"
        frames = int(r.frames) if pd.notna(r.frames) else 0
        sha = str(r.content_hash) if pd.notna(r.content_hash) else ""
        approx_hdr = round(1.0 - float(r.zero_fraction), 4) if pd.notna(r.zero_fraction) else 0.0

        if r.status == "excluded":
            status = map_exclusion_status(str(r.reason), lk, excluded_labels)
            split_col = "excluded"
            hdr = approx_hdr
        elif sub == ds["primary_subset"]:
            info = prim_lookup[(lk, take)]
            hdr = round(info["hand_detection_rate"], 4)
            if info["purged"]:
                status = "excluded_guard_band"
                split_col = "excluded"
            else:
                split_col = info["v3_split"]
                status = {
                    "train": "kept_for_training",
                    "validation": "kept_for_validation",
                    "test": "kept_for_testing",
                }[split_col]
        else:
            # External subset
            if lk in excluded_labels:
                status = "excluded_placeholder"
                split_col = "excluded"
            elif lk not in primary_keys:
                status = "excluded_out_of_vocabulary"
                split_col = "excluded"
            else:
                status = "kept_for_external_evaluation"
                split_col = f"external_{dev}"
            hdr = approx_hdr

        manifest_rows.append({
            "clip_id": clip_id,
            "class_label": r.label,
            "label_key": lk,
            "source_subset": sub,
            "recording_group": rec_group,
            "take_number": take,
            "device_type": dev,
            "split": split_col,
            "sample_status": status,
            "sha256": sha,
            "frame_count": frames,
            "hand_detection_rate": hdr,
        })

    v3_manifest_df = pd.DataFrame(manifest_rows)
    v3_manifest_df.to_csv(out_dir / "dataset_manifest.csv", index=False)

    # Save primary split_assignments.csv with both original and v3 splits
    split_df = legacy_splits_df.copy()
    split_df["clip_id"] = [f"{ds['primary_subset']}/{r.label}/{r.take}" for r in split_df.itertuples()]
    split_df["original_split"] = split_df["split"]
    split_df["v3_split"] = v3_split_arr
    split_df["sample_status"] = [
        "excluded_guard_band" if gp else f"kept_for_{'testing' if s == 'test' else s}"
        for s, gp in zip(v3_split_arr, guard_purged)
    ]
    split_df.to_csv(out_dir / "split_assignments.csv", index=False)

    # Split leakage verification: random vs original v2 vs stricter v3
    old_splits = {k: np.asarray(v) for k, v in legacy_split_idx.items()}
    rand_tr, rand_rest = train_test_split(np.arange(len(y_prim)), test_size=0.30, stratify=y_prim, random_state=cfg["seed"])
    _, rand_te = train_test_split(rand_rest, test_size=0.50, stratify=y_prim[rand_rest], random_state=cfg["seed"])

    leak_rows = [
        {"split": "random_stratified", **nearest_neighbour_leakage(X_prim, y_prim, takes_prim, {"train": rand_tr, "test": rand_te})},
        {"split": "v2_take_block_group", **nearest_neighbour_leakage(X_prim, y_prim, takes_prim, old_splits)},
        {"split": "v3_contiguous_block_guard", **nearest_neighbour_leakage(X_prim, y_prim, takes_prim, v3_splits)},
    ]
    pd.DataFrame(leak_rows).to_csv(out_dir / "split_leakage_comparison.csv", index=False)

    adj_cases_v2 = investigate_adjacent_nn(X_prim, y_prim, takes_prim, old_splits, class_names)
    adj_cases_v3 = investigate_adjacent_nn(X_prim, y_prim, takes_prim, v3_splits, class_names)

    # Common-class comparison (67 vs 61)
    common_df = run_common_class_evaluation(cfg, data_npz, class_names)
    common_df.to_csv(out_dir / "common_class_comparison.csv", index=False)

    # Reconciled summary JSON
    status_counts = v3_manifest_df["sample_status"].value_counts().to_dict()
    by_subset_status = (
        v3_manifest_df.groupby(["source_subset", "sample_status"]).size().unstack(fill_value=0).to_dict(orient="index")
    )
    summary = {
        "version": cfg["version"],
        "dataset": ds["hf_repo"],
        "revision": ds["revision"],
        "archive": ds["archive"],
        "seed": cfg["seed"],
        "source_mode": "local_cached_manifest_and_npz" if not (p["raw_dir"] / ds["archive"]).exists() else "raw_archive",
        "total_original_clips": int(len(v3_manifest_df)),
        "sample_status_counts": {k: int(v) for k, v in status_counts.items()},
        "by_subset_status": {s: {k: int(v) for k, v in d.items() if v > 0} for s, d in by_subset_status.items()},
        "final_vocabulary_classes": len(class_names),
        "v3_split_strategy": sp["strategy"],
        "v3_guard_takes": sp["guard_takes"],
        "v3_split_counts": {k: int(len(v)) for k, v in v3_splits.items()},
        "v3_guard_purged_count": int(guard_purged.sum()),
        "v3_group_overlap": 0,
        "v3_exact_duplicate_overlap": 0,
        "leakage_comparison": leak_rows,
        "v2_adjacent_nn_cases_count": len(adj_cases_v2),
        "v2_adjacent_nn_cases": adj_cases_v2,
        "v3_adjacent_nn_cases_count": len(adj_cases_v3),
        "mobile_only_classes_6": common_df.attrs["mobile_only_classes"],
        "common_classes_count": 61,
    }
    save_json(out_dir / "dataset_summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description="Run Phase 1 Dataset Integrity & Evaluation Protocol (v3)")
    parser.add_argument("--config", default="configs/config_v3.yaml")
    args = parser.parse_args()
    summary = build_v3(load_v3_config(args.config))
    print(json.dumps({k: v for k, v in summary.items() if k != "v2_adjacent_nn_cases"}, indent=2))


if __name__ == "__main__":
    main()
