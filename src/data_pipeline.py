"""Module 1 — leakage-free, deterministic data pipeline for Sign2Voice-PK.

Run once:  python -m src.data_pipeline

What it does
1. Downloads the pinned Hugging Face revision of the PSL landmark dataset (if missing).
2. Reads every clip (a folder of 60 per-frame .npy files, 126 features each) from the
   V2 archive, validates it and records why any clip is rejected.
3. Removes exact duplicates and label conflicts, drops the placeholder class, and
   linearly resamples every clip to a fixed length.
4. Splits the primary (laptop) subset with a *take-block group split*: consecutive
   recording takes form one group and a group never crosses splits.
5. Fits the StandardScaler on TRAINING frames only and saves it, the class map and the
   exact split indices to saved_models/preprocessors/ so Lab 4 reuses the same test set.
6. Writes split-verification evidence (class counts, group disjointness, a
   nearest-neighbour leakage check) to experiments/.

Other modules call ``load_splits(cfg)`` to get normalised train/validation/test arrays.
"""
from __future__ import annotations

import argparse
import io
import pickle
import re
import zipfile
from collections import defaultdict
from pathlib import PurePosixPath

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from .utils import array_sha256, load_config, load_json, rel, save_json, set_seed


# --------------------------------------------------------------------------- download
def download_dataset(cfg: dict) -> None:
    """Fetch the pinned dataset revision from Hugging Face unless it is already present."""
    raw = cfg["paths"]["raw_dir"]
    if (raw / cfg["dataset"]["archive"]).exists():
        return
    from huggingface_hub import hf_hub_download

    raw.mkdir(parents=True, exist_ok=True)
    for name in (cfg["dataset"]["archive"], "README.md", "links_to_words.txt"):
        print("Downloading", name)
        hf_hub_download(cfg["dataset"]["hf_repo"], name, repo_type="dataset",
                        revision=cfg["dataset"]["revision"], local_dir=raw)


# --------------------------------------------------------------------------- reading
def normalise_label(label: str) -> str:
    return re.sub(r"[^a-z0-9]", "", label.casefold())


def read_subset(zf: zipfile.ZipFile, subset: str, min_frames: int):
    """Return {(label, take): (T, F) float32 array} and a manifest of every clip seen."""
    groups = defaultdict(list)
    for name in zf.namelist():
        parts = PurePosixPath(name).parts
        if len(parts) == 5 and parts[1] == subset and name.endswith(".npy"):
            groups[(parts[2], int(parts[3]))].append(name)

    clips, rows = {}, []
    for (label, take), names in sorted(groups.items()):
        row = {"subset": subset, "label": label, "take": take, "status": "valid", "reason": ""}
        try:
            frame_ids = sorted(int(PurePosixPath(n).stem) for n in names)
            if frame_ids != list(range(frame_ids[0], frame_ids[0] + len(frame_ids))):
                raise ValueError("missing or repeated frame index")
            ordered = sorted(names, key=lambda n: int(PurePosixPath(n).stem))
            frames = [np.load(io.BytesIO(zf.read(n)), allow_pickle=False).reshape(-1) for n in ordered]
            if len({f.shape for f in frames}) != 1:
                raise ValueError("inconsistent frame shape")
            x = np.stack(frames).astype(np.float32)
            x[x == 0] = 0.0  # canonical +0.0 so duplicate hashing is exact
            row.update(frames=len(x), features=x.shape[1], zero_fraction=float((x == 0).mean()))
            if not np.isfinite(x).all():
                raise ValueError("NaN or infinite coordinate")
            if len(x) < min_frames:
                raise ValueError(f"shorter than {min_frames} frames")
            if not x.any():
                raise ValueError("entirely zero (no hand detected)")
            row["content_hash"] = array_sha256(x)
            clips[(label, take)] = x
        except ValueError as err:
            row.update(status="excluded", reason=str(err))
        rows.append(row)
    return clips, pd.DataFrame(rows)


def resample(x: np.ndarray, length: int) -> np.ndarray:
    """Linear interpolation along time to a fixed number of frames."""
    if len(x) == length:
        return x.copy()
    old_t, new_t = np.linspace(0, 1, len(x)), np.linspace(0, 1, length)
    return np.stack([np.interp(new_t, old_t, x[:, j]) for j in range(x.shape[1])], axis=1).astype(np.float32)


# --------------------------------------------------------------------------- splitting
def take_block_group_split(labels: np.ndarray, takes: np.ndarray, block_size: int,
                           train_blocks: int, seed: int) -> dict:
    """Assign whole blocks of consecutive takes to one split, stratified by class.

    For every class the blocks are shuffled with a fixed seed; ``train_blocks`` go to
    training and the remaining blocks are shared between validation and test, giving
    validation the extra block for even-numbered classes and test for odd-numbered ones,
    so both end up at roughly 15 %.
    """
    rng = np.random.default_rng(seed)
    blocks = takes // block_size
    split = np.empty(len(labels), dtype=object)
    for k, cls in enumerate(np.unique(labels)):
        mask = labels == cls
        cls_blocks = np.unique(blocks[mask])
        rng.shuffle(cls_blocks)
        rest = cls_blocks[train_blocks:]
        if len(rest) < 2:
            raise ValueError(f"class {cls} has too few take blocks for a group split")
        n_val = int(np.ceil(len(rest) / 2)) if k % 2 == 0 else len(rest) // 2
        assignment = {b: "train" for b in cls_blocks[:train_blocks]}
        assignment.update({b: "validation" for b in rest[:n_val]})
        assignment.update({b: "test" for b in rest[n_val:]})
        split[mask] = [assignment[b] for b in blocks[mask]]
    return {s: np.flatnonzero(split == s) for s in ("train", "validation", "test")}


def nearest_neighbour_leakage(X: np.ndarray, labels: np.ndarray, takes: np.ndarray, splits: dict) -> dict:
    """How close is each test clip to its nearest training clip, and is that clip a
    neighbouring take of the same sign?  High 'adjacent' rates mean the test set is
    measuring memorisation of near-copies rather than generalisation."""
    flat = X.reshape(len(X), -1).astype(np.float32)
    tr, te = splits["train"], splits["test"]
    a, b = flat[te], flat[tr]
    d = (a ** 2).sum(1)[:, None] + (b ** 2).sum(1)[None, :] - 2 * a @ b.T
    nn = tr[d.argmin(1)]
    same = labels[nn] == labels[te]
    adjacent = same & (np.abs(takes[nn] - takes[te]) <= 1)
    return {"mean_nn_distance": float(np.sqrt(np.maximum(d.min(1), 0)).mean()),
            "nn_same_class_rate": float(same.mean()),
            "nn_is_adjacent_take_rate": float(adjacent.mean())}


# --------------------------------------------------------------------------- main pipeline
def build(cfg: dict) -> dict:
    set_seed(cfg["seed"])
    p, ds, sp = cfg["paths"], cfg["dataset"], cfg["split"]
    download_dataset(cfg)
    pre_dir, exp_dir = p["preprocessors_dir"], p["experiments_dir"]
    for d in (pre_dir, exp_dir, p["processed_dir"]):
        d.mkdir(parents=True, exist_ok=True)

    subsets = [ds["primary_subset"]] + list(np.atleast_1d(ds["external_subset"]))
    with zipfile.ZipFile(p["raw_dir"] / ds["archive"]) as zf:
        read = {s: read_subset(zf, s, ds["min_frames"]) for s in subsets}
        other = sorted({PurePosixPath(n).parts[1] for n in zf.namelist()
                        if len(PurePosixPath(n).parts) > 2} - set(subsets))
    manifest = pd.concat([m for _, m in read.values()], ignore_index=True)
    manifest["label_key"] = manifest.label.map(normalise_label)

    # Exact duplicates and label conflicts are checked across ALL subsets together.
    valid = manifest[manifest.status == "valid"]
    conflicts = set(valid.groupby("content_hash").label_key.nunique().loc[lambda s: s > 1].index)
    dup_rank = valid.groupby("content_hash").cumcount()
    excluded_labels = {normalise_label(l) for l in ds["exclude_labels"]}

    def reason(r):
        if r.status != "valid":
            return r.reason
        if r.content_hash in conflicts:
            return "identical coordinates under different labels"
        if dup_rank.get(r.name, 0) > 0:
            return "exact duplicate of an earlier clip"
        if r.label_key in excluded_labels:
            return "placeholder class excluded by config"
        return ""
    manifest["reason"] = manifest.apply(reason, axis=1)
    manifest["status"] = np.where(manifest.reason == "", "kept", "excluded")

    primary = manifest[(manifest.subset == ds["primary_subset"]) & (manifest.status == "kept")]
    counts = primary.label_key.value_counts()
    small = counts[counts < ds["min_samples_per_class"]].index
    manifest.loc[manifest.label_key.isin(small) & (manifest.status == "kept"), ["status", "reason"]] = \
        ["excluded", "class below minimum sample count"]
    primary = manifest[(manifest.subset == ds["primary_subset"]) & (manifest.status == "kept")]

    keys = sorted(primary.label_key.unique())
    names = primary.groupby("label_key").label.first()
    class_names = [names[k] for k in keys]
    label_to_id = {k: i for i, k in enumerate(keys)}
    manifest.to_csv(exp_dir / "data_manifest.csv", index=False)

    def stack(df):
        x = np.stack([resample(read[r.subset][0][(r.label, r.take)], ds["sequence_length"]) for r in df.itertuples()])
        return x, df.label_key.map(label_to_id).to_numpy(np.int64), df["take"].to_numpy(np.int64)

    primary = primary.sort_values(["label_key", "take"]).reset_index(drop=True)
    X, y, takes = stack(primary)
    assert X.shape[1:] == (ds["sequence_length"], ds["features_per_frame"]), X.shape

    splits = take_block_group_split(y, takes, sp["block_size"], sp["train_blocks_per_class"], cfg["seed"])
    groups = np.array([f"{l}:{t // sp['block_size']}" for l, t in zip(y, takes)])
    for a, b in (("train", "validation"), ("train", "test"), ("validation", "test")):
        assert not set(groups[splits[a]]) & set(groups[splits[b]]), f"group leak {a}/{b}"
    assert sum(len(v) for v in splits.values()) == len(y)
    for name, idx in splits.items():
        assert len(np.unique(y[idx])) == len(class_names), f"missing class in {name}"

    # Fit the scaler on TRAINING frames only, then save it.
    scaler = StandardScaler().fit(X[splits["train"]].reshape(-1, X.shape[2]))
    scaler.scale_[scaler.scale_ < 1e-6] = 1.0
    with open(pre_dir / "scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)

    primary["split"] = ""
    for name, idx in splits.items():
        primary.loc[idx, "split"] = name
    primary["group"] = groups
    primary[["label", "label_key", "take", "group", "split", "frames", "zero_fraction", "content_hash"]] \
        .rename_axis("index").to_csv(pre_dir / "split_assignments.csv")
    split_indices = {k: v.tolist() for k, v in splits.items()}
    save_json(pre_dir / "split_indices.json", {
        "strategy": sp["strategy"], "block_size": sp["block_size"], "seed": cfg["seed"],
        "dataset_revision": ds["revision"], "subset": ds["primary_subset"],
        "split_sha256": array_sha256(np.concatenate([splits[s] for s in ("train", "validation", "test")])),
        "indices": split_indices})
    save_json(pre_dir / "class_map.json", {"class_names": class_names, "label_to_id": label_to_id})

    # External cross-device sets: only classes the model knows, never used for training.
    external = {}
    for sub in subsets[1:]:
        df = manifest[(manifest.subset == sub) & (manifest.status == "kept") & manifest.label_key.isin(keys)]
        df = df.sort_values(["label_key", "take"]).reset_index(drop=True)
        if len(df):
            external[sub] = stack(df)
    np.savez_compressed(p["processed_dir"] / "dataset.npz", X=X, y=y, takes=takes,
                        **{f"{s}_X": v[0] for s, v in external.items()},
                        **{f"{s}_y": v[1] for s, v in external.items()})

    # ---------------- split verification evidence
    random_split = dict(zip(("train", "rest"), train_test_split(
        np.arange(len(y)), test_size=0.30, stratify=y, random_state=cfg["seed"])))
    rv, rt = train_test_split(random_split["rest"], test_size=0.5, stratify=y[random_split["rest"]],
                              random_state=cfg["seed"])
    leak = pd.DataFrame([
        {"split": "random stratified (old method)",
         **nearest_neighbour_leakage(X, y, takes, {"train": random_split["train"], "test": rt})},
        {"split": "take-block group (this pipeline)", **nearest_neighbour_leakage(X, y, takes, splits)}])
    leak.to_csv(exp_dir / "split_leakage_check.csv", index=False)

    table = pd.crosstab(primary.label, primary.split)[["train", "validation", "test"]]
    table.to_csv(exp_dir / "split_class_counts.csv")
    fig, ax = plt.subplots(figsize=(10, 4))
    table.sum().plot.bar(ax=ax, rot=0, color=["#4C72B0", "#DD8452", "#55A868"])
    ax.set_title("Clips per split (take-block group split, seed %d)" % cfg["seed"])
    ax.set_ylabel("Clips")
    for i, v in enumerate(table.sum()):
        ax.text(i, v, str(v), ha="center", va="bottom")
    fig.tight_layout(); fig.savefig(exp_dir / "split_distribution.png", dpi=140); plt.close(fig)

    summary = {
        "dataset": ds["hf_repo"], "revision": ds["revision"], "archive": ds["archive"],
        "primary_subset": ds["primary_subset"], "external_subsets": {s: int(len(v[1])) for s, v in external.items()},
        "subsets_not_used": other,
        "clips_read": int(len(manifest)), "clips_kept_primary": int(len(y)),
        "excluded_by_reason": manifest[manifest.status == "excluded"].reason.value_counts().to_dict(),
        "classes": len(class_names), "input_tensor_shape": [ds["sequence_length"], ds["features_per_frame"]],
        "split_strategy": sp["strategy"], "split_counts": {k: int(len(v)) for k, v in splits.items()},
        "groups_per_split": {k: int(len(set(groups[v]))) for k, v in splits.items()},
        "group_overlap_between_splits": 0,
        "leakage_check": leak.to_dict(orient="records"),
        "scaler": "sklearn StandardScaler fitted on training frames only", "seed": cfg["seed"]}
    save_json(exp_dir / "dataset_summary.json", summary)
    print(pd.Series({k: v for k, v in summary.items() if k != "leakage_check"}).to_string())
    print(leak.to_string(index=False))
    return summary


# --------------------------------------------------------------------------- reuse API
def load_splits(cfg: dict) -> dict:
    """Return normalised arrays for every split using the SAVED scaler and indices.

    Lab 4 imports this function, so the custom model sees exactly the same test set.
    """
    p = cfg["paths"]
    data = np.load(p["processed_dir"] / "dataset.npz")
    with open(p["preprocessors_dir"] / "scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    idx = load_json(p["preprocessors_dir"] / "split_indices.json")["indices"]
    class_names = load_json(p["preprocessors_dir"] / "class_map.json")["class_names"]

    def norm(x):
        return scaler.transform(x.reshape(-1, x.shape[-1])).reshape(x.shape).astype(np.float32)

    X, y = data["X"], data["y"]
    out = {s: (norm(X[i]), y[i]) for s, i in ((k, np.asarray(v)) for k, v in idx.items())}
    for key in data.files:
        if key.endswith("_X") and key != "X":
            sub = key[:-2]
            out[f"external_{sub}"] = (norm(data[key]), data[f"{sub}_y"])
    out["class_names"] = class_names
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/config.yaml")
    build(load_config(parser.parse_args().config))


if __name__ == "__main__":
    main()
