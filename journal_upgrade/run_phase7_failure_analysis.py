"""Sign2Voice-PK | Journal Research Upgrade (Phase 7 · Part A) — Multi-Seed Failure Analysis.

Analyzes recurring class-level errors, persistent zero-recall classes (specifically checking
mobile_phone, toothbrush, toothpaste, generator, and all classes with mean recall < 0.5),
confusion matrices, cross-recording performance, and landmark-availability statistics.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SEEDS = [21, 42, 63, 84, 105]
MODELS = ["raw_tcnn", "hgn_tcnn", "raw_transformer", "hgn_transformer", "mats_hgn4", "mats_hgn5"]
FOCUS_CLASSES = ["mobile_phone", "toothbrush", "toothpaste", "generator"]


def main() -> None:
    out_dir = ROOT / "journal_upgrade" / "phase7"
    cm_dir = out_dir / "confusion_matrices"
    cm_dir.mkdir(parents=True, exist_ok=True)

    reg = pd.read_csv(ROOT / "EXPERIMENT_REGISTRY.csv")
    core = reg[reg["tier"] == "core"]
    cmap = json.loads((ROOT / "research_upgrade" / "phase1" / "preprocessors" / "class_map.json").read_text(encoding="utf-8-sig"))
    class_names = cmap["class_names"]
    split_obj = json.loads((ROOT / "research_upgrade" / "phase1" / "preprocessors" / "split_indices.json").read_text(encoding="utf-8-sig"))
    test_idx = np.asarray(split_obj["indices"]["test"], dtype=np.int64)

    with np.load(ROOT / "data" / "processed" / "dataset.npz", allow_pickle=False) as z:
        gt = {
            "laptop_test": z["y"][test_idx],
            "mobile": z["mobile_data_y"],
            "webcam": z["webcam_data_y"],
        }
        # Zero-hand frame fraction directly from raw X tensors
        raw_x = {
            "laptop_test": z["X"][test_idx],
            "mobile": z["mobile_data_X"],
            "webcam": z["webcam_data_X"],
        }

    mf = pd.read_csv(ROOT / "research_upgrade" / "phase1" / "dataset_manifest.csv")
    # Precompute manifest landmark availability per subset & class
    avail_stats = {}
    for sub_key, src_sub, status in [
        ("laptop_test", "laptop_data", "kept_for_testing"),
        ("mobile", "mobile_data", "kept_for_external_evaluation"),
        ("webcam", "webcam_data", "kept_for_external_evaluation"),
    ]:
        s = mf[(mf["source_subset"] == src_sub) & (mf["sample_status"] == status)]
        g = s.groupby("class_label").agg(
            support=("clip_id", "count"),
            mean_frame_count=("frame_count", "mean"),
            mean_hand_det_rate=("hand_detection_rate", "mean"),
            min_hand_det_rate=("hand_detection_rate", "min"),
        )
        avail_stats[sub_key] = g

    # Load all predictions & compute per-class metrics + confusion matrices
    per_class_rows = []
    confusion_rows = []

    for model_key in MODELS:
        for sub_key, pred_arr_key in [("mobile", "mobile_prob"), ("webcam", "webcam_prob"), ("laptop_test", "test_prob")]:
            y_true = gt[sub_key]
            present_labels = np.sort(np.unique(y_true))
            cm_sum = np.zeros((67, 67), dtype=np.int64)
            p_mat, r_mat, f_mat = [], [], []
            sup_arr = None

            for seed in SEEDS:
                row_reg = core[(core["model_key"] == model_key) & (core["seed"] == seed)].iloc[0]
                with np.load(ROOT / str(row_reg["predictions_path"]), allow_pickle=False) as z:
                    y_pred = z[pred_arr_key].argmax(axis=1)
                cm_sum += confusion_matrix(y_true, y_pred, labels=np.arange(67))
                prec, rec, f1, sup = precision_recall_fscore_support(
                    y_true, y_pred, labels=present_labels, zero_division=0
                )
                p_mat.append(prec)
                r_mat.append(rec)
                f_mat.append(f1)
                sup_arr = sup

            # Save summed 5-seed confusion matrix for mobile & webcam
            if sub_key in ("mobile", "webcam") and model_key in ("mats_hgn4", "mats_hgn5", "hgn_tcnn", "raw_tcnn"):
                pd.DataFrame(cm_sum, index=class_names, columns=class_names).to_csv(
                    cm_dir / f"{model_key}_{sub_key}_cm_5seed_sum.csv"
                )

            p_mat, r_mat, f_mat = np.asarray(p_mat), np.asarray(r_mat), np.asarray(f_mat)
            for j, cid in enumerate(present_labels):
                cname = class_names[int(cid)]
                n_zero_rec = int(np.sum(r_mat[:, j] == 0.0))
                ast = avail_stats[sub_key].loc[cname] if cname in avail_stats[sub_key].index else None
                per_class_rows.append({
                    "model_key": model_key,
                    "subset": sub_key,
                    "class_id": int(cid),
                    "class_name": cname,
                    "support": int(sup_arr[j]),
                    "mean_precision": round(float(p_mat[:, j].mean()), 4),
                    "mean_recall": round(float(r_mat[:, j].mean()), 4),
                    "sd_recall": round(float(r_mat[:, j].std(ddof=1)), 4),
                    "mean_f1": round(float(f_mat[:, j].mean()), 4),
                    "sd_f1": round(float(f_mat[:, j].std(ddof=1)), 4),
                    "zero_recall_seeds": n_zero_rec,
                    "mean_frame_count": round(float(ast["mean_frame_count"]), 1) if ast is not None else None,
                    "mean_hand_det_rate": round(float(ast["mean_hand_det_rate"]), 4) if ast is not None else None,
                })

            # Top 15 recurring misclassifications (off-diagonal)
            if sub_key == "mobile":
                cm_off = cm_sum.copy()
                np.fill_diagonal(cm_off, 0)
                flat_idx = np.argsort(cm_off.ravel())[::-1][:15]
                for fi in flat_idx:
                    ti, pi = divmod(int(fi), 67)
                    cnt = int(cm_off[ti, pi])
                    if cnt == 0:
                        continue
                    confusion_rows.append({
                        "model_key": model_key,
                        "subset": sub_key,
                        "true_class": class_names[ti],
                        "pred_class": class_names[pi],
                        "count_5seed_sum": cnt,
                        "mean_count_per_seed": round(cnt / 5.0, 1),
                    })

    pc_df = pd.DataFrame(per_class_rows)
    pc_df.to_csv(out_dir / "per_class_5seed_all_models.csv", index=False)
    cf_df = pd.DataFrame(confusion_rows)
    cf_df.to_csv(out_dir / "top_confusions_mobile_5seed.csv", index=False)

    # Persistent failure classes summary (focus classes + any class with mats_hgn5 or mats_hgn4 mean recall < 0.50 or zero_recall_seeds >= 2)
    mob_pc = pc_df[pc_df["subset"] == "mobile"]
    flagged = set(FOCUS_CLASSES)
    flagged.update(
        mob_pc[(mob_pc["model_key"].isin(["mats_hgn4", "mats_hgn5"])) & ((mob_pc["mean_recall"] < 0.50) | (mob_pc["zero_recall_seeds"] >= 2))]["class_name"].tolist()
    )
    fail_rows = []
    for cname in sorted(flagged):
        for mk in ["raw_tcnn", "hgn_tcnn", "raw_transformer", "hgn_transformer", "mats_hgn4", "mats_hgn5"]:
            r_mob = pc_df[(pc_df["model_key"] == mk) & (pc_df["subset"] == "mobile") & (pc_df["class_name"] == cname)]
            r_web = pc_df[(pc_df["model_key"] == mk) & (pc_df["subset"] == "webcam") & (pc_df["class_name"] == cname)]
            r_lap = pc_df[(pc_df["model_key"] == mk) & (pc_df["subset"] == "laptop_test") & (pc_df["class_name"] == cname)]
            if r_mob.empty:
                continue
            rm = r_mob.iloc[0]
            # Top confused-with class on mobile
            c_sub = cf_df[(cf_df["model_key"] == mk) & (cf_df["true_class"] == cname)]
            top_conf = f"{c_sub.iloc[0]['pred_class']} ({c_sub.iloc[0]['count_5seed_sum']}/5s)" if not c_sub.empty else ""
            fail_rows.append({
                "class_name": cname,
                "is_prompt_focus_class": cname in FOCUS_CLASSES,
                "model_key": mk,
                "mobile_support": int(rm["support"]),
                "mobile_mean_prec": rm["mean_precision"],
                "mobile_mean_recall": rm["mean_recall"],
                "mobile_mean_f1": rm["mean_f1"],
                "mobile_zero_recall_seeds": int(rm["zero_recall_seeds"]),
                "webcam_mean_f1": float(r_web.iloc[0]["mean_f1"]) if not r_web.empty else None,
                "laptop_test_mean_f1": float(r_lap.iloc[0]["mean_f1"]) if not r_lap.empty else None,
                "mobile_mean_hand_det_rate": rm["mean_hand_det_rate"],
                "mobile_mean_frame_count": rm["mean_frame_count"],
                "top_mobile_confusion": top_conf,
            })
    fail_df = pd.DataFrame(fail_rows)
    out_fail = ROOT / "PERSISTENT_FAILURE_CLASSES.csv"
    fail_df.to_csv(out_fail, index=False)
    print(f"Wrote {out_fail} ({len(fail_df)} rows, {len(flagged)} flagged classes: {sorted(flagged)})")

    print("\n=== PROMPT FOCUS CLASSES (Mobile-67, MATS-Net HGN-5 & HGN-4) ===")
    f_show = fail_df[(fail_df["is_prompt_focus_class"]) & (fail_df["model_key"].isin(["mats_hgn4", "mats_hgn5", "hgn_tcnn"]))]
    print(f_show[["class_name", "model_key", "mobile_support", "mobile_mean_recall", "mobile_mean_f1", "mobile_zero_recall_seeds", "webcam_mean_f1", "mobile_mean_hand_det_rate", "top_mobile_confusion"]].to_string(index=False))

    # Zero-hand frame fraction on mobile overall vs focus classes
    mob_x = raw_x["mobile"]
    zero_frames_per_clip = (np.abs(mob_x).sum(axis=-1) == 0).mean(axis=1)
    print(f"\nOverall Mobile zero-hand frame fraction: {zero_frames_per_clip.mean():.4f}")
    for cname in FOCUS_CLASSES:
        cid = class_names.index(cname)
        mask = gt["mobile"] == cid
        print(f"  {cname:<14}: support={mask.sum():2d}, zero_hand_frame_frac={zero_frames_per_clip[mask].mean():.4f}")


if __name__ == "__main__":
    main()
