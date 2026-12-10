"""[ASSIGNMENT 3 + 4 · viva check]  In-lab check-off: prove every saved checkpoint (4 baselines, proposed MATS-Net, 5 ablations) reloads cleanly.

Run:  python scripts/verify_saved_weights.py

For each entry in saved_models/weights_manifest.json it
  1. checks the file exists and its SHA-256 matches the manifest,
  2. rebuilds the architecture from src/baselines and loads the state_dict,
  3. counts parameters and compares them with the manifest,
  4. predicts the locked test set and prints accuracy / Macro-F1 next to the
     numbers stored in experiments/lab3_baselines_table.csv.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from src.data_pipeline import load_splits  # noqa: E402
from src.metrics import classification_metrics, count_parameters, load_checkpoint_model, predict_proba  # noqa: E402
from src.utils import file_sha256, get_device, load_config, load_json  # noqa: E402


def main() -> int:
    cfg = load_config()
    device = get_device()
    manifest = load_json(cfg["paths"]["manifest"])
    data = load_splits(cfg)
    X, y = data["test"]
    table_path = cfg["paths"]["experiments_dir"] / "lab3_baselines_table.csv"
    stored = pd.read_csv(table_path).set_index("baseline") if table_path.exists() else None

    print(f"Locked test set: {len(y)} clips, {len(data['class_names'])} classes, device {device}\n")
    ok = True
    for m in manifest["models"]:
        path = cfg["paths"]["baselines_dir"] / m["file"]
        sha_ok = path.exists() and file_sha256(path) == m["sha256"]
        model, ck = load_checkpoint_model(path, device)
        params_ok = count_parameters(model) == m["params"]
        res = classification_metrics(y, predict_proba(model, X, device), len(data["class_names"]))
        match = ""
        if stored is not None and m["baseline_id"] in stored.index:
            ref = stored.loc[m["baseline_id"], "macro_f1"]
            match = "matches table" if abs(ref - res["macro_f1"]) < 1e-3 else f"DIFFERS from table ({ref:.4f})"
            ok &= abs(ref - res["macro_f1"]) < 1e-3
        ok &= sha_ok and params_ok
        print(f"{m['baseline_id']}  {m['model']:20s} {m['file']}\n"
              f"   sha256 {'OK' if sha_ok else 'MISMATCH'} | params {m['params']:,} {'OK' if params_ok else 'MISMATCH'}"
              f" | best val epoch {ck['best_epoch']}\n"
              f"   test accuracy {res['accuracy']:.4f} | macro-F1 {res['macro_f1']:.4f} | {match}\n")
    # Lab 4: proposed model and every ablation checkpoint
    extra = []
    if "proposed" in manifest:
        extra.append(("Proposed", manifest["proposed"], cfg["paths"]["proposed_dir"]))
    for a in manifest.get("ablations", []):
        extra.append(("Ablation", a, cfg["paths"]["ablations_dir"]))
    for kind, m, folder in extra:
        path = folder / m["file"]
        sha_ok = path.exists() and file_sha256(path) == m["sha256"]
        model, ck = load_checkpoint_model(path, device)
        params_ok = count_parameters(model) == m["params"]
        res = classification_metrics(y, predict_proba(model, X, device), len(data["class_names"]))
        ok &= sha_ok and params_ok
        print(f"{kind:9s} {m.get('variant', ''):28s} {m['file']}\n"
              f"   sha256 {'OK' if sha_ok else 'MISMATCH'} | params {m['params']:,} {'OK' if params_ok else 'MISMATCH'}"
              f" | best val epoch {ck['best_epoch']} | test macro-F1 {res['macro_f1']:.4f}\n")
    print("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
