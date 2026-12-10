"""[ASSIGNMENT 4 · demo data]  Copy a few UNSEEN raw clips (original per-frame .npy format) into samples/ for the inference demo.

Run once:  python scripts/make_samples.py
Picks clips from the locked TEST split (laptop) and from the never-trained phone and webcam
recordings. Folder names end in __<true word> so the demo can print the ground truth.
"""
import io
import sys
import zipfile
from pathlib import Path, PurePosixPath

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.utils import load_config  # noqa: E402

# Two extra unseen-device clips where all 4 Lab 3 baselines are wrong and MATS-Net is right
# (found by scoring every phone/webcam clip; 428 such phone clips exist). Used in the web "Compare models" tab.
CONTRAST = [("mobile_data", "airplane", 8), ("webcam_data", "arrival", 2)]


def main():
    cfg = load_config()
    out = ROOT / "samples"
    out.mkdir(exist_ok=True)
    rng = np.random.default_rng(7)
    split = pd.read_csv(cfg["paths"]["preprocessors_dir"] / "split_assignments.csv")
    test = split[split.split == "test"].sample(3, random_state=7)
    manifest = pd.read_csv(cfg["paths"]["experiments_dir"] / "data_manifest.csv")
    with zipfile.ZipFile(cfg["paths"]["raw_dir"] / cfg["dataset"]["archive"]) as zf:
        names = zf.namelist()
        chosen = [("laptop_data", r.label, int(r.take)) for r in test.itertuples()]
        for sub in ("mobile_data", "webcam_data"):
            kept = manifest[(manifest.subset == sub) & (manifest.status == "kept") &
                            manifest.label_key.isin(set(split.label_key))]
            r = kept.iloc[rng.integers(len(kept))]
            chosen.append((sub, r.label, int(r["take"])))
        chosen += CONTRAST
        for sub, label, take in chosen:
            prefix = f"PakistanSignLanguageDatasetV2/{sub}/{label}/{take}/"
            frames = [n for n in names if n.startswith(prefix) and n.endswith(".npy")]
            if not frames:
                prefix = next(n for n in names if f"/{sub}/{label}/{take}/" in n).rsplit("/", 1)[0] + "/"
                frames = [n for n in names if n.startswith(prefix) and n.endswith(".npy")]
            dest = out / f"{sub.replace('_data', '')}_take{take}__{label}"
            dest.mkdir(exist_ok=True)
            for n in frames:
                (dest / PurePosixPath(n).name).write_bytes(zf.read(n))
            print(f"{dest.name}: {len(frames)} frames")


if __name__ == "__main__":
    main()
