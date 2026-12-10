"""[SHARED · Assignments 3 and 4]  Shared helpers: config loading, seeding, hashing and JSON writing."""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_config(path: str | Path = "configs/config.yaml") -> dict:
    """Read the YAML config and turn every entry under ``paths`` into an absolute Path."""
    path = Path(path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    cfg["paths"] = {k: PROJECT_ROOT / v for k, v in cfg["paths"].items()}
    cfg["paths"].update({k: PROJECT_ROOT / v for k, v in cfg.pop("paths_lab4", {}).items()})
    return cfg


def set_seed(seed: int) -> None:
    """Make Python, NumPy and PyTorch deterministic for a given seed."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def save_json(path: str | Path, data) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def load_json(path: str | Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def array_sha256(x: np.ndarray) -> str:
    return hashlib.sha256(str(x.shape).encode() + np.ascontiguousarray(x).tobytes()).hexdigest()


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def rel(path: Path) -> str:
    """Path relative to the project root, with forward slashes (portable in JSON)."""
    return Path(path).resolve().relative_to(PROJECT_ROOT).as_posix()


def resample(x: np.ndarray, length: int) -> np.ndarray:
    """Linear interpolation along time to a fixed number of frames (shared by training and inference)."""
    x = np.asarray(x, dtype=np.float32)
    if len(x) == length:
        return x.copy()
    old_t, new_t = np.linspace(0, 1, len(x)), np.linspace(0, 1, length)
    return np.stack([np.interp(new_t, old_t, x[:, j]) for j in range(x.shape[1])], axis=1).astype(np.float32)
