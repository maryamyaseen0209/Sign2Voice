"""[ASSIGNMENT 4 · Task 4 — also used by the web app]  Standalone inference engine for Sign2Voice-PK (Lab 4, Task 4 / Week 3 web integration).

Loads ONLY saved artefacts:
    saved_models/proposed/best_model.pt        trained MATS-Net weights
    saved_models/preprocessors/scaler.pkl      training-only StandardScaler
    saved_models/preprocessors/class_map.json  id -> word
There is no training code and no dataset loading here.

Usage
    python src/inference.py                                   # runs every unseen sample in samples/
    python src/inference.py --input samples/mobile_dance_7    # one clip (folder of per-frame .npy files)
    python src/inference.py --input clip.npy --explain-out explanation.png

In Python
    from src.inference import ModelPredictor
    result = ModelPredictor().predict(raw_input)   # raw_input: [T,126] / [T,2,21,3] array, .npy file or frame folder
    -> {"prediction", "confidence", "top5", "latency_ms", "explanation"}
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.proposed_model import build_proposed  # noqa: E402  (model definition only)

LANDMARKS = ["wrist", "thumb_cmc", "thumb_mcp", "thumb_ip", "thumb_tip", "index_mcp", "index_pip", "index_dip",
             "index_tip", "middle_mcp", "middle_pip", "middle_dip", "middle_tip", "ring_mcp", "ring_pip", "ring_dip",
             "ring_tip", "pinky_mcp", "pinky_pip", "pinky_dip", "pinky_tip"]
HAND_EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12),
              (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]


def resample(x: np.ndarray, length: int) -> np.ndarray:
    if len(x) == length:
        return x.astype(np.float32)
    old_t, new_t = np.linspace(0, 1, len(x)), np.linspace(0, 1, length)
    return np.stack([np.interp(new_t, old_t, x[:, j]) for j in range(x.shape[1])], axis=1).astype(np.float32)


def load_raw(raw_input) -> np.ndarray:
    """Accept an array, a .npy file, or a folder of per-frame .npy files (0.npy, 1.npy, ...)."""
    if isinstance(raw_input, (str, Path)):
        p = Path(raw_input)
        if p.is_dir():
            frames = sorted(p.glob("*.npy"), key=lambda f: int(f.stem))
            if not frames:
                raise ValueError(f"No .npy frames in {p}")
            raw_input = np.stack([np.load(f, allow_pickle=False).reshape(-1) for f in frames])
        elif p.suffix == ".npy":
            raw_input = np.load(p, allow_pickle=False)
        else:
            raise ValueError("raw_input must be an array, a .npy file or a folder of per-frame .npy files")
    x = np.asarray(raw_input, dtype=np.float32)
    if x.ndim == 4:                                         # [T, 2, 21, 3]
        x = x.reshape(len(x), -1)
    if x.ndim != 2 or x.shape[1] != 126:
        raise ValueError(f"Expected [frames, 126] landmarks, got {x.shape}")
    if not np.isfinite(x).all():
        raise ValueError("Input contains NaN or infinite values")
    if len(x) < 2 or not x.any():
        raise ValueError("Clip is too short or has no detected hands")
    return x


class ModelPredictor:
    def __init__(self, weights: str | Path = ROOT / "saved_models/proposed/best_model.pt",
                 preprocessors: str | Path = ROOT / "saved_models/preprocessors", device: str | None = None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        pre = Path(preprocessors)
        with open(pre / "scaler.pkl", "rb") as f:
            scaler = pickle.load(f)
        self.mean = scaler.mean_.astype(np.float32)
        self.scale = scaler.scale_.astype(np.float32)
        self.class_names = json.loads((pre / "class_map.json").read_text(encoding="utf-8"))["class_names"]
        ck = torch.load(weights, map_location=self.device, weights_only=False)
        self.sequence_length = ck["sequence_length"]
        self.model = build_proposed(ck["num_classes"], self.mean, self.scale, input_dim=ck["input_dim"],
                                    sequence_length=ck["sequence_length"], **ck["hparams"]).to(self.device)
        ck["state_dict"].setdefault("temperature", torch.ones(1))
        self.model.load_state_dict(ck["state_dict"])
        self.model.eval()
        assert len(self.class_names) == ck["num_classes"], "class_map.json does not match the weights"

    # ------------------------------------------------------------------ public API
    def predict(self, raw_input, explain: bool = True, explain_out: str | Path | None = None) -> dict:
        t0 = time.perf_counter()
        raw = resample(load_raw(raw_input), self.sequence_length)          # [60, 126]
        x = torch.from_numpy(((raw - self.mean) / self.scale)[None]).to(self.device)
        with torch.inference_mode():
            t1 = time.perf_counter()
            logits, attn = self.model(x, return_attention=True)
            model_ms = (time.perf_counter() - t1) * 1000
        prob = logits.softmax(1)[0].cpu().numpy()
        latency = (time.perf_counter() - t0) * 1000
        top = prob.argsort()[::-1][:5]
        result = {"prediction": self.class_names[top[0]], "confidence": float(prob[top[0]]),
                  "top5": [{"word": self.class_names[i], "probability": round(float(prob[i]), 4)} for i in top],
                  "latency_ms": round(latency, 3), "model_latency_ms": round(model_ms, 3)}
        if explain:
            result["explanation"] = self.explain(raw, int(top[0]), attn[0].cpu().numpy(), prob, explain_out)
        return result

    # ------------------------------------------------------------------ explainability
    def landmark_importance(self, raw: np.ndarray, target: int) -> np.ndarray:
        """Occlusion test: freeze one landmark at a time (a finger point is held at its average position
        relative to the wrist; the wrist's own path is held at its average position) and measure the drop
        in the predicted word's probability. Returns [2, 21] importance = probability drop (>= 0)."""
        T = len(raw)
        hands = raw.reshape(T, 2, 21, 3)
        present = np.abs(hands).sum(axis=(2, 3)) > 1e-4
        variants = [hands.copy()]
        for h in range(2):
            m = present[:, h]
            for k in range(21):
                v = hands.copy()
                if m.any():
                    if k == 0:
                        shift = hands[m, h, 0].mean(0) - hands[:, h, 0]          # wrist path frozen
                        v[:, h] = hands[:, h] + shift[:, None, :]
                    else:
                        rel = (hands[m, h, k] - hands[m, h, 0]).mean(0)          # finger articulation frozen
                        v[:, h, k] = hands[:, h, 0] + rel
                v[~present] = 0.0
                variants.append(v)
        batch = np.stack(variants).reshape(len(variants), T, 126)
        x = torch.from_numpy(((batch - self.mean) / self.scale).astype(np.float32)).to(self.device)
        with torch.inference_mode():
            p = self.model(x).softmax(1)[:, target].cpu().numpy()
        drop = np.clip(p[0] - p[1:], 0, None).reshape(2, 21)
        drop[~present.any(0)] = 0.0
        return drop

    def explain(self, raw, target, attention, prob, out_path=None) -> dict:
        drop = self.landmark_importance(raw, target)                        # [2, 21]
        lm = drop / (drop.max() + 1e-12)
        order = np.dstack(np.unravel_index(np.argsort(lm.ravel())[::-1], lm.shape))[0][:5]
        key_frames = np.argsort(attention)[::-1][:5]
        present = np.abs(raw.reshape(-1, 2, 63)).sum(-1) > 1e-4
        exp = {"method": "temporal attention-pooling weights (frames) + landmark occlusion (keypoints)",
               "key_frames": [int(f) for f in sorted(key_frames)],
               "frame_attention": [round(float(a), 4) for a in attention],
               "top_landmarks": [{"hand": f"hand_{h + 1}", "landmark": LANDMARKS[k], "importance": round(float(lm[h, k]), 3),
                                  "probability_drop": round(float(drop[h, k]), 4)}
                                 for h, k in order],
               "hands_detected_fraction": [round(float(v), 3) for v in present.mean(0)]}
        if out_path:
            self.plot_explanation(raw, attention, drop, prob, out_path)
            exp["figure"] = str(out_path)
        return exp

    def plot_explanation(self, raw, attention, importance, prob, out_path, title: str | None = None):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        T = len(raw)
        hands = raw.reshape(T, 2, 21, 3)
        present = np.abs(hands).sum(axis=(2, 3)) > 1e-4
        peak = int(np.argmax(attention))
        motion = np.r_[0, np.abs(np.diff(raw, axis=0)).sum(1)]
        fig = plt.figure(figsize=(13, 3.9))
        ax1 = fig.add_subplot(1, 3, 1)
        ax1.plot(attention, color="#C44E52", label="attention weight")
        ax1.fill_between(range(T), attention, alpha=0.2, color="#C44E52")
        ax1b = ax1.twinx(); ax1b.plot(motion, color="grey", lw=0.8, alpha=0.7)
        ax1.plot([], [], color="grey", lw=0.8, label="hand motion (grey)")
        ax1b.set_yticks([])
        ax1.axvline(peak, ls="--", color="black", lw=0.8)
        ax1.set(title="Which frames the model used", xlabel="frame", ylabel="attention")
        ax1.legend(loc="upper left", fontsize=7)

        ax2 = fig.add_subplot(1, 3, 2)
        imp = importance / (importance.max() + 1e-12)                      # [2, 21]
        for h, colour in ((0, "#4C72B0"), (1, "#55A868")):
            if not present[peak, h]:
                continue
            p = hands[peak, h]
            for a, b in HAND_EDGES:
                ax2.plot(p[[a, b], 0], p[[a, b], 1], color=colour, lw=1.2, alpha=0.7)
            sc = ax2.scatter(p[:, 0], p[:, 1], c=imp[h], cmap="inferno_r", vmin=0, vmax=1, s=18 + 120 * imp[h],
                             edgecolors="black", linewidths=0.3, zorder=3)
        if present[peak].any():
            fig.colorbar(sc, ax=ax2, fraction=0.046, label="importance (occlusion)")
        ax2.invert_yaxis(); ax2.set_aspect("equal"); ax2.set_xticks([]); ax2.set_yticks([])
        ax2.set_title(f"Keypoint importance (frame {peak})")

        ax3 = fig.add_subplot(1, 3, 3)
        top = prob.argsort()[::-1][:5]
        ax3.barh([self.class_names[i] for i in top][::-1], prob[top][::-1], color="#4C72B0")
        ax3.set_xlim(0, 1); ax3.set_title("Top-5 predictions"); ax3.set_xlabel("probability")
        if title:
            fig.suptitle(title, fontsize=10)
        fig.tight_layout()
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=130); plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Sign2Voice-PK inference with saved MATS-Net weights only")
    parser.add_argument("--input", help="frame folder or .npy clip (default: every sample in samples/)")
    parser.add_argument("--explain-out", help="PNG path for the explanation figure (single input)")
    args = parser.parse_args()
    predictor = ModelPredictor()
    inputs = [Path(args.input)] if args.input else sorted(
        p for p in (ROOT / "samples").iterdir()
        if (p.is_dir() and any(p.glob("*.npy"))) or p.suffix == ".npy")
    for path in inputs:
        out = args.explain_out or (ROOT / "samples" / "explanations" / f"{path.stem}.png")
        res = predictor.predict(path, explain_out=out)
        ex = res["explanation"]
        truth = path.stem.split("__")[1] if "__" in path.stem else "?"
        print(f"\n{path.name}  (true word: {truth})")
        print(f"  prediction : {res['prediction']}   confidence {res['confidence']:.3f}")
        print(f"  top-5      : " + ", ".join(f"{t['word']} {t['probability']:.3f}" for t in res["top5"]))
        print(f"  latency    : {res['latency_ms']:.2f} ms total ({res['model_latency_ms']:.2f} ms model)")
        print(f"  key frames : {ex['key_frames']}")
        print(f"  top points : " + ", ".join(f"{d['hand']}/{d['landmark']} (-{d['probability_drop']:.2f})"
                                          for d in ex["top_landmarks"][:3]))
        print(f"  figure     : {ex['figure']}")


if __name__ == "__main__":
    main()
