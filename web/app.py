"""[WEB APP · Week 3]  Sign2Voice-PK web application (Flask).

Run from the project folder:
    python web/app.py                 -> open http://127.0.0.1:5000  (landing page; the app is at /app)

What it connects to
  Assignment 4  src/inference.py ModelPredictor (MATS-Net, saved weights + preprocessors only)
  Assignment 3  saved_models/baselines/*.pt loaded with src/metrics.load_checkpoint_model (no training)
  Results       experiments/ (CSV / PNG / MD produced by the Lab 3 and Lab 4 scripts)

No training code runs here. The browser extracts hand landmarks with MediaPipe (same 2 x 21 x 3
layout as the dataset) and sends them to /api/predict.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from flask import Flask, abort, jsonify, render_template, request, send_from_directory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.inference import ModelPredictor, load_raw, resample  # noqa: E402  [Assignment 4]
from src.metrics import load_checkpoint_model  # noqa: E402  [Assignment 3 module, loading only]

EXP = ROOT / "experiments"
SAMPLES = ROOT / "samples"
WEB = Path(__file__).resolve().parent
app = Flask(__name__, root_path=str(WEB), template_folder=str(WEB / "templates"), static_folder=str(WEB / "static"))
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024

# ------------------------------------------------------------------ models (loaded once)
predictor = ModelPredictor()                                   # MATS-Net + scaler + class map
MANIFEST = json.loads((ROOT / "saved_models/weights_manifest.json").read_text(encoding="utf-8"))
BASELINES = []
for m in MANIFEST["models"]:
    model, _ = load_checkpoint_model(ROOT / "saved_models/baselines" / m["file"], predictor.device)
    BASELINES.append({"name": m["model"], "id": m["baseline_id"], "model": model.eval()})
CLASSES = predictor.class_names

# warm-up: the very first PyTorch call is slow (memory allocation, kernel selection), so run each model once now
_warm = torch.zeros(1, 60, 126, device=predictor.device)
with torch.inference_mode():
    for _m in [predictor.model] + [b["model"] for b in BASELINES]:
        _m(_warm)
_first = next((d for d in sorted((ROOT / "samples").iterdir()) if d.is_dir() and any(d.glob("*.npy"))), None)
if _first is not None:
    with tempfile.TemporaryDirectory() as _tmp:
        predictor.predict(_first, explain=True, explain_out=Path(_tmp) / "warm.png")


def _standardise(raw60: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(((raw60 - predictor.mean) / predictor.scale)[None].astype(np.float32)).to(predictor.device)


def _swap_hands(raw: np.ndarray) -> np.ndarray:
    return raw.reshape(len(raw), 2, 63)[:, ::-1].reshape(len(raw), 126).copy()


def _parse_clip():
    """Landmarks from JSON {"landmarks": [[126 floats], ...]} or {"sample": name}, or an uploaded .npy file."""
    if "file" in request.files:
        f = request.files["file"]
        if not f.filename.lower().endswith(".npy"):
            abort(400, "Upload a .npy file of shape [frames, 126]")
        return load_raw(np.load(io.BytesIO(f.read()), allow_pickle=False)), f.filename, {}
    body = request.get_json(silent=True) or {}
    if body.get("sample"):
        path = (SAMPLES / body["sample"]).resolve()
        if SAMPLES.resolve() not in path.parents or not path.is_dir():
            abort(404, "Unknown sample")
        return load_raw(path), body["sample"], body
    if body.get("landmarks") is None:
        abort(400, "Send landmarks, a sample name or a .npy file")
    return load_raw(np.asarray(body["landmarks"], dtype=np.float32)), "live recording", body


def _choose_hand_order(raw: np.ndarray, mode: str):
    """Browser and dataset can disagree on which hand is 'left'. 'auto' tries both orders and keeps
    the more confident one (test-time handedness correction)."""
    if mode == "swap":
        return _swap_hands(raw), "swapped"
    if mode == "as_is":
        return raw, "as recorded"
    best = None
    for name, r in (("as recorded", raw), ("swapped", _swap_hands(raw))):
        with torch.inference_mode():
            p = predictor.model(_standardise(resample(r, 60))).softmax(1).max().item()
        if best is None or p > best[0]:
            best = (p, name, r)
    return best[2], best[1]


# ------------------------------------------------------------------ pages and API
@app.get("/")
def landing():
    """Landing page with the hand-pose trail (for presenting the project)."""
    return render_template("landing.html")


@app.get("/app")
def index():
    """The working app: live recognition, model comparison, Assignment 3/4 results, project map."""
    return render_template("index.html")


@app.get("/api/info")
def info():
    samples = []
    for d in sorted(SAMPLES.iterdir()):
        if d.is_dir() and any(d.glob("*.npy")):
            source, word = d.name.split("__")
            samples.append({"name": d.name, "word": word, "source": source.split("_")[0]})
    p = MANIFEST["proposed"]
    return jsonify({"classes": CLASSES, "samples": samples, "device": str(predictor.device),
                    "proposed": {k: p[k] for k in ("model", "params", "best_val_epoch", "best_val_macro_f1", "temperature")},
                    "baselines": [{"id": b["id"], "name": b["name"]} for b in BASELINES]})


@app.get("/api/sample/<name>")
def sample(name):
    path = (SAMPLES / name).resolve()
    if SAMPLES.resolve() not in path.parents or not path.is_dir():
        abort(404)
    return jsonify({"name": name, "landmarks": np.round(load_raw(path), 5).tolist()})


@app.post("/api/predict")
def predict():
    raw, label, body = _parse_clip()
    mode = request.form.get("hand_mode") or body.get("hand_mode", "auto")
    raw, order = _choose_hand_order(raw, mode) if label == "live recording" or mode != "auto" else (raw, "as recorded")
    with tempfile.TemporaryDirectory() as tmp:
        png = Path(tmp) / "explanation.png"
        res = predictor.predict(raw, explain=True, explain_out=png)
        res["explanation"]["figure_png"] = base64.b64encode(png.read_bytes()).decode()
    res["explanation"].pop("figure", None)
    res.update({"source": label, "hand_order": order, "frames_received": int(len(raw)), "model": "MATS-Net"})
    return jsonify(res)


@app.post("/api/compare")
def compare():
    """Same clip through the 4 Lab 3 baselines and Lab 4 MATS-Net."""
    raw, label, body = _parse_clip()
    if label == "live recording":
        raw, _ = _choose_hand_order(raw, body.get("hand_mode", "auto"))
    x = _standardise(resample(raw, 60))
    rows = []
    for name, assignment, model in [(b["name"], 3, b["model"]) for b in BASELINES] + [("MATS-Net", 4, predictor.model)]:
        with torch.inference_mode():
            model(x)                                   # warm-up
            t0 = time.perf_counter()
            prob = model(x).softmax(1)[0].cpu().numpy()
            ms = (time.perf_counter() - t0) * 1000
        top = prob.argsort()[::-1][:3]
        rows.append({"model": name, "assignment": assignment, "prediction": CLASSES[top[0]],
                     "confidence": float(prob[top[0]]), "latency_ms": round(ms, 3),
                     "top3": [{"word": CLASSES[i], "probability": round(float(prob[i]), 4)} for i in top]})
    return jsonify({"source": label, "results": rows})


@app.get("/api/results")
def results():
    def csv(name):
        p = EXP / name
        return json.loads(pd.read_csv(p).to_json(orient="records")) if p.exists() else []

    def text(name):
        p = EXP / name
        return p.read_text(encoding="utf-8") if p.exists() else ""

    return jsonify({
        "dataset": json.loads(text("dataset_summary.json") or "{}"),
        "leakage": csv("split_leakage_check.csv"),
        "lab3_table": csv("lab3_baselines_table.csv"),
        "lab3_external": csv("external_device_table.csv"),
        "lab3_gap_analysis": text("gap_analysis.md"),
        "lab4_master": csv("lab4_master_comparison.csv"),
        "lab4_ablation": csv("lab4_ablation_table.csv"),
        "lab4_failures": csv("lab4_failure_audit.csv"),
        "manifest": MANIFEST,
    })


@app.get("/experiments/<path:name>")
def experiment_file(name):
    if not name.lower().endswith((".png", ".csv", ".md", ".json")):
        abort(404)
    return send_from_directory(EXP, name)


@app.errorhandler(400)
@app.errorhandler(404)
@app.errorhandler(413)
def json_error(err):
    return jsonify({"error": getattr(err, "description", str(err))}), err.code


@app.errorhandler(ValueError)
def bad_clip(err):
    return jsonify({"error": str(err)}), 400


def main():
    parser = argparse.ArgumentParser(description="Sign2Voice-PK web app")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5000)
    args = parser.parse_args()
    print(f"Sign2Voice-PK web app: http://{args.host}:{args.port}  (MATS-Net + {len(BASELINES)} baselines loaded)")
    app.run(host=args.host, port=args.port, debug=False, threaded=True)


if __name__ == "__main__":
    main()
