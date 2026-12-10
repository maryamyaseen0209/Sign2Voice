"""[WEB APP]  Run ONCE with internet (e.g. the night before the viva):  python web/download_assets.py

Saves MediaPipe's hand-landmark model next to the bundled browser library, so live webcam
recognition also works without internet. Without this file the page loads the model from
Google's server instead.
"""
import urllib.request
from pathlib import Path

URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
OUT = Path(__file__).resolve().parent / "static" / "vendor" / "mediapipe" / "hand_landmarker.task"

if OUT.exists() and OUT.stat().st_size > 1_000_000:
    print(f"Already downloaded: {OUT}")
else:
    print("Downloading hand_landmarker.task (~7.5 MB) ...")
    urllib.request.urlretrieve(URL, OUT)
    print(f"Saved to {OUT}")
