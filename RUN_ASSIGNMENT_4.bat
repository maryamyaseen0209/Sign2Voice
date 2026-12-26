@echo off
title Sign2Voice-PK
cd /d "%~dp0"
set "VENVPY=D:\University work\7th semester\ANN and DL\Sign2Voice\.venv\Scripts\python.exe"
if exist "%VENVPY%" (set "PY=%VENVPY%") else (set "PY=python")
"%PY%" -c "import flask, torch, sklearn, yaml" 2>nul || (
  echo Installing the required packages, this happens only once...
  "%PY%" -m pip install -r requirements.txt
)
echo ===== Assignment 4: master comparison (4 baselines vs MATS-Net) + failure audit =====
"%PY%" -m src.compare_models
echo.
echo ===== Assignment 4: ablation study (re-scores saved weights, no training) =====
"%PY%" -m src.ablation_study --skip-training
echo.
echo ===== Assignment 4: live inference on unseen raw clips =====
"%PY%" src\inference.py
pause
