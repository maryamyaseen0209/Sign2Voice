@echo off
title Sign2Voice-PK
cd /d "%~dp0"
set "VENVPY=D:\University work\7th semester\ANN and DL\Sign2Voice\.venv\Scripts\python.exe"
if exist "%VENVPY%" (set "PY=%VENVPY%") else (set "PY=python")
"%PY%" -c "import flask, torch, sklearn, yaml" 2>nul || (
  echo Installing the required packages, this happens only once...
  "%PY%" -m pip install -r requirements.txt
)
echo Running the automatic checks (should end with 16 passed)...
"%PY%" -m pytest -q
echo.
"%PY%" scripts\verify_saved_weights.py
pause
