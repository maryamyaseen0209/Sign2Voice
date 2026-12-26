@echo off
title Sign2Voice-PK
cd /d "%~dp0"
set "VENVPY=D:\University work\7th semester\ANN and DL\Sign2Voice\.venv\Scripts\python.exe"
if exist "%VENVPY%" (set "PY=%VENVPY%") else (set "PY=python")
"%PY%" -c "import flask, torch, sklearn, yaml" 2>nul || (
  echo Installing the required packages, this happens only once...
  "%PY%" -m pip install -r requirements.txt
)
if not exist "web\static\vendor\mediapipe\hand_landmarker.task" (
  echo Downloading the hand-tracking model for the webcam, this happens only once...
  "%PY%" web\download_assets.py
)
echo.
echo  Starting the Sign2Voice-PK website...
echo  Chrome will open http://127.0.0.1:5000 in a few seconds.
echo  KEEP THIS WINDOW OPEN while you use the website. Close it to stop the website.
echo.
start "" cmd /c "timeout /t 10 >nul & start http://127.0.0.1:5000"
"%PY%" web\app.py
pause
