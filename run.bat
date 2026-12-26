@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"

REM Activate local virtual environment if present
if exist ".venv\Scripts\activate.bat" (
    call ".venv\Scripts\activate.bat"
)

if not "%~1"=="" (
    set "CHOICE=%~1"
    set "INTERACTIVE=0"
    goto :dispatch
)

set "INTERACTIVE=1"
:menu
echo ============================================================
echo   Sign2Voice-PK Launcher (v2.0 Baseline + v3.0 Research)
echo ============================================================
echo   [1] Launch Sign2Voice-PK Web App (http://127.0.0.1:5000)
echo   [2] Verify All 10 Saved v2.0 Checkpoints
echo   [3] Run All Automated Tests (pytest)
echo   [4] Phase 1: Run v3 Dataset Integrity ^& Split Pipeline
echo   [5] Phase 3: Run Full HGN ^& Architectural Ablation Suite
echo   [6] Phase 4: Run Fair ^& Adapted Modern Baselines
echo   [7] Phase 5: Run Multi-Seed (21..105) ^& Statistical Eval
echo   [8] Phase 6: Run Controlled Latency ^& Calibration Benchmark
echo   [9] Phase 7: Rebuild All 12 Tables ^& 10 Figures
echo   [0] Exit
echo ============================================================
set /p "CHOICE=Select an option [0-9]: "

:dispatch
if /i "%CHOICE%"=="1" goto :opt_web
if /i "%CHOICE%"=="web" goto :opt_web
if /i "%CHOICE%"=="2" goto :opt_verify
if /i "%CHOICE%"=="verify" goto :opt_verify
if /i "%CHOICE%"=="3" goto :opt_test
if /i "%CHOICE%"=="test" goto :opt_test
if /i "%CHOICE%"=="4" goto :opt_phase1
if /i "%CHOICE%"=="phase1" goto :opt_phase1
if /i "%CHOICE%"=="5" goto :opt_phase3
if /i "%CHOICE%"=="phase3" goto :opt_phase3
if /i "%CHOICE%"=="6" goto :opt_phase4
if /i "%CHOICE%"=="phase4" goto :opt_phase4
if /i "%CHOICE%"=="7" goto :opt_phase5
if /i "%CHOICE%"=="phase5" goto :opt_phase5
if /i "%CHOICE%"=="8" goto :opt_phase6
if /i "%CHOICE%"=="phase6" goto :opt_phase6
if /i "%CHOICE%"=="9" goto :opt_phase7
if /i "%CHOICE%"=="phase7" goto :opt_phase7
if /i "%CHOICE%"=="0" goto :eof

echo Invalid choice: %CHOICE%
if "%INTERACTIVE%"=="1" goto :menu
exit /b 1

:opt_web
echo Starting Sign2Voice-PK Web App...
python web/app.py
goto :done

:opt_verify
python scripts/verify_saved_weights.py
goto :done

:opt_test
python -m pytest -q
goto :done

:opt_phase1
python -m src.data_pipeline_v3
goto :done

:opt_phase3
python -m src.ablation_v3 --suite all --skip-existing
goto :done

:opt_phase4
python -m src.compare_baselines_v3
goto :done

:opt_phase5
python -m src.multiseed_cv_v3
if errorlevel 1 goto :done
python -m src.eval_phase5_v3 --n-boot 10000
goto :done

:opt_phase6
python -m src.benchmark_phase6_v3 --warmup 100 --repeats 1000
goto :done

:opt_phase7
python -m src.build_phase7_artifacts
goto :done

:done
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" echo Command exited with error code %RC%.
if "%INTERACTIVE%"=="1" pause
exit /b %RC%
