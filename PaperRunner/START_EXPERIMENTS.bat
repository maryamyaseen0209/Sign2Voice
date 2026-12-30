@echo off
setlocal
cd /d "%~dp0.."
set "PY=python"
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
if exist ".paper_env\Scripts\python.exe" set "PY=.paper_env\Scripts\python.exe"
if not exist "src\ablation_v3.py" (
 echo Please put the whole PaperRunner folder inside Sign2Voice_Final beside run.bat.
 pause
 exit /b 1
)
:menu
echo.
echo Sign2Voice-PK  /  Paper experiments
echo -----------------------------------------------------------
echo     1  Check the dataset and Python packages
echo     2  Train one model first - No_Transformer
echo     3  Run all remaining main experiments
echo     4  Refresh tables and figures
echo     5  Show pending experiments
echo     6  Architecture experiments only
echo     7  Matched baselines only
echo     8  Extra random seeds only
echo     9  Two optional original-policy baselines
echo     S  Set up a new Python environment if packages are missing
echo     0  Exit
echo -----------------------------------------------------------
choice /c 123456789S0 /n /m "Choose a key: "
set "N=%errorlevel%"
if "%N%"=="11" exit /b 0
if "%N%"=="10" goto setup
set "JOB="
if "%N%"=="1" set "JOB=check"
if "%N%"=="2" set "JOB=first"
if "%N%"=="3" set "JOB=all"
if "%N%"=="4" set "JOB=refresh"
if "%N%"=="5" set "JOB=status"
if "%N%"=="6" set "JOB=arch"
if "%N%"=="7" set "JOB=baselines"
if "%N%"=="8" set "JOB=seeds"
if "%N%"=="9" set "JOB=original"
if not defined JOB exit /b 1
"%PY%" -u "PaperRunner\run_experiments.py" %JOB%
if errorlevel 1 echo The command stopped. Read the error above. If packages are missing, select S.
pause
goto menu
:setup
echo This creates .paper_env in the project folder and installs packages from pip.
echo It needs internet access and may take a while.
if exist ".paper_env\Scripts\python.exe" goto install
python -m venv .paper_env
if not errorlevel 1 goto install
py -3 -m venv .paper_env
if errorlevel 1 goto failed
:install
set "PY=.paper_env\Scripts\python.exe"
"%PY%" -m pip install torch numpy pandas matplotlib scikit-learn pyyaml
if errorlevel 1 goto failed
echo Setup finished. Choose 1 to check.
pause
goto menu
:failed
echo Setup failed. Check the message above and confirm Python is installed.
pause
goto menu
