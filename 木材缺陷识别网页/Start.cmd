@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set "PYTHONUTF8=1"
set "PYTHONNOUSERSITE=1"
set "PY=.venv\Scripts\python.exe"
if exist "%PY%" goto check
if exist "..\scripts\train_enhanced.py" if exist "..\.venv\Scripts\python.exe" (
    "..\.venv\Scripts\python.exe" -c "import importlib.util as u, sys; sys.exit(not all(u.find_spec(m) for m in ('paddle','PIL','numpy','onnxruntime')))"
    if not errorlevel 1 (
        set "PY=..\.venv\Scripts\python.exe"
        goto launch
    )
)
echo Creating the local Python environment...
py -3.13 -m venv .venv
if errorlevel 1 (
    python -c "import sys; sys.exit(sys.version_info[:2] not in [(3,11),(3,12),(3,13)])" || goto missing
    python -m venv .venv || goto failed
)
:check
"%PY%" -c "import importlib.util as u, sys; sys.exit(not all(u.find_spec(m) for m in ('paddle','PIL','numpy')))"
if errorlevel 1 (
    echo Installing dependencies. Internet access is needed for this step.
    "%PY%" -m pip install --no-cache-dir -r requirements.txt || goto failed
)
if not exist "models\enhanced\config.json" goto launch
"%PY%" -c "import onnxruntime" 2>nul
if errorlevel 1 (
    echo Installing ONNX Runtime for the enhanced model...
    "%PY%" -m pip install --no-cache-dir "onnxruntime>=1.20,<2" || echo Falling back to ResNet18.
)
:launch
"%PY%" -B scripts\demo_web.py --open
if errorlevel 1 goto failed
exit /b 0
:missing
echo Please install Python 3.13 x64 and run Start.cmd again.
pause
exit /b 1
:failed
echo Startup failed. See the message above and the guide in this folder.
pause
exit /b 1
