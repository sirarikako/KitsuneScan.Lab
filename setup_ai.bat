@echo off
setlocal
cd /d "%~dp0"
echo This downloads third-party research code and model weights.
echo Review docs\MODELS.md before continuing.
choice /M "Install and run the local AI smoke test"
if errorlevel 2 exit /b 0
py -3.11 setup_ai.py
if errorlevel 1 (
    echo AI setup failed. Review the error above.
    pause
    exit /b 1
)
pause
