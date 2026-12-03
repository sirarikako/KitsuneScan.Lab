@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo No local environment found. Run start.bat first.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -m lab.lifecycle
if errorlevel 1 (
    echo Stop failed. Run the updated start.bat to install dependencies.
    pause
    exit /b 1
)
exit /b 0
