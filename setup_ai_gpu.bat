@echo off
setlocal
cd /d "%~dp0"
echo Installs a separate PaddlePaddle GPU environment and runs a real CUDA model test.
echo Review docs\MODELS.md. Existing CPU environment is not changed.
choice /M "Install and validate GPU inference"
if errorlevel 2 exit /b 0
py -3.11 setup_ai.py --gpu
if errorlevel 1 (
    echo GPU setup failed. CPU inference remains available.
    pause
    exit /b 1
)
pause
