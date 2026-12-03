@echo off
setlocal
cd /d "%~dp0"
echo Downloads the second research model. Review docs\MODELS.md.
echo Existing environments and STRAIDR validation are preserved.
choice /C GCQ /M "Validate STRnet2 on GPU (G), CPU (C), or quit (Q)"
if errorlevel 3 exit /b 0
if errorlevel 2 (
    py -3.11 setup_ai.py --model strnet2 --reuse-env
) else (
    py -3.11 setup_ai.py --model strnet2 --gpu --reuse-env
)
if errorlevel 1 (
    echo STRnet2 setup failed. Existing STRAIDR remains available.
    pause
    exit /b 1
)
pause
