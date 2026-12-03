@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    py -3.11 -m venv .venv
    if errorlevel 1 goto fail
)
if not exist ".venv\requirements.installed.txt" goto install
fc /b requirements.txt ".venv\requirements.installed.txt" >nul
if errorlevel 1 goto install
goto run
:install
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto fail
copy /y requirements.txt ".venv\requirements.installed.txt" >nul
if errorlevel 1 goto fail
:run
".venv\Scripts\python.exe" app.py
if errorlevel 1 goto fail
exit /b 0
:fail
echo Startup failed. Check Python 3.11 and the error above.
pause
exit /b 1
