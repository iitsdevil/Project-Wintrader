@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set "PYTHONPATH=%CD%\src"
set "PYTHON=%CD%\.venv\Scripts\python.exe"
if not exist "%PYTHON%" set "PYTHON=%USERPROFILE%\Desktop\Project Wintrader2\.venv\Scripts\python.exe"
if not exist "%PYTHON%" (
  echo Could not find the Wintrader Python environment. Expected "%PYTHON%"
  pause
  exit /b 1
)
echo Opening Wintrader. Your browser will open when it is ready.
"%PYTHON%" scripts/launch_dashboard.py
if errorlevel 1 pause
