@echo off
setlocal
cd /d "%~dp0" || exit /b 1
echo Opening the desktop snapshot. Close this window to stop previewing.
".venv\Scripts\python.exe" scripts\preview_studio.py
if errorlevel 1 pause
