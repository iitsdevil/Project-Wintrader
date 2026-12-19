@echo off
setlocal
cd /d "%~dp0" || exit /b 1
echo Wintrader - Desktop 15m forward test
echo.
echo 1  Open the scorecard
echo 2  Start or resume the isolated collector
echo 3  Stop the collector
echo 4  Open daily performance reports
echo 5  Exit
echo.
choice /C 12345 /N /M "Select 1-5 "
if errorlevel 5 exit /b 0
if errorlevel 4 goto daily
if errorlevel 3 goto stop
if errorlevel 2 goto resume
if not exist "reports\focus15-forward\index.html" (
    echo No results yet. Start the collector first.
    pause
    exit /b 1
)
start "" "reports\focus15-forward\index.html"
exit /b 0

:daily
if not exist "reports\focus15-forward\daily\index.html" (
    echo Daily reports appear after the first forecast interval starts.
    pause
    exit /b 1
)
start "" "reports\focus15-forward\daily\index.html"
exit /b 0

:resume
powershell.exe -NoProfile -Command "Start-Process -FilePath '.venv\Scripts\python.exe' -ArgumentList '-B -u scripts/focus15_forward.py run' -WorkingDirectory (Get-Location).Path -WindowStyle Hidden"
if errorlevel 1 goto failed
echo Start requested. The collector runs only once. Check the scorecard timestamp in a minute.
pause
exit /b 0

:stop
".venv\Scripts\python.exe" -B scripts\focus15_forward.py stop
if errorlevel 1 goto failed
echo Stop requested. The saved forecasts are preserved.
pause
exit /b 0

:failed
echo Check the desktop Python environment and reports\focus15-forward\collector.log.
pause
exit /b 1
