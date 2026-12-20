@echo off
setlocal
cd /d "%~dp0" || exit /b 1
echo Wintrader - 15m desktop comparison
echo.
echo 1  Open scorecard
echo 2  Start or resume the shadow worker
echo 3  Stop only the shadow worker
echo 4  Open daily comparisons by coin
echo 5  Exit
choice /C 12345 /N /M "Select 1-5 "
if errorlevel 5 exit /b 0
if errorlevel 4 goto daily
if errorlevel 3 goto stop
if errorlevel 2 goto resume
if not exist "reports\focus15-shadow\index.html" (
    echo Start the shadow worker first.
    pause
    exit /b 1
)
start "" "reports\focus15-shadow\index.html"
exit /b 0
:daily
if not exist "reports\focus15-shadow\daily\index.html" (
    echo Daily reports appear once the trial begins.
    pause
    exit /b 1
)
start "" "reports\focus15-shadow\daily\index.html"
exit /b 0
:resume
powershell.exe -NoProfile -Command "Start-Process -FilePath '.venv\Scripts\pythonw.exe' -ArgumentList '-B scripts/focus15_shadow.py run' -WorkingDirectory (Get-Location).Path -WindowStyle Hidden"
if errorlevel 1 goto failed
echo Start requested. Check the scorecard update time in a minute.
pause
exit /b 0
:stop
".venv\Scripts\python.exe" -B scripts\focus15_shadow.py stop
if errorlevel 1 goto failed
echo Stop requested. Saved forecasts are preserved.
pause
exit /b 0
:failed
echo Check reports\focus15-shadow\worker.log
pause
exit /b 1
