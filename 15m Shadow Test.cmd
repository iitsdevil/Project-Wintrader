@echo off
setlocal
cd /d "%~dp0" || exit /b 1
echo Wintrader - 15m desktop comparison
echo.
echo 1  Open scorecard
echo 2  Start or resume the shadow worker
echo 3  Stop only the shadow worker
echo 4  Open daily comparisons by coin
echo 5  Open the four-model comparison and 14-minute warnings
echo 6  Start or resume the synchronized detector
echo 7  Stop only the synchronized detector
echo 8  Open all seven detectors and warning timing
echo R  Start or resume the three new variants
echo S  Stop only the three new variants
echo X  Exit
choice /C 12345678RSX /N /M "Select 1-8, R, S or X "
if errorlevel 11 exit /b 0
if errorlevel 10 goto variantstop
if errorlevel 9 goto variantrun
if errorlevel 8 goto variants
if errorlevel 7 goto syncstop
if errorlevel 6 goto syncrun
if errorlevel 5 goto sync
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
:sync
if not exist "reports\focus15-sync\index.html" (
    echo Start the synchronized detector first.
    pause
    exit /b 1
)
start "" "reports\focus15-sync\index.html"
exit /b 0
:syncrun
if not exist "data\focus15-shadow.sqlite" goto needshadow
if exist "reports\focus15-shadow\stop" goto needshadow
powershell.exe -NoProfile -Command "Start-Process -FilePath '.venv\Scripts\pythonw.exe' -ArgumentList '-B scripts/focus15_sync.py run' -WorkingDirectory (Get-Location).Path -WindowStyle Hidden"
if errorlevel 1 goto syncfailed
echo Start requested. Check reports\focus15-sync\status.json in a minute.
pause
exit /b 0
:needshadow
echo Start the shadow worker with option 2 first.
pause
exit /b 1
:syncstop
".venv\Scripts\python.exe" -B scripts\focus15_sync.py stop
if errorlevel 1 goto syncfailed
echo Stop requested. Saved forecasts are preserved.
pause
exit /b 0
:syncfailed
echo Check reports\focus15-sync\worker.log
pause
exit /b 1
:variants
if not exist "reports\focus15-variants\index.html" goto variantfailed
start "" "reports\focus15-variants\index.html"
exit /b 0
:variantrun
if not exist "data\focus15-shadow.sqlite" goto needshadow
if exist "reports\focus15-shadow\stop" goto needshadow
if not exist "data\focus15-sync.sqlite" goto needsync
if exist "reports\focus15-sync\stop" goto needsync
powershell.exe -NoProfile -Command "Start-Process -FilePath '.venv\Scripts\pythonw.exe' -ArgumentList '-B scripts/focus15_variants.py run' -WorkingDirectory (Get-Location).Path -WindowStyle Hidden"
if errorlevel 1 goto variantfailed
echo Start requested. Check reports\focus15-variants\status.json in a minute.
pause
exit /b 0
:needsync
echo Start the synchronized worker with option 6 first.
pause
exit /b 1
:variantstop
".venv\Scripts\python.exe" -B scripts\focus15_variants.py stop
if errorlevel 1 goto variantfailed
echo Stop requested. Saved forecasts are preserved.
pause
exit /b 0
:variantfailed
echo Check reports\focus15-variants\worker.log or start with option R.
pause
exit /b 1
