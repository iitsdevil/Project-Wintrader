@echo off
title Wintrader scheduler - DO NOT CLOSE (minimise it): closing stops live forecasts
rem Keeps the Wintrader scheduler running: restarts it a minute after any exit.
rem Started at logon by the "Wintrader Scheduler" task (see README).
rem   logs\wintrader.log          application log, rotated (5 files of 5 MB)
rem   logs\scheduler_console.log  raw console output of the current run only
rem   logs\scheduler_runs.log           when the scheduler was started and how it exited
cd /d "%~dp0.."
if not exist logs mkdir logs
set WINTRADER_LOG_FILE=logs\wintrader.log
:loop
echo [%date% %time%] starting scheduler >> "logs\scheduler_runs.log"
".venv\Scripts\python.exe" -m wintrader schedule > "logs\scheduler_console.log" 2>&1
echo [%date% %time%] scheduler exited with code %errorlevel% >> "logs\scheduler_runs.log"
ping -n 61 127.0.0.1 > nul
goto loop
