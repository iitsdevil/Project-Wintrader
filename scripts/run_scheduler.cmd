@echo off
title Wintrader scheduler - closing this window stops live data
rem Keeps the Wintrader scheduler running: restarts it a minute after any exit.
rem Started at logon by the "Wintrader Scheduler" task (see README). Output goes to
rem logs\scheduler.log.
cd /d "%~dp0.."
if not exist logs mkdir logs
:loop
echo [%date% %time%] starting scheduler >> "logs\scheduler.log"
".venv\Scripts\python.exe" -m wintrader schedule >> "logs\scheduler.log" 2>&1
echo [%date% %time%] scheduler exited with code %errorlevel% >> "logs\scheduler.log"
ping -n 61 127.0.0.1 > nul
goto loop
