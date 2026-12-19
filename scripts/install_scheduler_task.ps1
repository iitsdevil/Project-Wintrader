# Registers a per-user Windows task, "Wintrader Scheduler", that keeps the scheduler
# running. No administrator rights are needed.
#
# It starts at logon and every 15 minutes checks again: if the scheduler is not
# running (window closed, crash, the PC woke from sleep), it is started; if it is
# running, nothing happens. A dead scheduler is therefore back within 15 minutes.
#
# Two modes, chosen from the virtual environment:
#   windowless   .venv built on a python.org Python: runs pythonw.exe in the background,
#                no window at all
#   console      .venv built on the Microsoft Store Python, which Task Scheduler cannot
#                start without a console: runs python.exe in a console window.
#                Closing that window stops the scheduler until the next 15-minute check.
#
#   Stop it:    Stop-ScheduledTask -TaskName "Wintrader Scheduler"   (it comes back within
#               15 minutes; Disable-ScheduledTask keeps it off)
#   Remove it:  Unregister-ScheduledTask -TaskName "Wintrader Scheduler"
#   Log:        logs\wintrader.log (rotated, 5 files of 5 MB)
$name = "Wintrader Scheduler"
$project = Split-Path $PSScriptRoot
$user = [System.Security.Principal.WindowsIdentity]::GetCurrent().Name
New-Item -ItemType Directory -Force (Join-Path $project "logs") | Out-Null

$cfg = Get-Content (Join-Path $project ".venv\pyvenv.cfg") -Raw
$pythonw = Join-Path $project ".venv\Scripts\pythonw.exe"
$storePython = $cfg -match "WindowsApps"
if (-not $storePython -and (Test-Path $pythonw)) {
    $mode = "windowless"
    $action = New-ScheduledTaskAction -Execute $pythonw -WorkingDirectory $project `
        -Argument "-m wintrader schedule --log-file logs\wintrader.log"
} else {
    $mode = "console"
    $python = Join-Path $project ".venv\Scripts\python.exe"
    $consoleLog = Join-Path $project "logs\scheduler_console.log"
    # Python is started by cmd with every stream redirected: the Store Python does not
    # start from Task Scheduler otherwise (seen on Windows 10, 2026-11). Input comes from
    # nul and there is no batch loop: an earlier batch launcher, after a stray Ctrl+C,
    # sat at "Terminate batch job (Y/N)?" from 2026-11-17 to 2026-12-02 while the task
    # still counted as running. Now any exit ends the task and the 15-minute check
    # starts it again.
    $action = New-ScheduledTaskAction -Execute "cmd.exe" -WorkingDirectory $project `
        -Argument "/c `"`"$python`" -m wintrader schedule --log-file logs\wintrader.log < nul > `"$consoleLog`" 2>&1`""
}

$atLogon = New-ScheduledTaskTrigger -AtLogOn -User $user
$every15 = New-ScheduledTaskTrigger -Once -At (Get-Date).Date -RepetitionInterval (New-TimeSpan -Minutes 15)
$settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
    -StartWhenAvailable -MultipleInstances IgnoreNew -ExecutionTimeLimit ([TimeSpan]::Zero) `
    -RestartCount 999 -RestartInterval (New-TimeSpan -Minutes 1)
$principal = New-ScheduledTaskPrincipal -UserId $user -LogonType Interactive -RunLevel Limited

Register-ScheduledTask -TaskName $name -Action $action -Trigger @($atLogon, $every15) `
    -Settings $settings -Principal $principal -Force `
    -Description "Wintrader: ingest, forecast, monitor and retrain on schedule ($mode)." | Out-Null
Write-Output "Registered task '$name' for $user in $mode mode"
