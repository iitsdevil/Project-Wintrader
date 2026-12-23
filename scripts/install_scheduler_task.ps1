# Registers a per-user Windows task, "Wintrader Scheduler", that keeps the scheduler
# running. No administrator rights are needed.
#
# It starts at logon and every 15 minutes checks again: if the scheduler is not
# running (window closed, crash, the PC woke from sleep), it is started; if it is
# running, nothing happens. A dead scheduler is therefore back within 15 minutes.
#
# It runs pythonw.exe, so no window ever opens. Until 2026-12-23 it went through cmd, which
# showed a console for a few seconds at every start.
#
#   Stop it:    Stop-ScheduledTask -TaskName "Wintrader Scheduler"   (it comes back within
#               15 minutes; Disable-ScheduledTask keeps it off)
#   Remove it:  Unregister-ScheduledTask -TaskName "Wintrader Scheduler"
#   Log:        logs\wintrader.log (rotated, 5 files of 5 MB); a crash: logs\scheduler_console.log
$name = "Wintrader Scheduler"
$project = Split-Path $PSScriptRoot
$user = [System.Security.Principal.WindowsIdentity]::GetCurrent().Name
New-Item -ItemType Directory -Force (Join-Path $project "logs") | Out-Null

$pythonw = Join-Path $project ".venv\Scripts\pythonw.exe"
if (-not (Test-Path $pythonw)) { throw "Could not find $pythonw" }
$action = New-ScheduledTaskAction -Execute $pythonw -WorkingDirectory $project `
    -Argument "-m wintrader schedule --log-file logs\wintrader.log"

$atLogon = New-ScheduledTaskTrigger -AtLogOn -User $user
$every15 = New-ScheduledTaskTrigger -Once -At (Get-Date).Date -RepetitionInterval (New-TimeSpan -Minutes 15)
$settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
    -StartWhenAvailable -MultipleInstances IgnoreNew -ExecutionTimeLimit ([TimeSpan]::Zero) `
    -RestartCount 999 -RestartInterval (New-TimeSpan -Minutes 1)
$principal = New-ScheduledTaskPrincipal -UserId $user -LogonType Interactive -RunLevel Limited

Register-ScheduledTask -TaskName $name -Action $action -Trigger @($atLogon, $every15) `
    -Settings $settings -Principal $principal -Force `
    -Description "Wintrader: ingest, forecast, monitor and retrain on schedule." | Out-Null
Write-Output "Registered task '$name' for $user"
