# Registers a per-user Windows task that starts the Wintrader scheduler at logon in its
# own console window and keeps it running. No administrator rights are needed.
#
# The window must stay open: closing it stops the scheduler. Running it without a
# window was tried three ways (pythonw, a hidden PowerShell or script-host wrapper, a
# headless console host) and none of them starts the Microsoft Store Python this
# virtual environment is built on from Task Scheduler. The durable answer is the
# Docker stack on an always-on machine (see README).
#   Stop it:    Stop-ScheduledTask -TaskName "Wintrader Scheduler"
#   Remove it:  Unregister-ScheduledTask -TaskName "Wintrader Scheduler"
#   Log:        logs\wintrader.log (rotated, 5 files of 5 MB)
$name = "Wintrader Scheduler"
$project = Split-Path $PSScriptRoot
$script = Join-Path $PSScriptRoot "run_scheduler.cmd"
$user = [System.Security.Principal.WindowsIdentity]::GetCurrent().Name

$launcherLog = Join-Path $project "logs\launcher.log"
New-Item -ItemType Directory -Force (Split-Path $launcherLog) | Out-Null
# The launcher's own output must be redirected: without it the task started the
# launcher but nothing it ran could write its log (seen on Windows 10, 2026-11).
$action = New-ScheduledTaskAction -Execute "cmd.exe" -WorkingDirectory $project `
    -Argument "/c `"`"$script`" > `"$launcherLog`" 2>&1`""
$trigger = New-ScheduledTaskTrigger -AtLogOn -User $user
$settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
    -StartWhenAvailable -MultipleInstances IgnoreNew -ExecutionTimeLimit ([TimeSpan]::Zero) `
    -RestartCount 999 -RestartInterval (New-TimeSpan -Minutes 1)
$principal = New-ScheduledTaskPrincipal -UserId $user -LogonType Interactive -RunLevel Limited

Register-ScheduledTask -TaskName $name -Action $action -Trigger $trigger -Settings $settings `
    -Principal $principal -Force `
    -Description "Wintrader: ingest, forecast, monitor and retrain on schedule." | Out-Null
Write-Output "Registered task '$name' for $user"
