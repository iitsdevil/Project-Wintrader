# Registers a per-user Windows task that starts the Wintrader scheduler at logon
# in its own console window and keeps it running. No administrator rights are needed.
#   Remove it with:  Unregister-ScheduledTask -TaskName "Wintrader Scheduler"
$name = "Wintrader Scheduler"
$script = Join-Path $PSScriptRoot "run_scheduler.cmd"
$user = [System.Security.Principal.WindowsIdentity]::GetCurrent().Name

$launcherLog = Join-Path (Split-Path $PSScriptRoot) "logs\launcher.log"
New-Item -ItemType Directory -Force (Split-Path $launcherLog) | Out-Null
# The launcher's own output must be redirected: without it the task started the
# launcher but nothing it ran could write its log (seen on Windows 10, 2026-11).
$action = New-ScheduledTaskAction -Execute "cmd.exe" `
    -Argument "/c `"`"$script`" > `"$launcherLog`" 2>&1`""
$trigger = New-ScheduledTaskTrigger -AtLogOn -User $user
$settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
    -StartWhenAvailable -MultipleInstances IgnoreNew -ExecutionTimeLimit ([TimeSpan]::Zero) `
    -RestartCount 3 -RestartInterval (New-TimeSpan -Minutes 5)
$principal = New-ScheduledTaskPrincipal -UserId $user -LogonType Interactive -RunLevel Limited

Register-ScheduledTask -TaskName $name -Action $action -Trigger $trigger -Settings $settings `
    -Principal $principal -Force `
    -Description "Wintrader: ingest, forecast, monitor and retrain on schedule." | Out-Null
Write-Output "Registered task '$name' for $user"
