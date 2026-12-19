# Registers a per-user Windows task, "Wintrader Site", that starts the website
# (http://127.0.0.1:8792) and its price recorder when you sign in to Windows. No
# administrator rights are needed. A console window shows for a moment, then the site hides
# it and keeps running in the background. No browser is opened.
#
#   powershell -File scripts\install_site_task.ps1
#   powershell -File scripts\install_site_task.ps1 -KeepRunning
#
# -KeepRunning also checks every 15 minutes and starts the site again if it has stopped. The
# checks run two minutes before each quarter hour, so the site is back for the next candle.
# Without it, a site that crashes or is closed stays off until the next sign-in.
#
#   Stop it:    Stop-ScheduledTask -TaskName "Wintrader Site"   (with -KeepRunning it comes back
#               within 15 minutes; turn it off as well to keep it off)
#   Turn off:   Disable-ScheduledTask -TaskName "Wintrader Site"   (Enable-ScheduledTask undoes it)
#   Remove it:  Unregister-ScheduledTask -TaskName "Wintrader Site"
#   Log:        logs\site.log (rotated, 5 files of 5 MB)
#
# Python is started by cmd with every stream redirected, as in install_scheduler_task.ps1:
# the Microsoft Store Python does not start from Task Scheduler otherwise. Do not swap cmd for
# a hidden PowerShell: COMODO Firewall isolates those, and the site then never starts
# (seen 2026-12-17).
param([switch]$KeepRunning)

$name = "Wintrader Site"
$project = Split-Path $PSScriptRoot
$user = [System.Security.Principal.WindowsIdentity]::GetCurrent().Name

# The same Python that "Launch Wintrader.cmd" uses.
$python = Join-Path $project ".venv\Scripts\python.exe"
if (-not (Test-Path $python)) { $python = "$env:USERPROFILE\Desktop\Project Wintrader2\.venv\Scripts\python.exe" }
if (-not (Test-Path $python)) { throw "Could not find the Wintrader Python environment. Expected $python" }

$logs = Join-Path $project "logs"
New-Item -ItemType Directory -Force $logs | Out-Null
$action = New-ScheduledTaskAction -Execute "cmd.exe" -WorkingDirectory $project `
    -Argument "/c `"`"$python`" scripts\local_site.py --hide-window --log-file logs\site.log < nul > `"$logs\site_console.log`" 2>&1`""

$triggers = @(New-ScheduledTaskTrigger -AtLogOn -User $user)
if ($KeepRunning) {
    $triggers += New-ScheduledTaskTrigger -Once -At (Get-Date).Date.AddMinutes(13) `
        -RepetitionInterval (New-TimeSpan -Minutes 15)
}
# Priority 4 is normal. The default, 7, is below normal, and a range only counts in the live
# record when it is saved within 10 seconds of its candle closing.
$settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
    -StartWhenAvailable -MultipleInstances IgnoreNew -ExecutionTimeLimit ([TimeSpan]::Zero) -Priority 4
$principal = New-ScheduledTaskPrincipal -UserId $user -LogonType Interactive -RunLevel Limited

Register-ScheduledTask -TaskName $name -Action $action -Trigger $triggers -Settings $settings `
    -Principal $principal -Force -ErrorAction Stop `
    -Description "Wintrader: local website and price recorder at http://127.0.0.1:8792." | Out-Null
$when = if ($KeepRunning) { "at sign-in and every 15 minutes if it has stopped" } else { "at sign-in" }
Write-Output "Registered task '$name' for $user. It starts $when."
